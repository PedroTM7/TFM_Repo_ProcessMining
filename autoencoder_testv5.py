import pandas as pd
import torch
import numpy as np
import torch.nn as nn
from torch_geometric.data import Data
from torch_geometric.nn import GATv2Conv
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, RobustScaler
import joblib
import os
import plotly.graph_objects as go
import plotly.express as px
import warnings

# --- CONFIGURACIÓN IDÉNTICA AL TRAIN ---
CONFIG = {
    'data': {'filename': 'bpi2017_manualanomalies.csv', 'anomaly_prefix': 'Anomaly', 'test_size': 0.15},
    'features': {
        'cat_cols': ['concept:name', 'lifecycle:transition', 'EventOrigin', 'Action', 'org:resource', 'case:LoanGoal', 'case:ApplicationType', 'Accepted', 'Selected', 'offer_rank', 'Outcome_case'],
        'num_cols': ['case:RequestedAmount', 'OfferedAmount', 'MonthlyCost', 'NumberOfTerms', 'FirstWithdrawalAmount', 'CreditScore', 'log_cumulative_time', 'hour_sin', 'hour_cos', 'wday_sin', 'wday_cos', 'month_sin', 'month_cos'],
        'activity_col': 'concept:name'
    },
    'model': {'embedding_dim': 8, 'cat_emb_dim': 8, 'heads': 4, 'dropout': 0.0, 'max_pos': 180},
    'training': {'w_cat': 1.0, 'w_num': 5.0, 'w_edge': 2.0, 'w_pred': 2.0, 'device': 'cuda' if torch.cuda.is_available() else 'cpu'},
    'paths': {'results_csv': 'results_unified.csv', 'results_plot': 'anomalies_unified.html'}
}
# Nombres dinámicos
dim = CONFIG['model']['embedding_dim']
suffix = f"_UNIFIED_dim{dim}"
CONFIG['paths']['model_save'] = os.path.join('models', f"best_model{suffix}.pth")
CONFIG['paths']['scaler_save'] = os.path.join('models', f"preprocessor{suffix}.pkl")
CONFIG['paths']['results_csv'] = f"results{suffix}.csv"
CONFIG['paths']['results_plot'] = f"anomalies{suffix}.html"

warnings.filterwarnings("ignore")
DEVICE = torch.device(CONFIG['training']['device'])

# --- CLASES REQUERIDAS ---
class TransitionZScoreScaler:
    def __init__(self): self.stats = {}; self.global_mean=0; self.global_std=1
    def fit(self, df): pass
    def transform(self, timestamps, act_from, act_to):
        deltas = np.array(timestamps[1:] - timestamps[:-1]).astype('timedelta64[s]').astype(float)
        deltas_log = np.log1p(deltas)
        z_scores = []
        for i, val in enumerate(deltas_log):
            u, v = act_from[i], act_to[i]
            mean, std = self.stats.get((u, v), (self.global_mean, self.global_std))
            z_scores.append((val - mean) / std)
        return np.array(z_scores).reshape(-1, 1)

class SafeLabelEncoder:
    def __init__(self): self.encoder = LabelEncoder(); self.unknown_token = '<UNK>'
    def fit(self, y): pass
    def transform(self, y):
        valid_set = set(self.classes_)
        y_safe = [val if val in valid_set else self.unknown_token for val in y]
        return self.encoder.transform(y_safe)

class GAE_Unified(nn.Module):
    def __init__(self, vocab_sizes, num_features_dim, n_activities, cfg):
        super().__init__()
        self.dim = cfg['model']['embedding_dim']
        self.cat_dim = cfg['model']['cat_emb_dim']
        self.cat_cols = cfg['features']['cat_cols']
        self.vocab_sizes = vocab_sizes
        self.num_features_dim = num_features_dim
        
        self.embeddings = nn.ModuleDict()
        total_input_dim = num_features_dim 
        for col in self.cat_cols:
            self.embeddings[col] = nn.Embedding(vocab_sizes[col] + 1, self.cat_dim)
            total_input_dim += self.cat_dim
            
        self.input_proj = nn.Sequential(nn.Linear(total_input_dim, self.dim), nn.ReLU(), nn.LayerNorm(self.dim))
        self.pos_emb = nn.Embedding(cfg['model']['max_pos'], self.dim)
        
        self.enc1 = GATv2Conv(self.dim, self.dim, heads=cfg['model']['heads'], concat=False, edge_dim=1)
        self.enc2 = GATv2Conv(self.dim, self.dim, heads=cfg['model']['heads'], concat=False, edge_dim=1)
        
        self.total_output_dim = num_features_dim + sum([size + 1 for size in vocab_sizes.values()])
        self.shared_decoder = nn.Sequential(nn.Linear(self.dim, self.dim * 2), nn.ReLU(), nn.Linear(self.dim * 2, self.total_output_dim))
        
        self.dec_pred = nn.Linear(self.dim, n_activities)
        self.dec_edge = nn.Linear(self.dim * 2, 1)

    def forward(self, batch):
        cat_embs = [self.embeddings[col](getattr(batch, f"cat_{col}")) for col in self.cat_cols]
        x_full = torch.cat([batch.x] + cat_embs, dim=1)
        h = self.input_proj(x_full) + self.pos_emb(torch.clamp(batch.pos_idx, max=149))
        z = self.enc1(h, batch.edge_index, batch.edge_attr).relu()
        z = self.enc2(z, batch.edge_index, batch.edge_attr).relu()
        
        unified_out = self.shared_decoder(z)
        xr_num = unified_out[:, :self.num_features_dim]
        current_idx = self.num_features_dim
        xr_cats = {}
        for col in self.cat_cols:
            l = self.vocab_sizes[col] + 1
            xr_cats[col] = unified_out[:, current_idx : current_idx + l]
            current_idx += l
            
        pred_logits = self.dec_pred(z)
        edge_emb = torch.cat([z[batch.edge_index[0]], z[batch.edge_index[1]]], dim=1)
        er = self.dec_edge(edge_emb)
        return xr_num, xr_cats, pred_logits, er

class GraphProcessorEval:
    def __init__(self, config, bundle):
        self.cfg = config; self.bundle = bundle
        self.cat_encoders = bundle['cat_encoders']; self.num_scaler = bundle['num_scaler']
        self.activity_encoder = bundle['act_enc']; self.edge_scaler = bundle['edge']
        self.case_col = 'case:concept:name'; self.time_col = 'time:timestamp'
        self.act_col = config['features']['activity_col']

    def _enrich_data(self, df):
        df = df.copy()
        df[self.time_col] = pd.to_datetime(df[self.time_col], format='mixed', utc=True).dt.tz_localize(None)
        start_times = df.groupby(self.case_col)[self.time_col].transform('min')
        df['cumulative_time'] = (df[self.time_col] - start_times).dt.total_seconds()
        df['log_cumulative_time'] = np.log1p(df['cumulative_time'])
        h = df[self.time_col].dt.hour; d = df[self.time_col].dt.dayofweek; m = df[self.time_col].dt.month - 1
        df['hour_sin'], df['hour_cos'] = np.sin(2*np.pi*h/24), np.cos(2*np.pi*h/24)
        df['wday_sin'], df['wday_cos'] = np.sin(2*np.pi*d/7), np.cos(2*np.pi*d/7)
        df['month_sin'], df['month_cos'] = np.sin(2*np.pi*m/12), np.cos(2*np.pi*m/12)
        return df

    def transform_to_graphs(self, df):
        print("   Transformando Test Set...")
        df = self._enrich_data(df)
        df = df.sort_values([self.case_col, self.time_col]).reset_index(drop=True)
        num_matrix = self.num_scaler.transform(df[self.cfg['features']['num_cols']])
        cat_indices = {col: self.cat_encoders[col].transform(df[col].astype(str)) for col in self.cfg['features']['cat_cols']}
        act_idx = self.activity_encoder.transform(df[self.act_col])
        df['act_idx'] = act_idx; df['pos_int'] = df.groupby(self.case_col).cumcount()
        end_token = self.activity_encoder.transform(['END_CASE'])[0]
        
        graphs = []
        for case_id, g_df in df.groupby(self.case_col):
            if len(g_df) < 2: continue
            x_num = torch.tensor(num_matrix[g_df.index], dtype=torch.float)
            x_cat = {col: torch.tensor(cat_indices[col][g_df.index], dtype=torch.long) for col in self.cfg['features']['cat_cols']}
            pos_idx = torch.tensor(g_df['pos_int'].values, dtype=torch.long)
            edge_idx = torch.stack([torch.arange(0, len(g_df)-1), torch.arange(1, len(g_df))], dim=0)
            timestamps = g_df[self.time_col].values; acts = g_df[self.act_col].values
            edge_attr = torch.tensor(self.edge_scaler.transform(timestamps, acts[:-1], acts[1:]), dtype=torch.float)
            curr_acts = g_df['act_idx'].values; next_acts = np.append(curr_acts[1:], end_token)
            y_next = torch.tensor(next_acts, dtype=torch.long)
            graph = Data(x=x_num, edge_index=edge_idx, edge_attr=edge_attr, y_next=y_next, pos_idx=pos_idx, case_id=case_id)
            for col, tensor in x_cat.items(): setattr(graph, f"cat_{col}", tensor)
            graphs.append(graph)
        return graphs

def detect_anomalies(model, graphs):
    print("\n🔍 Detectando (Max + Mean)...")
    model.eval()
    ce_loss_none = nn.CrossEntropyLoss(reduction='none') 
    mse_loss_none = nn.MSELoss(reduction='none')
    results = []
    
    W_CAT = CONFIG['training']['w_cat']; W_NUM = CONFIG['training']['w_num']
    W_EDGE = CONFIG['training']['w_edge']; W_PRED = CONFIG['training']['w_pred']
    
    for g in graphs:
        g = g.to(DEVICE)
        with torch.no_grad():
            xr_num, xr_cats, pred_logits, er = model(g)
            
            node_num_errs = torch.mean(mse_loss_none(xr_num, g.x), dim=1)
            node_pred_errs = ce_loss_none(pred_logits, g.y_next)
            node_cat_errs = torch.zeros(g.num_nodes).to(DEVICE)
            for col in model.cat_cols:
                node_cat_errs += ce_loss_none(xr_cats[col], getattr(g, f"cat_{col}"))
            node_cat_errs /= len(model.cat_cols)
            
            if g.num_edges > 0:
                edge_errs = mse_loss_none(er, g.edge_attr).squeeze()
                if edge_errs.ndim == 0: edge_errs = edge_errs.unsqueeze(0)
            else: edge_errs = torch.tensor([0.0]).to(DEVICE)
            
            max_num = node_num_errs.max().item(); mean_num = node_num_errs.mean().item()
            max_cat = node_cat_errs.max().item(); mean_cat = node_cat_errs.mean().item()
            max_pred = node_pred_errs.max().item(); mean_pred = node_pred_errs.mean().item()
            max_edge = edge_errs.max().item(); mean_edge = edge_errs.mean().item()
            
            total_score = W_NUM*(max_num+mean_num) + W_CAT*(max_cat+mean_cat) + W_PRED*(max_pred+mean_pred) + W_EDGE*(max_edge+mean_edge)
            
            reasons = []
            if max_cat > 0.8: reasons.append("Logic")
            if max_num > 1.0: reasons.append("Value")
            if max_pred > 2.0: reasons.append("Flow")
            if max_edge > 2.0: reasons.append("Time")
            
            results.append({
                'CaseID': g.case_id, 'Anomaly_Score': total_score,
                'Max_Cat_Err': max_cat, 'Mean_Cat_Err': mean_cat,
                'Max_Num_Err': max_num, 'Mean_Num_Err': mean_num,
                'Max_Pred_Err': max_pred, 'Mean_Pred_Err': mean_pred,
                'Max_Time_Err': max_edge, 'Mean_Time_Err': mean_edge,
                'Likely_Type': "+".join(reasons) if reasons else "Normal",
                'Is_Injected': str(g.case_id).startswith(CONFIG['data']['anomaly_prefix'])
            })
    return pd.DataFrame(results).sort_values('Anomaly_Score', ascending=False)

def generate_single_plot(df, mode, filename):
    col_pred = f"{mode}_Pred_Err"; col_num = f"{mode}_Num_Err"
    col_cat = f"{mode}_Cat_Err"; col_time = f"{mode}_Time_Err"
    
    df['Label'] = df['Is_Injected'].apply(lambda x: str(x) if not x else x)
    df.loc[df['Is_Injected'] == False, 'Label'] = 'Normal'
    df.loc[df['Is_Injected'] == True, 'Label'] = df['CaseID'].apply(lambda x: str(x).split('_')[0])
    
    fig = go.Figure()
    # Normal
    df_n = df[df['Label'] == 'Normal']
    fig.add_trace(go.Scatter3d(x=df_n[col_pred], y=df_n[col_num], z=df_n[col_cat], mode='markers', name='Normal', marker=dict(size=3, color='royalblue', opacity=0.15), text=df_n['CaseID']))
    z_logica = [df_n[col_cat]]; z_tiempo = [df_n[col_time]]
    # Anoms
    colors = px.colors.qualitative.Light24
    for i, lbl in enumerate(sorted([l for l in df['Label'].unique() if l != 'Normal'])):
        sub = df[df['Label'] == lbl]
        fig.add_trace(go.Scatter3d(x=sub[col_pred], y=sub[col_num], z=sub[col_cat], mode='markers', name=lbl, marker=dict(size=6, color=colors[i%len(colors)], symbol='diamond', opacity=0.9), text=sub['CaseID']))
        z_logica.append(sub[col_cat]); z_tiempo.append(sub[col_time])
        
    fig.update_layout(title=f"Detección ({mode})", scene=dict(xaxis_title='Pred', yaxis_title='Num', zaxis_title='Cat'),
        updatemenus=[dict(type="buttons", direction="left", x=0.05, y=0.95, buttons=[
            dict(label="LÓGICA", method="update", args=[{"z": z_logica}, {"scene.zaxis.title.text": "Lógica"}]),
            dict(label="TIEMPO", method="update", args=[{"z": z_tiempo}, {"scene.zaxis.title.text": "Tiempo"}])])])
    fig.write_html(filename)
    print(f"✅ Plot Guardado: {filename}")

if __name__ == "__main__":
    if not os.path.exists(CONFIG['paths']['scaler_save']): exit()
    bundle = joblib.load(CONFIG['paths']['scaler_save'])
    CONFIG['model']['embedding_dim'] = bundle['cfg']['model']['embedding_dim']
    
    try: df = pd.read_csv(CONFIG['data']['filename'])
    except: exit()
    
    prefix = CONFIG['data']['anomaly_prefix']
    all_ids = df['case:concept:name'].unique()
    anom = [c for c in all_ids if str(c).startswith(prefix)]
    clean = [c for c in all_ids if not str(c).startswith(prefix)]
    _, test_ids = train_test_split(clean, test_size=CONFIG['data']['test_size']*2, random_state=42)
    _, test_clean = train_test_split(test_ids, test_size=0.5, random_state=42)
    final_ids = np.concatenate([test_clean, anom])
    
    df_test = df[df['case:concept:name'].isin(final_ids)]
    proc = GraphProcessorEval(CONFIG, bundle)
    graphs = proc.transform_to_graphs(df_test)
    
    model = GAE_Unified(bundle['vocab_sizes'], bundle['num_dim'], len(bundle['act_enc'].classes_), CONFIG).to(DEVICE)
    model.load_state_dict(torch.load(CONFIG['paths']['model_save'], map_location=DEVICE))
    
    res = detect_anomalies(model, graphs)
    res.to_csv(CONFIG['paths']['results_csv'], index=False)
    
    base_name = CONFIG['paths']['results_plot'].replace('.html', '')
    generate_single_plot(res, 'Max', f"{base_name}_MAX.html")
    generate_single_plot(res, 'Mean', f"{base_name}_MEAN.html")
    
    print(f"\nResultados Top 15:\n{res[['CaseID', 'Anomaly_Score', 'Likely_Type']].head(15).to_string(index=False)}")