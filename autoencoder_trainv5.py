import pandas as pd
import torch
import numpy as np
import torch.nn as nn
from torch_geometric.data import Data
from torch_geometric.nn import GATv2Conv
from torch_geometric.loader import DataLoader
from sklearn.preprocessing import LabelEncoder, RobustScaler
from sklearn.model_selection import train_test_split
import joblib
import os
import warnings
from torch.optim.lr_scheduler import ReduceLROnPlateau
import time

# ==========================================
# 0. CONFIGURACIÓN "UNIFIED PURE"
# ==========================================
CONFIG = {
    'data': {
        'filename': 'bpi2017_manualanomalies.csv', 
        'anomaly_prefix': 'Anomaly',               
        'test_size': 0.15,
        'val_size': 0.15
    },
    'features': {
        # SIN FEATURES MANUALES (Solo las crudas)
        'cat_cols': [
            'concept:name', 'lifecycle:transition', 'EventOrigin', 'Action', 
            'org:resource', 'case:LoanGoal', 'case:ApplicationType', 
            'Accepted', 'Selected', 'offer_rank', 'Outcome_case'
        ],
        'num_cols': [
            'case:RequestedAmount', 'OfferedAmount', 'MonthlyCost', 
            'NumberOfTerms', 'FirstWithdrawalAmount', 'CreditScore',
            # Mantenemos las de tiempo cíclico porque son transformaciones matemáticas universales, no de negocio
            'log_cumulative_time', 'hour_sin', 'hour_cos', 
            'wday_sin', 'wday_cos', 'month_sin', 'month_cos'
        ],
        'activity_col': 'concept:name'
    },
    'model': {
        'embedding_dim': 256,   
        'cat_emb_dim': 8,      
        'heads': 4,            
        'dropout': 0.2,        
        'masking_prob': 0.35,  # <--- AGRESIVO: 35% de datos ocultos
        'max_pos': 180
    },
    'training': {
        'batch_size': 64,
        'epochs': 300,
        'lr': 0.003,
        'patience': 30, # Un poco más de paciencia porque es más difícil aprender
        'device': 'cuda' if torch.cuda.is_available() else 'cpu'
    },
    'paths': {
        'log_csv': 'logs/training_loss_unified.csv'
    }
}

dim = CONFIG['model']['embedding_dim']
suffix = f"_UNIFIED_dim{dim}"
CONFIG['paths']['model_save'] = os.path.join('models', f"best_model{suffix}.pth")
CONFIG['paths']['scaler_save'] = os.path.join('models', f"preprocessor{suffix}.pkl")
CONFIG['paths']['log_csv'] = f"logs/loss{suffix}.csv"

os.makedirs('models', exist_ok=True)
os.makedirs('logs', exist_ok=True)
warnings.filterwarnings("ignore")
DEVICE = torch.device(CONFIG['training']['device'])
torch.manual_seed(42); np.random.seed(42)

# ==========================================
# 1. UTILS & SCALERS
# ==========================================
class TransitionZScoreScaler:
    def __init__(self):
        self.stats = {} 
        self.global_mean = 0; self.global_std = 1

    def fit(self, df):
        print("   [Edges] Ajustando Z-Score temporal...")
        df = df.sort_values(['case:concept:name', 'time:timestamp'])
        df['next_act'] = df['concept:name'].shift(-1)
        df['next_time'] = df['time:timestamp'].shift(-1)
        df['next_case'] = df['case:concept:name'].shift(-1)
        mask = df['case:concept:name'] == df['next_case']
        trans = df[mask].copy()
        trans['delta'] = (trans['next_time'] - trans['time:timestamp']).dt.total_seconds()
        trans['delta_log'] = np.log1p(trans['delta'])
        
        self.global_mean = trans['delta_log'].mean()
        self.global_std = trans['delta_log'].std() + 1e-6
        stats = trans.groupby(['concept:name', 'next_act'])['delta_log'].agg(['mean', 'std']).reset_index()
        for _, row in stats.iterrows():
            s = row['std'] if not pd.isna(row['std']) and row['std'] > 0 else 1.0
            self.stats[(row['concept:name'], row['next_act'])] = (row['mean'], s)
        return self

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
    def __init__(self):
        self.encoder = LabelEncoder()
        self.classes_ = None
        self.unknown_token = '<UNK>'

    def fit(self, y):
        y = list(y) + [self.unknown_token]
        self.encoder.fit(y)
        self.classes_ = self.encoder.classes_
        return self

    def transform(self, y):
        valid_set = set(self.classes_)
        y_safe = [val if val in valid_set else self.unknown_token for val in y]
        return self.encoder.transform(y_safe)

# ==========================================
# 2. PROCESSOR (LIMPIO, SIN REGLAS)
# ==========================================
class GraphProcessor:
    def __init__(self, config):
        self.cfg = config
        self.cat_encoders = {} 
        self.num_scaler = RobustScaler()
        self.activity_encoder = SafeLabelEncoder()
        self.edge_scaler = TransitionZScoreScaler()
        self.case_col = 'case:concept:name'
        self.time_col = 'time:timestamp'
        self.act_col = config['features']['activity_col']
        self.vocab_sizes = {}
        self.num_features_dim = 0
        self.n_activities = 0

    def fit(self, df_train):
        print("   [Processor] Ajustando (Modo Puro)...")
        df_train = self._enrich_data(df_train)
        
        # Encoders
        for col in self.cfg['features']['cat_cols']:
            le = SafeLabelEncoder()
            le.fit(df_train[col].astype(str))
            self.cat_encoders[col] = le
            self.vocab_sizes[col] = len(le.classes_)
            
        # Scaler
        self.num_scaler.fit(df_train[self.cfg['features']['num_cols']])
        self.num_features_dim = len(self.cfg['features']['num_cols'])
        
        # Activity
        all_acts = df_train[self.act_col].unique().tolist() + ['END_CASE']
        self.activity_encoder.fit(all_acts)
        self.n_activities = len(self.activity_encoder.classes_)
        
        # Edge
        self.edge_scaler.fit(df_train)
        
        joblib.dump({
            'cat_encoders': self.cat_encoders,
            'num_scaler': self.num_scaler,
            'act_enc': self.activity_encoder,
            'edge': self.edge_scaler, 
            'vocab_sizes': self.vocab_sizes,
            'num_dim': self.num_features_dim,
            'cfg': self.cfg
        }, self.cfg['paths']['scaler_save'])

    def _enrich_data(self, df):
        df = df.copy()
        df[self.time_col] = pd.to_datetime(df[self.time_col], format='mixed', utc=True).dt.tz_localize(None)
        
        # Solo transformaciones temporales básicas (sin reglas de negocio)
        start_times = df.groupby(self.case_col)[self.time_col].transform('min')
        df['cumulative_time'] = (df[self.time_col] - start_times).dt.total_seconds()
        df['log_cumulative_time'] = np.log1p(df['cumulative_time'])
        
        h = df[self.time_col].dt.hour; d = df[self.time_col].dt.dayofweek; m = df[self.time_col].dt.month - 1
        df['hour_sin'], df['hour_cos'] = np.sin(2*np.pi*h/24), np.cos(2*np.pi*h/24)
        df['wday_sin'], df['wday_cos'] = np.sin(2*np.pi*d/7), np.cos(2*np.pi*d/7)
        df['month_sin'], df['month_cos'] = np.sin(2*np.pi*m/12), np.cos(2*np.pi*m/12)
        
        return df

    def transform_to_graphs(self, df, desc="Grafos"):
        print(f"   [Processor] Generando {desc}...")
        df = self._enrich_data(df) 
        df = df.sort_values([self.case_col, self.time_col]).reset_index(drop=True)
        
        num_matrix = self.num_scaler.transform(df[self.cfg['features']['num_cols']])
        cat_indices = {col: self.cat_encoders[col].transform(df[col].astype(str)) for col in self.cfg['features']['cat_cols']}
        
        act_idx = self.activity_encoder.transform(df[self.act_col])
        df['act_idx'] = act_idx
        df['pos_int'] = df.groupby(self.case_col).cumcount()
        end_token = self.activity_encoder.transform(['END_CASE'])[0]
        
        graphs = []
        for case_id, g_df in df.groupby(self.case_col):
            if len(g_df) < 2: continue
            
            x_num = torch.tensor(num_matrix[g_df.index], dtype=torch.float)
            # Guardamos categorías como dict para pasarlas al embedding layer
            x_cat = {col: torch.tensor(cat_indices[col][g_df.index], dtype=torch.long) for col in self.cfg['features']['cat_cols']}
            pos_idx = torch.tensor(g_df['pos_int'].values, dtype=torch.long)
            
            edge_idx = torch.stack([torch.arange(0, len(g_df)-1), torch.arange(1, len(g_df))], dim=0)
            timestamps = g_df[self.time_col].values
            acts = g_df[self.act_col].values
            edge_attr = torch.tensor(self.edge_scaler.transform(timestamps, acts[:-1], acts[1:]), dtype=torch.float)
            
            curr_acts = g_df['act_idx'].values
            next_acts = np.append(curr_acts[1:], end_token)
            y_next = torch.tensor(next_acts, dtype=torch.long)
            
            graph = Data(x=x_num, edge_index=edge_idx, edge_attr=edge_attr, y_next=y_next, pos_idx=pos_idx, case_id=case_id)
            for col, tensor in x_cat.items(): setattr(graph, f"cat_{col}", tensor)
            graphs.append(graph)
            
        return graphs

# ==========================================
# 3. MODELO: GAE UNIFIED (COUPLED DECODER)
# ==========================================
class GAE_Unified(nn.Module):
    def __init__(self, vocab_sizes, num_features_dim, n_activities, cfg):
        super().__init__()
        self.dim = cfg['model']['embedding_dim']
        self.cat_dim = cfg['model']['cat_emb_dim']
        self.cat_cols = cfg['features']['cat_cols']
        self.vocab_sizes = vocab_sizes
        self.num_features_dim = num_features_dim
        
        # --- ENCODER ---
        self.embeddings = nn.ModuleDict()
        total_input_dim = num_features_dim 
        for col in self.cat_cols:
            self.embeddings[col] = nn.Embedding(vocab_sizes[col] + 1, self.cat_dim)
            total_input_dim += self.cat_dim
            
        self.input_proj = nn.Sequential(nn.Linear(total_input_dim, self.dim), nn.ReLU(), nn.LayerNorm(self.dim))
        self.pos_emb = nn.Embedding(cfg['model']['max_pos'], self.dim)
        
        dropout = cfg['model']['dropout']
        heads = cfg['model']['heads']
        self.enc1 = GATv2Conv(self.dim, self.dim, heads=heads, concat=False, edge_dim=1, dropout=dropout)
        self.enc2 = GATv2Conv(self.dim, self.dim, heads=heads, concat=False, edge_dim=1, dropout=dropout)
        self.dropout = nn.Dropout(dropout)
        
        # --- DECODER UNIFICADO (LA CLAVE) ---
        # Predice TODO a la vez (Num + Cat1 + Cat2...) para forzar correlaciones
        self.total_output_dim = num_features_dim + sum([size + 1 for size in vocab_sizes.values()])
        
        self.shared_decoder = nn.Sequential(
            nn.Linear(self.dim, self.dim * 2),
            nn.ReLU(),
            nn.Linear(self.dim * 2, self.total_output_dim) 
        )
        
        # Decoders auxiliares (Predicción y Tiempo)
        self.dec_pred = nn.Linear(self.dim, n_activities)
        self.dec_edge = nn.Linear(self.dim * 2, 1)

    def forward(self, batch):
        cat_embs = [self.embeddings[col](getattr(batch, f"cat_{col}")) for col in self.cat_cols]
        x_full = torch.cat([batch.x] + cat_embs, dim=1)
        
        h = self.input_proj(x_full)
        pos = self.pos_emb(torch.clamp(batch.pos_idx, max=149))
        h = h + pos
        
        z = self.enc1(h, batch.edge_index, batch.edge_attr).relu()
        z = self.dropout(z)
        z = self.enc2(z, batch.edge_index, batch.edge_attr).relu()
        
        # --- SALIDA UNIFICADA ---
        unified_out = self.shared_decoder(z)
        
        # Desempaquetar la salida gigante
        xr_num = unified_out[:, :self.num_features_dim]
        
        current_idx = self.num_features_dim
        xr_cats = {}
        for col in self.cat_cols:
            vocab_len = self.vocab_sizes[col] + 1
            xr_cats[col] = unified_out[:, current_idx : current_idx + vocab_len]
            current_idx += vocab_len
            
        pred_logits = self.dec_pred(z)
        edge_emb = torch.cat([z[batch.edge_index[0]], z[batch.edge_index[1]]], dim=1)
        er = self.dec_edge(edge_emb)
        
        return xr_num, xr_cats, pred_logits, er

# ==========================================
# 4. ENTRENAMIENTO (AUTO-WEIGHTING)
# ==========================================
def train():
    print(f"--- ENTRENAMIENTO UNIFIED (PURE DL): {CONFIG['paths']['model_save']} ---")
    try: df = pd.read_csv(CONFIG['data']['filename'])
    except: return

    prefix = CONFIG['data']['anomaly_prefix']
    all_case_ids = df['case:concept:name'].unique()
    clean_ids = [cid for cid in all_case_ids if not str(cid).startswith(prefix)]
    
    train_ids, test_val_ids = train_test_split(clean_ids, test_size=CONFIG['data']['test_size']*2, random_state=42)
    val_ids, _ = train_test_split(test_val_ids, test_size=0.5, random_state=42)
    
    print(f"   Train Cases: {len(train_ids)} | Masking: {CONFIG['model']['masking_prob']}")
    df_train = df[df['case:concept:name'].isin(train_ids)]
    df_val = df[df['case:concept:name'].isin(val_ids)]
    
    proc = GraphProcessor(CONFIG)
    proc.fit(df_train)
    graphs_train = proc.transform_to_graphs(df_train, "Train")
    graphs_val = proc.transform_to_graphs(df_val, "Val")
    
    loader_train = DataLoader(graphs_train, batch_size=CONFIG['training']['batch_size'], shuffle=True)
    loader_val = DataLoader(graphs_val, batch_size=CONFIG['training']['batch_size'], shuffle=False)
    
    model = GAE_Unified(proc.vocab_sizes, proc.num_features_dim, proc.n_activities, CONFIG).to(DEVICE)
    
    # Auto-Weighting
    log_vars = nn.Parameter(torch.zeros(4, requires_grad=True, device=DEVICE))
    optimizer = torch.optim.Adam(list(model.parameters()) + [log_vars], lr=CONFIG['training']['lr'], weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, 'min', patience=5, factor=0.5)
    
    ce_loss = nn.CrossEntropyLoss()
    mse_loss = nn.MSELoss()
    
    history = []
    best_val_loss = float('inf')
    early_stop = 0
    mask_prob = CONFIG['model']['masking_prob']
    
    for epoch in range(CONFIG['training']['epochs']):
        model.train()
        train_loss = 0
        
        for batch in loader_train:
            batch = batch.to(DEVICE)
            optimizer.zero_grad()
            
            # Masking Agresivo
            x_target_num = batch.x.clone()
            if mask_prob > 0:
                mask = torch.rand_like(batch.x) < mask_prob
                batch.x[mask] = 0.0
                # Opcional: Masking categórico aleatorio (simulado poniendo embeddings a 0 o ruido)
                # Nota: PyTorch Geometric no soporta masking directo de atributos extra fácilmente en batch,
                # pero el masking numérico ya fuerza al modelo a buscar contexto.
            
            xr_num, xr_cats, pred_logits, er = model(batch)
            
            l_num = mse_loss(xr_num, x_target_num)
            l_edge = mse_loss(er, batch.edge_attr)
            l_pred = ce_loss(pred_logits, batch.y_next)
            l_cat = sum([ce_loss(xr_cats[col], getattr(batch, f"cat_{col}")) for col in xr_cats]) / len(xr_cats)
            
            # Auto-Weighting
            loss_total = 0
            losses_raw = [l_num, l_cat, l_edge, l_pred]
            for i, l in enumerate(losses_raw):
                precision = torch.exp(-log_vars[i])
                loss_total += (precision * l) + (log_vars[i] / 2)
                
            loss_total.backward()
            optimizer.step()
            train_loss += loss_total.item()
            
        avg_train = train_loss / len(loader_train)
        
        # Validación
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for batch in loader_val:
                batch = batch.to(DEVICE)
                xr_num, xr_cats, pred_logits, er = model(batch)
                
                l_num = mse_loss(xr_num, batch.x)
                l_edge = mse_loss(er, batch.edge_attr)
                l_pred = ce_loss(pred_logits, batch.y_next)
                l_cat = sum([ce_loss(xr_cats[col], getattr(batch, f"cat_{col}")) for col in xr_cats]) / len(xr_cats)
                
                loss_total = 0
                losses_raw = [l_num, l_cat, l_edge, l_pred]
                for i, l in enumerate(losses_raw):
                    precision = torch.exp(-log_vars[i])
                    loss_total += (precision * l) + (log_vars[i] / 2)
                val_loss += loss_total.item()
                
        avg_val = val_loss / len(loader_val)
        scheduler.step(avg_val)
        
        weights = torch.exp(-log_vars).detach().cpu().numpy()
        print(f"Ep {epoch:03d} | Tr: {avg_train:.2f} | Val: {avg_val:.2f} | W: [{weights[0]:.1f}, {weights[1]:.1f}, {weights[2]:.1f}, {weights[3]:.1f}]")
        
        if avg_val < best_val_loss:
            best_val_loss = avg_val
            torch.save(model.state_dict(), CONFIG['paths']['model_save'])
            early_stop = 0
        else:
            early_stop += 1
            if early_stop >= CONFIG['training']['patience']: break

    print(f"Fin. Modelo: {CONFIG['paths']['model_save']}")

if __name__ == "__main__":
    train()