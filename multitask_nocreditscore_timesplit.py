import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import LabelEncoder, RobustScaler
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torch.nn.utils.rnn import pad_sequence
import math
import warnings

# --- CONFIGURACIÓN DEL SISTEMA ---
warnings.filterwarnings("ignore")
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Dispositivo de cómputo activo: {DEVICE}")

# ==============================================================================
# 0. CONFIGURACIÓN GLOBAL Y PONDERACIÓN DE TAREAS
# ==============================================================================
CONFIG = {
    # Arquitectura del Transformer
    'd_model': 64,         # Dimensión del espacio latente
    'nhead': 4,             # Número de cabezales de atención
    'num_layers': 2,        # Profundidad del encoder
    'dropout': 0.3,         # Porcentaje de neuronas apagadas
    'activation': 'gelu',   # Activación (relu o gelu)

    # Parámetros de Entrenamiento
    'batch_size': 64,
    'lr': 1e-4,             # Tasa de aprendizaje
    'weight_decay': 1e-2,   # Regularización L2
    'max_epochs': 100,
    'patience': 10,         # Early Stopping

    # Configuración de Datos
    'val_size': 0.15,
    'test_size': 0.15,
    'seed': 777,

    # Ponderación de la Función de Pérdida (Multi-Task Loss Balancing)
    # Define la importancia relativa de cada tarea en el gradiente total
    'lambda_outcome': 1.0,      # Clasificación: Resultado final del caso
    'lambda_next_act': 1.0,     # Clasificación: Siguiente actividad inmediata
    'lambda_rem_time': 0.5,     # Regresión: Tiempo restante del caso
    'lambda_selected': 1.5      # Clasificación: Selección de oferta (Solo en ofertas)
}

# ==============================================================================
# 1. DATASET MULTITAREA
# ==============================================================================
class BPIDataset(Dataset):
    def __init__(self, cat_matrix, num_matrix, targets, samples):
        """
        Dataset optimizado que almacena las matrices completas y accede mediante índices.
        
        Args:
            cat_matrix: Matriz numpy con features categóricas.
            num_matrix: Matriz numpy con features numéricas.
            targets: Diccionario con arrays numpy para cada target (outcome, next, time, selected, mask).
            samples: Lista de tuplas (start_idx, end_idx, target_idx).
        """
        self.cat_matrix = cat_matrix
        self.num_matrix = num_matrix
        
        # Desempaquetado de targets para acceso rápido
        self.y_outcome = targets['outcome']
        self.y_next_act = targets['next_act']
        self.y_rem_time = targets['rem_time']
        self.y_selected = targets['selected']
        self.mask_selected = targets['mask_selected']
        
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        start, end, target_idx = self.samples[idx]
        
        return {
            'x_cat': torch.tensor(self.cat_matrix[start:end], dtype=torch.long),
            'x_num': torch.tensor(self.num_matrix[start:end], dtype=torch.float32),
            # Targets correspondientes al último evento de la secuencia (target_idx)
            'y_outcome': torch.tensor(self.y_outcome[target_idx], dtype=torch.long),
            'y_next_act': torch.tensor(self.y_next_act[target_idx], dtype=torch.long),
            'y_rem_time': torch.tensor(self.y_rem_time[target_idx], dtype=torch.float32),
            'y_selected': torch.tensor(self.y_selected[target_idx], dtype=torch.float32),
            'mask_selected': torch.tensor(self.mask_selected[target_idx], dtype=torch.float32)
        }

# ==============================================================================
# 2. PROCESADOR DE DATOS (PREPARACIÓN MULTITAREA)
# ==============================================================================
class BPI2017MultiTaskProcessor:
    def __init__(self):
        # Variables categóricas
        self.cat_cols = [
            'concept:name', 'lifecycle:transition', 'org:resource', 
            'case:LoanGoal', 'case:ApplicationType',
            'Action', 'EventOrigin', 'Preaccepted', 'offer_rank' 
        ]
        
        # Variables numéricas (CreditScore eliminado por posible data leakage)
        self.num_cols = [
            'case:RequestedAmount', 'OfferedAmount', # CreditScore eliminado
            'MonthlyCost', 'NumberOfTerms', 'FirstWithdrawalAmount',
            'devolution_amount', 'interest_amount', 'interest_rate',
            'log_delta_time', 'log_elapsed_time', 
            'sin_hour', 'cos_hour', 'sin_weekday', 'cos_weekday', 
            'sin_day', 'cos_day', 'sin_month', 'cos_month', 'year',
            'ratio_offer_request', 'log_daily_workload','diff_monthly_cost'
        ]
        
        self.cat_encoders = {}
        self.outcome_encoder = LabelEncoder()
        # Next activity usa el mismo encoder que concept:name
        
        self.scaler = RobustScaler()
        self.num_medians = None 
        
        # Metadatos de dimensiones
        self.cat_dims = {} 
        self.emb_dims = {} 
        self.num_classes_outcome = 0
        self.num_classes_next = 0

    def get_emb_dim(self, cardinality):
        """Calcula una dimensión de embedding razonable basada en la cardinalidad."""
        return min(50, (cardinality + 1) // 2)

    def prepare_dataframe(self, df):
        """Realiza la limpieza inicial y la ingeniería de características."""
        print(">> Ejecutando ingeniería de características...")
        df = df.copy()
        
        # Estandarización Temporal
        df['time:timestamp'] = pd.to_datetime(df['time:timestamp'], format='mixed')
        df = df.sort_values(by=['case:concept:name', 'time:timestamp']).reset_index(drop=True)

        # 1. Ratio Oferta/Demanda (Evitar división por cero)
        # Si OfferedAmount es 0 o NaN, el ratio será 0.
        eps = 1e-6
        df['ratio_offer_request'] = df['OfferedAmount'].fillna(0) / (df['case:RequestedAmount'] + eps)
        approx_monthly = df['case:RequestedAmount'] / (df['NumberOfTerms'].replace(0, 1))
        df['diff_monthly_cost'] = df['MonthlyCost'].fillna(0) - approx_monthly
        # 3. Workload (Versión simplificada: Conteo acumulado de eventos por día)
        # Un proxy de qué tan ocupado está el banco ese día
        df['date_day'] = df['time:timestamp'].dt.date
        workload = df.groupby('date_day')['case:concept:name'].count()
        df['daily_workload'] = df['date_day'].map(workload).fillna(0)
        # Normalizamos workload logarítmicamente
        df['log_daily_workload'] = np.log1p(df['daily_workload'])
        
        # Normalización de columna Accepted
        if 'Accepted' in df.columns: df.rename(columns={'Accepted': 'Preaccepted'}, inplace=True)
        map_bool = {'True': 1, 'False': 0, True: 1, False: 0, 'Unknown': -1}
        df['Preaccepted'] = df['Preaccepted'].map(map_bool).fillna(-1).astype(int)
        
        # Ingeniería Temporal (Deltas)
        df['prev_time'] = df.groupby('case:concept:name')['time:timestamp'].shift(1)
        delta = (df['time:timestamp'] - df['prev_time']).dt.total_seconds().fillna(0)
        df['log_delta_time'] = np.log1p(delta)
        
        start_times = df.groupby('case:concept:name')['time:timestamp'].transform('min')
        elapsed = (df['time:timestamp'] - start_times).dt.total_seconds().fillna(0)
        df['log_elapsed_time'] = np.log1p(elapsed)
        
        # Características Cíclicas
        dt = df['time:timestamp'].dt
        df['sin_hour'] = np.sin(2 * np.pi * dt.hour / 24.0); df['cos_hour'] = np.cos(2 * np.pi * dt.hour / 24.0)
        df['sin_weekday'] = np.sin(2 * np.pi * dt.dayofweek / 7.0); df['cos_weekday'] = np.cos(2 * np.pi * dt.dayofweek / 7.0)
        df['sin_day'] = np.sin(2 * np.pi * (dt.day - 1) / dt.daysinmonth); df['cos_day'] = np.cos(2 * np.pi * (dt.day - 1) / dt.daysinmonth)
        df['sin_month'] = np.sin(2 * np.pi * (dt.month - 1) / 12.0); df['cos_month'] = np.cos(2 * np.pi * (dt.month - 1) / 12.0)
        df['year'] = dt.year.astype(float)
        
        # Target Binario 'Selected'
        map_selected = {'True': 1, True: 1}
        df['Selected'] = df['Selected'].map(map_selected).fillna(0).astype(int)
        
        return df

    def fit(self, df):
        """Ajusta los codificadores y escaladores con los datos de entrenamiento."""
        print(">> Ajustando transformadores (Fit)...")
        
        # 1. Encoders Categóricos (Inputs)
        for col in self.cat_cols:
            le = LabelEncoder()
            vals = df[col].fillna('UNKNOWN').astype(str).unique()
            le.fit(vals)
            self.cat_encoders[col] = le
            cardinality = len(le.classes_) + 1 # +1 para padding
            self.cat_dims[col] = cardinality
            self.emb_dims[col] = self.get_emb_dim(cardinality)
            
        # 2. Scaler Numérico
        self.num_medians = df[self.num_cols].median()
        df_filled = df[self.num_cols].fillna(self.num_medians)
        self.scaler.fit(df_filled)

        # 3. Targets
        # Outcome del Caso
        self.outcome_encoder.fit(df['Outcome_case'])
        self.num_classes_outcome = len(self.outcome_encoder.classes_)
        
        # Next Activity (usa el encoder de concept:name + 1 para token de FIN)
        self.num_classes_next = len(self.cat_encoders['concept:name'].classes_) + 1

    def transform(self, df):
        """Prepara las matrices y objetivos para el entrenamiento multitarea."""
        print(">> Generando estructuras para Multi-Task Learning...")
        df = df.copy()
        
        # 1. Procesamiento Matriz Numérica
        nan_mask = df[self.num_cols].isna()
        df_temp_num = df[self.num_cols].fillna(self.num_medians)
        num_matrix = self.scaler.transform(df_temp_num)
        num_matrix[nan_mask] = -1 # Valor especial para nulos tras escalado
        
        # 2. Procesamiento Matriz Categórica
        cat_matrices = []
        for col in self.cat_cols:
            le = self.cat_encoders[col]
            mapping = dict(zip(le.classes_, range(1, len(le.classes_) + 1)))
            indices = df[col].fillna('UNKNOWN').astype(str).map(mapping).fillna(0).astype(int).values
            cat_matrices.append(indices.reshape(-1, 1))
        cat_matrix = np.hstack(cat_matrices)
        
        # 3. Preparación de Targets
        
        # A. Outcome Final (Replicado para cada evento del caso)
        raw_outcomes = self.outcome_encoder.transform(df['Outcome_case'])
        outcome_map = dict(zip(df['case:concept:name'], raw_outcomes))
        
        # B. Remaining Time (Calculado dinámicamente)
        case_end_times = df.groupby('case:concept:name')['time:timestamp'].transform('max')
        rem_seconds = (case_end_times - df['time:timestamp']).dt.total_seconds().clip(lower=0)
        y_rem_time_array = np.log1p(rem_seconds).values.astype(np.float32)
        
        # C. Selected (Directo de la columna)
        y_selected_array = df['Selected'].values.astype(np.float32)
        
        # D. Mask Selected (1 si es oferta, 0 si no)
        # Asumimos que 'EventOrigin' == 'Offer' identifica las ofertas
        mask_selected_array = (df['EventOrigin'] == 'Offer').astype(np.float32).values
        
        # E. Arrays para llenado iterativo
        y_outcome_array = np.zeros(len(df), dtype=int)
        y_next_act_array = np.zeros(len(df), dtype=int)
        
        # Agrupación eficiente
        grouped = df.groupby('case:concept:name')
        group_indices = grouped.indices
        
        # Rellenado de Outcome (mapa)
        for case_id, idxs in group_indices.items():
            y_outcome_array[idxs] = outcome_map[case_id]
            
        case_indices = []
        
        print(f"   Indexando secuencias de {len(group_indices)} casos...")
        
        for case_id, indices in group_indices.items():
            if len(indices) < 2: continue
            
            start_global = indices[0]
            length = len(indices)
            
            # Iteramos hasta length - 1.
            # El último evento del caso NO se usa como input para predecir 'Next Activity',
            # porque no hay actividad siguiente (es el fin).
            for i in range(length - 1):
                current_idx_global = start_global + i       # Índice del último evento del input (t)
                next_idx_global = start_global + i + 1      # Índice del evento siguiente (t+1)
                
                # Target Next Activity: Es el código de la actividad en t+1
                # cat_matrix col 0 es 'concept:name'
                next_act_code = cat_matrix[next_idx_global, 0]
                y_next_act_array[current_idx_global] = next_act_code
                
                # Registro de la muestra:
                # Input: desde start_global hasta current_idx_global (inclusive)
                # Targets: situados en current_idx_global (outcome, rem_time, selected actual) 
                #          y next_act (calculado arriba).
                case_indices.append((start_global, next_idx_global, current_idx_global))
                
        targets = {
            'outcome': y_outcome_array,
            'next_act': y_next_act_array,
            'rem_time': y_rem_time_array,
            'selected': y_selected_array,
            'mask_selected': mask_selected_array
        }
                
        return BPIDataset(cat_matrix, num_matrix, targets, case_indices)

# ==============================================================================
# 3. ARQUITECTURA TRANSFORMER MULTITAREA
# ==============================================================================
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]

class BPIMultiTaskTransformer(nn.Module):
    def __init__(self, cat_dims, emb_dims, cat_cols_ordered, num_numerical, 
                 num_outcomes, num_next_acts,
                 d_model=128, nhead=4, num_layers=3, dropout=0.1, activation='gelu'):
        super().__init__()
        
        # 1. Capas de Embedding
        self.embeddings = nn.ModuleDict()
        total_emb_dim = 0
        self.cat_cols_ordered = cat_cols_ordered
        
        for col in cat_cols_ordered:
            self.embeddings[col] = nn.Embedding(cat_dims[col], emb_dims[col], padding_idx=0)
            total_emb_dim += emb_dims[col]
            
        # 2. Proyección de Variables Numéricas
        act_layer = nn.GELU() if activation == 'gelu' else nn.ReLU()
        self.num_proj = nn.Sequential(
            nn.Linear(num_numerical, 64), nn.LayerNorm(64), act_layer, nn.Dropout(dropout),
            nn.Linear(64, 64), act_layer, nn.Linear(64, 32), nn.LayerNorm(32)
        )
        
        # 3. Backbone (Encoder Transformer)
        self.input_proj = nn.Linear(total_emb_dim + 32, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        self.transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, batch_first=True, dropout=dropout, activation=activation), 
            num_layers=num_layers
        )
        
        # 4. Cabezales de Predicción (Multi-Task Heads)
        # Outcome: Clasificación Multiclase
        self.head_outcome = nn.Linear(d_model, num_outcomes)
        
        # Next Activity: Clasificación Multiclase
        self.head_next = nn.Linear(d_model, num_next_acts)
        
        # Remaining Time: Regresión
        self.head_rem_time = nn.Linear(d_model, 1)
        
        # Selected: Clasificación Binaria (Solo relevante para ofertas)
        self.head_selected = nn.Linear(d_model, 1)

    def forward(self, x_cat, x_num, mask):
        # Embeddings Categóricos
        emb_outputs = [self.embeddings[col](x_cat[:, :, i]) for i, col in enumerate(self.cat_cols_ordered)]
        x_c = torch.cat(emb_outputs, dim=-1)
        
        # Proyección Numérica
        x_n = self.num_proj(x_num)
        
        # Fusión y Transformer
        x = torch.cat([x_c, x_n], dim=-1)
        x = self.input_proj(x)
        x = self.pos_encoder(x)
        x = self.transformer(x, src_key_padding_mask=~mask)
        
        # Pooling: Tomamos el vector del último evento de cada secuencia
        last_idx = mask.sum(dim=1).long() - 1
        x_last = x[torch.arange(x.size(0)), last_idx]
        
        # Predicciones Independientes
        out_outcome = self.head_outcome(x_last)
        out_next = self.head_next(x_last)
        out_rem_time = self.head_rem_time(x_last).squeeze(-1)
        out_selected = self.head_selected(x_last).squeeze(-1)
        
        return out_outcome, out_next, out_rem_time, out_selected

# ==============================================================================
# 4. UTILIDADES Y ENTRENAMIENTO
# ==============================================================================
def pad_collate(batch):
    """Realiza padding y apila los tensores del batch."""
    x_c = pad_sequence([b['x_cat'] for b in batch], batch_first=True, padding_value=0)
    x_n = pad_sequence([b['x_num'] for b in batch], batch_first=True, padding_value=0)
    lengths = torch.tensor([len(b['x_cat']) for b in batch])
    mask = torch.arange(x_c.size(1))[None, :] < lengths[:, None]
    
    return {
        'x_cat': x_c, 
        'x_num': x_n, 
        'mask': mask,
        'y_outcome': torch.stack([b['y_outcome'] for b in batch]),
        'y_next_act': torch.stack([b['y_next_act'] for b in batch]),
        'y_rem_time': torch.stack([b['y_rem_time'] for b in batch]),
        'y_selected': torch.stack([b['y_selected'] for b in batch]),
        'mask_selected': torch.stack([b['mask_selected'] for b in batch])
    }

if __name__ == "__main__":
    print("INICIANDO ENTRENAMIENTO MULTITAREA (Outcome + NextAct + Time + Selected)")
    
    try:
        df = pd.read_csv('bpi_2017_forwardfill.csv')
    except FileNotFoundError:
        print("!! Error: Archivo CSV no encontrado.")
        exit()

    # Procesamiento
    proc = BPI2017MultiTaskProcessor()
    df_clean = proc.prepare_dataframe(df)
    
    # ==========================================
    # SPLIT CRONOLÓGICO (Temporal)
    # ==========================================
    print(">> Realizando Split Cronológico...")

    # 1. Obtenemos la fecha de inicio de cada caso
    case_start_times = df_clean.groupby('case:concept:name')['time:timestamp'].min()
    
    # 2. Ordenamos los casos del más antiguo al más reciente
    sorted_cases = case_start_times.sort_values().index.tolist()
    
    # 3. Calculamos los puntos de corte según los porcentajes del CONFIG
    n_total = len(sorted_cases)
    n_val = int(n_total * CONFIG['val_size'])
    n_test = int(n_total * CONFIG['test_size'])
    n_train = n_total - n_val - n_test  # El resto para Train
    
    # 4. Asignamos los IDs (Past -> Future)
    train_ids = sorted_cases[:n_train]
    val_ids = sorted_cases[n_train : n_train + n_val]
    test_ids = sorted_cases[n_train + n_val :] # Reservamos lo más reciente para test final

    # 5. Verificación de Fechas
    def get_date_range(ids, name):
        if not ids: return
        dates = case_start_times[ids]
        print(f"   {name}: {len(ids)} casos | {dates.min().date()} -> {dates.max().date()}")

    get_date_range(train_ids, "Train")
    get_date_range(val_ids, "Val  ")
    # Nota: Test ids se guardan pero no se usan en este script de entrenamiento
    
    # Creación de DataFrames
    df_train = df_clean[df_clean['case:concept:name'].isin(train_ids)].copy()
    df_val = df_clean[df_clean['case:concept:name'].isin(val_ids)].copy()

    print(f"Splits: Train {len(train_ids)} | Val {len(val_ids)}")

    # Fit (Solo Train) y Transform
    proc.fit(df_train) 
    ds_train = proc.transform(df_train)
    ds_val = proc.transform(df_val)
    
    dl_train = DataLoader(ds_train, batch_size=CONFIG['batch_size'], shuffle=True, collate_fn=pad_collate, num_workers=0)
    dl_val = DataLoader(ds_val, batch_size=CONFIG['batch_size'], shuffle=False, collate_fn=pad_collate, num_workers=0)
    
    # Instanciación del Modelo
    model = BPIMultiTaskTransformer(
        cat_dims=proc.cat_dims, 
        emb_dims=proc.emb_dims, 
        cat_cols_ordered=proc.cat_cols,
        num_numerical=len(proc.num_cols), 
        num_outcomes=proc.num_classes_outcome,
        num_next_acts=proc.num_classes_next,
        d_model=CONFIG['d_model'], 
        nhead=CONFIG['nhead'], 
        num_layers=CONFIG['num_layers'],
        dropout=CONFIG['dropout'], 
        activation=CONFIG['activation']
    ).to(DEVICE)
    
    # Definición de Funciones de Pérdida
    crit_cls = nn.CrossEntropyLoss(label_smoothing=0.1) #Label smoothing suaviza la clasificación
    crit_reg = nn.HuberLoss(delta=1.0) # Robusto a outliers temporales
    # MEJORA PARA SELECTED: Usar pesos positivos (Pos Weight)
    # Si hay pocas ofertas aceptadas (Selected=1), le damos más peso a los 1.
    # Calcula esto basándote en tu df_train real:
    num_neg = (df_train['Selected'] == 0).sum()
    num_pos = (df_train['Selected'] == 1).sum()
    pos_weight = torch.tensor([num_neg / num_pos]).to(DEVICE)
    
    crit_bin = nn.BCEWithLogitsLoss(reduction='none', pos_weight=pos_weight)
    #crit_bin = nn.BCEWithLogitsLoss(reduction='none') # (Si no quieres calcular pesos ahora)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG['lr'], weight_decay=CONFIG['weight_decay'])
    #scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, 
        T_0=10,      # Primer reinicio a la época 10
        T_mult=2,    # El siguiente a la 10+20=30, el siguiente a 30+40=70...
        eta_min=1e-6 # Suelo del Learning Rate
    )
    
    best_loss = float('inf')
    patience_counter = 0
    
    print(">> Comenzando Bucle de Entrenamiento...")
    
    for epoch in range(CONFIG['max_epochs']):
        model.train()
        train_losses = []
        
        for batch in dl_train:
            args = {k: v.to(DEVICE) for k,v in batch.items()}
            optimizer.zero_grad()
            
            # Forward Pass (Devuelve 4 predicciones)
            p_out, p_next, p_time, p_sel = model(args['x_cat'], args['x_num'], args['mask'])
            
            # Cálculo de Pérdidas Individuales
            l_outcome = crit_cls(p_out, args['y_outcome'])
            l_next = crit_cls(p_next, args['y_next_act'])
            l_time = crit_reg(p_time, args['y_rem_time'])
            
            # Pérdida de Selected: Solo cuenta si mask_selected es 1 (Es Oferta)
            # Se calcula el error binario, se multiplica por la máscara y se normaliza
            raw_sel_loss = crit_bin(p_sel, args['y_selected'])
            mask_sel = args['mask_selected']
            l_selected = (raw_sel_loss * mask_sel).sum() / (mask_sel.sum() + 1e-6)
            
            # Pérdida Total Ponderada
            total_loss = (
                CONFIG['lambda_outcome'] * l_outcome +
                CONFIG['lambda_next_act'] * l_next +
                CONFIG['lambda_rem_time'] * l_time +
                CONFIG['lambda_selected'] * l_selected
            )
            
            total_loss.backward()
            optimizer.step()
            train_losses.append(total_loss.item())
            
        avg_train = np.mean(train_losses)
        
        # Validación
        model.eval()
        val_losses = []
        # Acumuladores para métricas individuales
        val_l_out = []
        val_l_next = []
        val_l_time = []
        val_l_sel = []

        with torch.no_grad():
            for batch in dl_val:
                args = {k: v.to(DEVICE) for k,v in batch.items()}
                
                p_out, p_next, p_time, p_sel = model(args['x_cat'], args['x_num'], args['mask'])
                
                # Calcular pérdidas individuales
                l_outcome_batch = crit_cls(p_out, args['y_outcome'])
                l_next_batch = crit_cls(p_next, args['y_next_act'])
                l_time_batch = crit_reg(p_time, args['y_rem_time'])
                
                raw_sel_loss = crit_bin(p_sel, args['y_selected'])
                mask_sel = args['mask_selected']
                # Protección div por cero en validación
                denom = mask_sel.sum() + 1e-6
                l_selected_batch = (raw_sel_loss * mask_sel).sum() / denom
                
                # Guardar valores para promedio
                val_l_out.append(l_outcome_batch.item())
                val_l_next.append(l_next_batch.item())
                val_l_time.append(l_time_batch.item())
                val_l_sel.append(l_selected_batch.item())

                # Loss ponderada total
                val_loss = (
                    CONFIG['lambda_outcome'] * l_outcome_batch +
                    CONFIG['lambda_next_act'] * l_next_batch +
                    CONFIG['lambda_rem_time'] * l_time_batch +
                    CONFIG['lambda_selected'] * l_selected_batch
                )
                val_losses.append(val_loss.item())
                
        avg_val = np.mean(val_losses)
        
        # Imprimir promedios
        print(f"Epoch {epoch+1} | Train Loss: {avg_train:.4f} | Val Loss: {avg_val:.4f}")
        print(f"  [Val Breakdown] Out: {np.mean(val_l_out):.4f} | Next: {np.mean(val_l_next):.4f} | Time: {np.mean(val_l_time):.4f} | Sel: {np.mean(val_l_sel):.4f}")
        
        #scheduler.step(avg_val)   #optimizador reducelr
        scheduler.step()   #optimizador cosine
        # Obtenemos el LR actual para printarlo (útil para ver los reinicios)
        current_lr = optimizer.param_groups[0]['lr']
        print(f"  -> LR actual: {current_lr:.6f}")
        
        if avg_val < best_loss:
            best_loss = avg_val
            patience_counter = 0
            fname = (
                f"best_model_nocredit_"
                f"dm{CONFIG['d_model']}_"       # Dimension Model
                f"nl{CONFIG['num_layers']}_"    # Num Layers
                f"nh{CONFIG['nhead']}_"         # Num Heads
                f"{CONFIG['activation']}_drop{CONFIG['dropout']}"             # Activacion
                f".pth"
            )
            torch.save(model.state_dict(), fname)
            print(f"  Modelo guardado: {fname}")
        else:
            patience_counter += 1
            if patience_counter >= CONFIG['patience']:
                print("Early Stopping activado.")
                break