import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix
)
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import torch.optim as optim
import matplotlib.pyplot as plt

# =====================================================================
# HARDWARE DETECTION & DEVICE CONFIGURATION (GPU / CPU)
# =====================================================================
print("--- Checking Available Hardware (GPU / CPU) ---")
if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
    DEVICE_MODE = "GPU"
    print(f"[INFO] PyTorch GPU detected: {torch.cuda.get_device_name(0)}. Running on GPU acceleration.")
else:
    DEVICE = torch.device("cpu")
    DEVICE_MODE = "CPU"
    print("[INFO] No GPU detected. Running calculations on CPU.")


# =====================================================================
# PHASE 1: DATA PIPELINE & FEATURE ENGINEERING
# =====================================================================
def run_data_pipeline(file_path, congestion_threshold=80.0, filter_already_congested=True):
    """
    Loads data, engineers temporal and lagged features (so tabular models
    have comparable history to the LSTM), defines the 30-60 min future window
    target, and optionally filters out segments already congested at prediction time.
    """
    print("--- Phase 1: Loading & Preprocessing Data ---")
    df = pd.read_csv(file_path)

    # Sort chronologically by road segment and timestamp to prevent leakage
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = df.sort_values(by=['road_segment_id', 'timestamp']).reset_index(drop=True)

    # Temporal Features
    df['hour'] = df['timestamp'].dt.hour
    df['day_of_week'] = df['timestamp'].dt.dayofweek
    df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)
    df['month'] = df['timestamp'].dt.month
    df['is_rush_hour'] = (df['hour'].isin([7, 8, 9, 16, 17, 18]) & (df['is_weekend'] == 0)).astype(int)

    # Flag current congestion state at prediction time t
    df['is_currently_congested'] = (df['occupancy_pct'] >= congestion_threshold).astype(int)

    # -----------------------------------------------------------------
    # FIX 1: Add Lagged Traffic History for Tabular Models
    # Assuming 10-minute intervals, lags 1..6 give 10 to 60 mins of history
    # (Comparable to LSTM sequence window)
    # -----------------------------------------------------------------
    lag_steps = [1, 2, 3, 6]
    lag_base_cols = ['occupancy_pct', 'avg_speed_kmph', 'density_veh_per_km', 'flow_veh_per_hr']
    lag_feature_cols = []

    for col in lag_base_cols:
        if col in df.columns:
            for lag in lag_steps:
                lag_col_name = f"{col}_lag_{lag}"
                df[lag_col_name] = df.groupby('road_segment_id')[col].shift(lag)
                lag_feature_cols.append(lag_col_name)

    # Rolling 30-min (3 steps) & 60-min (6 steps) trend features
    for col in ['occupancy_pct', 'avg_speed_kmph']:
        if col in df.columns:
            df[f"{col}_roll_mean_3"] = df.groupby('road_segment_id')[col].transform(lambda x: x.rolling(3, min_periods=1).mean())
            df[f"{col}_roll_std_6"] = df.groupby('road_segment_id')[col].transform(lambda x: x.rolling(6, min_periods=1).std().fillna(0))
            lag_feature_cols.extend([f"{col}_roll_mean_3", f"{col}_roll_std_6"])

    # -----------------------------------------------------------------
    # FIX 2: Explicit Future Window Endpoints (t + 30 to t + 60 mins)
    # Assuming 10-min intervals: t+30m = shift(-3), t+40m = shift(-4),
    # t+50m = shift(-5), t+60m = shift(-6)
    # -----------------------------------------------------------------
    future_shifts = [df.groupby('road_segment_id')['occupancy_pct'].shift(-k) for k in [3, 4, 5, 6]]
    df['future_max_occupancy'] = pd.concat(future_shifts, axis=1).max(axis=1)

    # Drop rows where future window is incomplete (end of series) or lags are NaN
    df = df.dropna(subset=['future_max_occupancy'] + lag_feature_cols).reset_index(drop=True)
    df['congestion_target'] = (df['future_max_occupancy'] >= congestion_threshold).astype(int)

    # -----------------------------------------------------------------
    # FIX 3: Handle Roads Already Congested at Prediction Time
    # If predicting congestion ONSET, filter out segments already >= threshold at t
    # -----------------------------------------------------------------
    if filter_already_congested:
        before_count = len(df)
        df = df[df['is_currently_congested'] == 0].reset_index(drop=True)
        print(f"[INFO] Filtered already-congested rows (onset prediction): {before_count} -> {len(df)} rows remaining.")

    base_feature_cols = [
        'avg_speed_kmph', 'density_veh_per_km', 'avg_wait_time_s', 'occupancy_pct',
        'flow_veh_per_hr', 'queue_length_veh', 'avg_accel_ms2', 'signal_state_num',
        'incident_num', 'temp_c', 'visibility_km', 'rain_intensity_mmph',
        'channel_busy_ratio_pct', 'msg_rate_hz', 'avg_comm_delay_ms', 'rssi_dbm',
        'packet_loss_pct', 'speed_density_ratio', 'congestion_pressure',
        'wireless_congestion_intensity', 'throughput_per_queued_vehicle',
        'acceleration_directionality', 'weather_factor', 'hour', 'day_of_week',
        'is_weekend', 'month', 'is_rush_hour'
    ]
    # Keep only columns present in dataset + engineered lags
    feature_cols = [c for c in base_feature_cols if c in df.columns] + lag_feature_cols

    return df, feature_cols


# =====================================================================
# PHASE 2: CHRONOLOGICAL SPLITTING (Global Timestamp Cutoff)
# =====================================================================
def time_based_split(df, feature_cols, target_col='congestion_target'):
    """
    Splits chronologically by global timestamp so future data from one road
    never leaks into training data of another road.
    """
    print("--- Phase 2: Chronological Train/Validation/Test Split ---")

    df = df.sort_values(by=['timestamp', 'road_segment_id']).reset_index(drop=True)
    unique_times = df['timestamp'].sort_values().unique()

    train_cutoff = unique_times[int(len(unique_times) * 0.70)]
    val_cutoff = unique_times[int(len(unique_times) * 0.85)]

    train_df = df[df['timestamp'] <= train_cutoff].copy()
    val_df = df[(df['timestamp'] > train_cutoff) & (df['timestamp'] <= val_cutoff)].copy()
    test_df = df[df['timestamp'] > val_cutoff].copy()

    # Re-sort by segment and time for sequence creation
    train_df = train_df.sort_values(by=['road_segment_id', 'timestamp']).reset_index(drop=True)
    val_df = val_df.sort_values(by=['road_segment_id', 'timestamp']).reset_index(drop=True)
    test_df = test_df.sort_values(by=['road_segment_id', 'timestamp']).reset_index(drop=True)

    X_train, y_train = train_df[feature_cols], train_df[target_col]
    X_val, y_val = val_df[feature_cols], val_df[target_col]
    X_test, y_test = test_df[feature_cols], test_df[target_col]

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train.fillna(0))
    X_val_scaled = scaler.transform(X_val.fillna(0))
    X_test_scaled = scaler.transform(X_test.fillna(0))

    return (
        (X_train_scaled, y_train, train_df),
        (X_val_scaled, y_val, val_df),
        (X_test_scaled, y_test, test_df),
        scaler
    )


# =====================================================================
# PHASE 3: EVALUATION & NAIVE BASELINES
# =====================================================================
def evaluate_model(y_true, y_pred, y_prob):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    # Handle edge case where y_true has only 1 class
    try:
        roc = roc_auc_score(y_true, y_prob)
    except ValueError:
        roc = 0.0

    metrics = {
        'Accuracy': accuracy_score(y_true, y_pred),
        'Precision': precision_score(y_true, y_pred, zero_division=0),
        'Recall': recall_score(y_true, y_pred, zero_division=0),
        'F1 Score': f1_score(y_true, y_pred, zero_division=0),
        'ROC-AUC': roc,
        'PR-AUC': average_precision_score(y_true, y_prob),
        'False Positive Rate': fp / (fp + tn) if (fp + tn) > 0 else 0.0,
        'False Negative Rate': fn / (fn + tp) if (fn + tp) > 0 else 0.0,
        'Confusion Matrix': cm
    }
    return metrics


def evaluate_naive_baselines(train_df, target_df, target_col='congestion_target', congestion_threshold=80.0):
    """
    FIX 4: Implements Persistence Baseline and Historical Time-of-Week Baseline
    to prove what trained ML models add over simple rules of thumb.
    """
    y_true = target_df[target_col].values

    # 1. Persistence Baseline: Predicts congestion if current occupancy is near/above threshold
    # (Or directly uses current occupancy normalized as probability score)
    persist_prob = np.clip(target_df['occupancy_pct'].values / 100.0, 0.0, 1.0)
    persist_pred = (target_df['occupancy_pct'].values >= congestion_threshold).astype(int)

    # 2. Time-of-Week Historical Average Baseline:
    # Computes empirical probability of congestion by (day_of_week, hour) on training set
    tow_stats = (
        train_df.groupby(['day_of_week', 'hour'])[target_col]
        .mean()
        .reset_index()
        .rename(columns={target_col: 'tow_prob'})
    )
    merged = target_df[['day_of_week', 'hour']].merge(tow_stats, on=['day_of_week', 'hour'], how='left')
    tow_prob = merged['tow_prob'].fillna(train_df[target_col].mean()).values
    tow_pred = (tow_prob >= 0.5).astype(int)

    return {
        'Baseline: Persistence': (persist_prob, evaluate_model(y_true, persist_pred, persist_prob)),
        'Baseline: Time-of-Week': (tow_prob, evaluate_model(y_true, tow_pred, tow_prob))
    }


def train_tabular_models(train_data, val_data):
    print("--- Phase 3: Training Tabular ML Models ---")
    X_train, y_train, _ = train_data
    X_val, y_val, _ = val_data

    # 1. Logistic Regression
    lr = LogisticRegression(max_iter=1000, random_state=42)
    lr.fit(X_train, y_train)
    lr_val_prob = lr.predict_proba(X_val)[:, 1]

    # 2. Random Forest
    rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    rf_val_prob = rf.predict_proba(X_val)[:, 1]

    # 3. XGBoost
    xgb_device = 'cuda' if DEVICE_MODE == "GPU" else 'cpu'
    xgb = XGBClassifier(
        n_estimators=100,
        learning_rate=0.1,
        random_state=42,
        device=xgb_device,
        tree_method='hist'
    )
    xgb.fit(X_train, y_train)
    xgb_val_prob = xgb.predict_proba(X_val)[:, 1]

    models = {
        'Logistic Regression': (lr, lr_val_prob),
        'Random Forest': (rf, rf_val_prob),
        'XGBoost': (xgb, xgb_val_prob)
    }
    return models


# PyTorch LSTM Architecture & Segment-Aware Sequence Builder
class TrafficLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, num_layers=1, output_dim=1, dropout=0.2):
        super(TrafficLSTM, self).__init__()
        self.lstm = nn.LSTM(
            input_dim, hidden_dim, num_layers=num_layers,
            batch_first=True, dropout=dropout if num_layers > 1 else 0.0
        )
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(hidden_dim, 32)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(32, output_dim)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        out = self.dropout(out)
        out = self.fc1(out)
        out = self.relu(out)
        out = self.fc2(out)
        return out


def create_segment_sequences(X_scaled, df_meta, target_col='congestion_target', time_steps=6):
    """
    Builds sequences strictly within each road_segment_id so sequences never
    cross boundaries between different road segments.
    """
    Xs, ys, valid_indices = [], [], []
    df_temp = df_meta.reset_index(drop=True)

    for seg_id, group in df_temp.groupby('road_segment_id'):
        idxs = group.index.values
        if len(idxs) <= time_steps:
            continue
        for i in range(len(idxs) - time_steps):
            seq_idx = idxs[i : i + time_steps]
            target_idx = idxs[i + time_steps]
            Xs.append(X_scaled[seq_idx])
            ys.append(df_temp.loc[target_idx, target_col])
            valid_indices.append(target_idx)

    return np.array(Xs, dtype=np.float32), np.array(ys, dtype=np.float32), np.array(valid_indices)


def train_lstm_model(train_data, val_data, feature_count, time_steps=6):
    print(f"--- Training PyTorch LSTM Sequence Model on {DEVICE_MODE} ---")
    X_train, _, train_df = train_data
    X_val, _, val_df = val_data

    X_train_seq, y_train_seq, _ = create_segment_sequences(X_train, train_df, time_steps=time_steps)
    X_val_seq, y_val_seq, val_seq_idx = create_segment_sequences(X_val, val_df, time_steps=time_steps)

    train_dataset = TensorDataset(torch.tensor(X_train_seq), torch.tensor(y_train_seq))
    val_dataset = TensorDataset(torch.tensor(X_val_seq), torch.tensor(y_val_seq))

    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)

    model = TrafficLSTM(input_dim=feature_count).to(DEVICE)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    epochs = 10
    for epoch in range(epochs):
        model.train()
        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(DEVICE), batch_y.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(batch_X).squeeze(-1)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()

    model.eval()
    val_probs = []
    with torch.no_grad():
        for batch_X, _ in val_loader:
            batch_X = batch_X.to(DEVICE)
            outputs = model(batch_X).squeeze(-1)
            probs = torch.sigmoid(outputs)
            val_probs.extend(probs.cpu().numpy().tolist())

    return model, np.array(val_probs), y_val_seq, val_seq_idx


# =====================================================================
# PHASE 4: VALIDATION THRESHOLD SELECTION & COST SENSITIVITY ANALYSIS
# =====================================================================
def select_optimal_thresholds_on_val(val_probs_dict, y_val_dict, cost_ratios):
    """
    FIX 5: Selects operating thresholds strictly on VALIDATION data (no test leakage)
    and runs sensitivity analysis across multiple C_FN : C_FP cost ratios.
    """
    print("
" + "="*70)
    print("PHASE 4: VALIDATION THRESHOLD TUNING & COST SENSITIVITY ANALYSIS")
    print("="*70)

    thresholds = np.arange(0.05, 0.96, 0.05)
    sensitivity_records = []
    selected_thresholds = {}  # Stores optimal threshold per (model, cost_ratio_label)

    for ratio_label, (c_fn, c_fp) in cost_ratios.items():
        print(f"
>>> Cost Scenario: {ratio_label} (C_FN={c_fn}, C_FP={c_fp}) <<<")
        for model_name, y_prob in val_probs_dict.items():
            y_true = y_val_dict[model_name]
            best_th = 0.50
            min_cost = float('inf')

            for th in thresholds:
                y_pred = (y_prob >= th).astype(int)
                cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
                _, fp, fn, _ = cm.ravel()
                cost = (c_fn * fn) + (c_fp * fp)

                if cost < min_cost:
                    min_cost = cost
                    best_th = th

            selected_thresholds[(model_name, ratio_label)] = best_th
            sensitivity_records.append({
                'Cost_Scenario': ratio_label,
                'C_FN': c_fn,
                'C_FP': c_fp,
                'Model': model_name,
                'Val_Optimal_Threshold': round(best_th, 2),
                'Val_Min_Cost': round(min_cost, 1)
            })
            print(f"  - {model_name:<22} | Val Optimal Threshold: {best_th:.2f} | Val Min Cost: {min_cost:.1f}")

    sensitivity_df = pd.DataFrame(sensitivity_records)
    return selected_thresholds, sensitivity_df


# =====================================================================
# PHASE 5: FINAL LOCKED EVALUATION ON TEST SET
# =====================================================================
def evaluate_locked_models_on_test(
    train_data, test_data, tabular_models, lstm_model,
    selected_thresholds, primary_ratio_label="5:1 (Standard)", time_steps=6
):
    print("
" + "="*70)
    print(f"PHASE 5: FINAL TEST SET EVALUATION (USING VALIDATION-LOCKED THRESHOLDS)")
    print("="*70)

    _, _, train_df = train_data
    X_test_scaled, y_test, test_df = test_data

    # 1. Evaluate Naive Baselines on Test Set
    baseline_results = evaluate_naive_baselines(train_df, test_df)
    test_summary = {}

    for b_name, (b_prob, b_metrics) in baseline_results.items():
        test_summary[b_name] = (b_prob, b_metrics)
        print(f"
--- {b_name} ---")
        print(f"  Precision: {b_metrics['Precision']:.4f} | Recall: {b_metrics['Recall']:.4f} | "
              f"F1: {b_metrics['F1 Score']:.4f} | PR-AUC: {b_metrics['PR-AUC']:.4f}")

    # 2. Evaluate Tabular Models with Validation-Selected Thresholds
    for model_name, (model_obj, _) in tabular_models.items():
        y_prob = model_obj.predict_proba(X_test_scaled)[:, 1]
        opt_th = selected_thresholds[(model_name, primary_ratio_label)]
        y_pred = (y_prob >= opt_th).astype(int)
        metrics = evaluate_model(y_test, y_pred, y_prob)
        test_summary[model_name] = (y_prob, metrics)

        print(f"
--- {model_name} (Locked Val Threshold = {opt_th:.2f}) ---")
        print(f"  Precision: {metrics['Precision']:.4f} | Recall: {metrics['Recall']:.4f} | "
              f"F1: {metrics['F1 Score']:.4f} | PR-AUC: {metrics['PR-AUC']:.4f} | ROC-AUC: {metrics['ROC-AUC']:.4f}")
        print(f"  Confusion Matrix:
{metrics['Confusion Matrix']}")

    # 3. Evaluate LSTM with Validation-Selected Threshold
    X_test_seq, y_test_seq, _ = create_segment_sequences(X_test_scaled, test_df, time_steps=time_steps)
    if len(X_test_seq) > 0:
        lstm_model.eval()
        test_dataset = TensorDataset(torch.tensor(X_test_seq))
        test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

        lstm_probs = []
        with torch.no_grad():
            for (batch_X,) in test_loader:
                batch_X = batch_X.to(DEVICE)
                outputs = lstm_model(batch_X).squeeze(-1)
                probs = torch.sigmoid(outputs)
                lstm_probs.extend(probs.cpu().numpy().tolist())

        lstm_probs = np.array(lstm_probs)
        opt_th_lstm = selected_thresholds[('LSTM', primary_ratio_label)]
        lstm_pred = (lstm_probs >= opt_th_lstm).astype(int)
        lstm_metrics = evaluate_model(y_test_seq, lstm_pred, lstm_probs)
        test_summary['LSTM'] = (lstm_probs, lstm_metrics)

        print(f"
--- LSTM (Locked Val Threshold = {opt_th_lstm:.2f}) ---")
        print(f"  Precision: {lstm_metrics['Precision']:.4f} | Recall: {lstm_metrics['Recall']:.4f} | "
              f"F1: {lstm_metrics['F1 Score']:.4f} | PR-AUC: {lstm_metrics['PR-AUC']:.4f} | ROC-AUC: {lstm_metrics['ROC-AUC']:.4f}")
        print(f"  Confusion Matrix:
{lstm_metrics['Confusion Matrix']}")

    return test_summary, y_test, y_test_seq


# =====================================================================
# MAIN EXECUTION SCRIPT
# =====================================================================
if __name__ == "__main__":
    file_path = "vanet_traffic_data.csv"

    # Define plausible operational cost ratios (C_FN : C_FP)
    COST_RATIOS = {
        "1:1 (Symmetric)": (1.0, 1.0),
        "5:1 (Standard)": (5.0, 1.0),
        "10:1 (Safety-Critical)": (10.0, 1.0)
    }

    try:
        # Step 1: Data Pipeline (with lags & already-congested handling)
        df, feature_cols = run_data_pipeline(
            file_path,
            congestion_threshold=80.0,
            filter_already_congested=True
        )

        # Step 2: Chronological Split
        train_data, val_data, test_data, scaler = time_based_split(df, feature_cols)
        _, y_val, val_df = val_data

        # Step 3: Train Tabular Models & LSTM
        tabular_models = train_tabular_models(train_data, val_data)
        lstm_model, lstm_val_prob, y_val_seq, _ = train_lstm_model(
            train_data, val_data, feature_count=len(feature_cols), time_steps=6
        )

        # Collect Validation Probabilities for Threshold Tuning
        val_probs_dict = {name: probs for name, (_, probs) in tabular_models.items()}
        val_probs_dict['LSTM'] = lstm_val_prob

        y_val_dict = {name: y_val.values for name in tabular_models.keys()}
        y_val_dict['LSTM'] = y_val_seq

        # Step 4: Validation Threshold Selection & Cost Sensitivity Analysis
        selected_thresholds, sensitivity_df = select_optimal_thresholds_on_val(
            val_probs_dict, y_val_dict, COST_RATIOS
        )
        print("
--- Threshold Sensitivity Table Across Cost Ratios ---")
        print(sensitivity_df.to_string(index=False))

        # Step 5: Locked Evaluation on Test Set
        test_summary, y_test, y_test_seq = evaluate_locked_models_on_test(
            train_data, test_data, tabular_models, lstm_model,
            selected_thresholds, primary_ratio_label="5:1 (Standard)", time_steps=6
        )

    except FileNotFoundError:
        print(f"Note: '{file_path}' was not found in the current directory. Please ensure the dataset is available.")
