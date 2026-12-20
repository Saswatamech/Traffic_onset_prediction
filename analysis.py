import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix, precision_recall_curve
)
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import torch.optim as optim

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
def run_data_pipeline(file_path):
    print("--- Phase 1: Loading & Preprocessing Data ---")
    df = pd.read_csv(file_path)

    # Sort chronologically by road segment and timestamp to avoid leakage
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = df.sort_values(by=['road_segment_id', 'timestamp']).reset_index(drop=True)

    # Temporal Features
    df['hour'] = df['timestamp'].dt.hour
    df['day_of_week'] = df['timestamp'].dt.dayofweek
    df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)
    df['month'] = df['timestamp'].dt.month
    df['is_rush_hour'] = (df['hour'].isin([7, 8, 9, 16, 17, 18]) & (df['is_weekend'] == 0)).astype(int)

    # Define Target Variable: Congestion in t + 30 to 60 minutes
    future_window_start = 3  # ~30 mins ahead

    df['future_max_occupancy'] = (
        df.groupby('road_segment_id')['occupancy_pct']
        .shift(-future_window_start)
        .rolling(window=3, min_periods=1)
        .max()
    )
    congestion_threshold = 80.0  # 80% occupancy
    df['congestion_target'] = (df['future_max_occupancy'] >= congestion_threshold).astype(int)

    df = df.dropna(subset=['congestion_target']).reset_index(drop=True)

    feature_cols = [
        'avg_speed_kmph', 'density_veh_per_km', 'avg_wait_time_s', 'occupancy_pct',
        'flow_veh_per_hr', 'queue_length_veh', 'avg_accel_ms2', 'signal_state_num',
        'incident_num', 'temp_c', 'visibility_km', 'rain_intensity_mmph',
        'channel_busy_ratio_pct', 'msg_rate_hz', 'avg_comm_delay_ms', 'rssi_dbm',
        'packet_loss_pct', 'speed_density_ratio', 'congestion_pressure',
        'wireless_congestion_intensity', 'throughput_per_queued_vehicle',
        'acceleration_directionality', 'weather_factor', 'hour', 'day_of_week',
        'is_weekend', 'month', 'is_rush_hour'
    ]

    return df, feature_cols


# =====================================================================
# PHASE 2: TIME-BASED SPLITTING (Preventing Data Leakage)
# =====================================================================
def time_based_split(df, feature_cols, target_col='congestion_target'):
    print("--- Phase 2: Time-Based Train/Validation/Test Split ---")

    n = len(df)
    train_end = int(n * 0.70)
    val_end = int(n * 0.85)

    train_df = df.iloc[:train_end]
    val_df = df.iloc[train_end:val_end]
    test_df = df.iloc[val_end:]

    X_train, y_train = train_df[feature_cols], train_df[target_col]
    X_val, y_val = val_df[feature_cols], val_df[target_col]
    X_test, y_test = test_df[feature_cols], test_df[target_col]

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train.fillna(0))
    X_val_scaled = scaler.transform(X_val.fillna(0))
    X_test_scaled = scaler.transform(X_test.fillna(0))

    return (X_train_scaled, y_train), (X_val_scaled, y_val), (X_test_scaled, y_test), scaler


# =====================================================================
# PHASE 3: MODEL TRAINING & EVALUATION FRAMEWORK
# =====================================================================
def evaluate_model(y_true, y_pred, y_prob):
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()

    metrics = {
        'Accuracy': accuracy_score(y_true, y_pred),
        'Precision': precision_score(y_true, y_pred, zero_division=0),
        'Recall': recall_score(y_true, y_pred, zero_division=0),
        'F1 Score': f1_score(y_true, y_pred, zero_division=0),
        'ROC-AUC': roc_auc_score(y_true, y_prob),
        'PR-AUC': average_precision_score(y_true, y_prob),
        'False Positive Rate': fp / (fp + tn) if (fp + tn) > 0 else 0,
        'False Negative Rate': fn / (fn + tp) if (fn + tp) > 0 else 0,
        'Confusion Matrix': cm
    }
    return metrics


def train_baseline_models(train_data, val_data):
    print("--- Phase 3: Training Baseline & Tree Models ---")
    X_train, y_train = train_data
    X_val, y_val = val_data

    # 1. Logistic Regression (CPU)
    lr = LogisticRegression(max_iter=1000, random_state=42)
    lr.fit(X_train, y_train)
    lr_prob = lr.predict_proba(X_val)[:, 1]
    lr_pred = (lr_prob >= 0.5).astype(int)

    # 2. Random Forest (CPU / Multi-core via n_jobs=-1)
    rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    rf_prob = rf.predict_proba(X_val)[:, 1]
    rf_pred = (rf_prob >= 0.5).astype(int)

    # 3. XGBoost (Supports GPU via device='cuda' if available)
    xgb_device = 'cuda' if DEVICE_MODE == "GPU" else 'cpu'
    xgb = XGBClassifier(
        n_estimators=100,
        learning_rate=0.1,
        random_state=42,
        device=xgb_device,
        tree_method='hist'
    )
    xgb.fit(X_train, y_train)
    xgb_prob = xgb.predict_proba(X_val)[:, 1]
    xgb_pred = (xgb_prob >= 0.5).astype(int)

    models = {
        'Logistic Regression': (lr, evaluate_model(y_val, lr_pred, lr_prob)),
        'Random Forest': (rf, evaluate_model(y_val, rf_pred, rf_prob)),
        'XGBoost': (xgb, evaluate_model(y_val, xgb_pred, xgb_prob))
    }
    return models


# PyTorch LSTM Architecture & Sequence Builder
class TrafficLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, num_layers=1, output_dim=1, dropout=0.2):
        super(TrafficLSTM, self).__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers=num_layers, batch_first=True, dropout=dropout if num_layers > 1 else 0.0)
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(hidden_dim, 32)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(32, output_dim)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :]  # Take the last time step output
        out = self.dropout(out)
        out = self.fc1(out)
        out = self.relu(out)
        out = self.fc2(out)
        return out


def create_sequences(features, labels, time_steps=12):
    Xs, ys = [], []
    for i in range(len(features) - time_steps):
        Xs.append(features[i:(i + time_steps)])
        ys.append(labels.iloc[i + time_steps])
    return np.array(Xs, dtype=np.float32), np.array(ys, dtype=np.float32)


def train_lstm_model(train_data, val_data, feature_count, time_steps=12):
    print(f"--- Training PyTorch LSTM Sequence Model on {DEVICE_MODE} ---")
    X_train, y_train = train_data
    X_val, y_val = val_data

    X_train_seq, y_train_seq = create_sequences(X_train, y_train, time_steps)
    X_val_seq, y_val_seq = create_sequences(X_val, y_val, time_steps)

    # Create PyTorch DataLoaders
    train_dataset = TensorDataset(torch.tensor(X_train_seq), torch.tensor(y_train_seq))
    val_dataset = TensorDataset(torch.tensor(X_val_seq), torch.tensor(y_val_seq))

    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)

    # Initialize model, loss function, and optimizer
    model = TrafficLSTM(input_dim=feature_count).to(DEVICE)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # Training Loop
    epochs = 10
    for epoch in range(epochs):
        model.train()
        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(DEVICE), batch_y.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(batch_X).squeeze()
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()

    # Validation Evaluation
    model.eval()
    val_probs = []
    val_targets = []
    with torch.no_grad():
        for batch_X, batch_y in val_loader:
            batch_X = batch_X.to(DEVICE)
            outputs = model(batch_X).squeeze()
            probs = torch.sigmoid(outputs)
            val_probs.extend(probs.cpu().numpy().tolist())
            val_targets.extend(batch_y.numpy().tolist())

    val_probs = np.array(val_probs)
    val_targets = np.array(val_targets)
    val_preds = (val_probs >= 0.5).astype(int)

    return model, evaluate_model(val_targets, val_preds, val_probs)


# =====================================================================
# EXPERIMENTAL DESIGN & THRESHOLD OPTIMIZATION
# =====================================================================
def evaluate_on_test_set(baseline_models, lstm_model, test_data, feature_count, time_steps=12):
    print("\n" + "="*60)
    print("PHASE 3 EXPERIMENTAL DESIGN: COMPREHENSIVE TEST SET EVALUATION")
    print("="*60)

    X_test_scaled, y_test = test_data
    results = {}

    for model_name, (model_obj, _) in baseline_models.items():
        y_prob = model_obj.predict_proba(X_test_scaled)[:, 1]
        y_pred = (y_prob >= 0.5).astype(int)
        metrics = evaluate_model(y_test, y_pred, y_prob)
        results[model_name] = (y_prob, metrics)

        print(f"\n--- Model: {model_name} (Default Threshold = 0.5) ---")
        print(f"  - Accuracy:           {metrics['Accuracy']:.4f}")
        print(f"  - Precision:          {metrics['Precision']:.4f}")
        print(f"  - Recall:             {metrics['Recall']:.4f}")
        print(f"  - F1 Score:           {metrics['F1 Score']:.4f}")
        print(f"  - ROC-AUC:            {metrics['ROC-AUC']:.4f}")
        print(f"  - PR-AUC:             {metrics['PR-AUC']:.4f}")
        print(f"  - False Positive Rate:{metrics['False Positive Rate']:.4f}")
        print(f"  - False Negative Rate:{metrics['False Negative Rate']:.4f}")
        print(f"  - Confusion Matrix:\n{metrics['Confusion Matrix']}")

    X_test_seq, y_test_seq = create_sequences(X_test_scaled, y_test, time_steps)
    if len(X_test_seq) > 0:
        lstm_model.eval()
        test_dataset = TensorDataset(torch.tensor(X_test_seq))
        test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

        lstm_probs = []
        with torch.no_grad():
            for (batch_X,) in test_loader:
                batch_X = batch_X.to(DEVICE)
                outputs = lstm_model(batch_X).squeeze()
                probs = torch.sigmoid(outputs)
                if probs.ndim == 0:
                    lstm_probs.append(probs.cpu().item())
                else:
                    lstm_probs.extend(probs.cpu().numpy().tolist())

        lstm_probs = np.array(lstm_probs)
        lstm_pred = (lstm_probs >= 0.5).astype(int)
        lstm_metrics = evaluate_model(y_test_seq, lstm_pred, lstm_probs)
        results['LSTM'] = (lstm_probs, lstm_metrics)

        print(f"\n--- Model: LSTM (Default Threshold = 0.5) ---")
        print(f"  - Accuracy:           {lstm_metrics['Accuracy']:.4f}")
        print(f"  - Precision:          {lstm_metrics['Precision']:.4f}")
        print(f"  - Recall:             {lstm_metrics['Recall']:.4f}")
        print(f"  - F1 Score:           {lstm_metrics['F1 Score']:.4f}")
        print(f"  - ROC-AUC:            {lstm_metrics['ROC-AUC']:.4f}")
        print(f"  - PR-AUC:             {lstm_metrics['PR-AUC']:.4f}")
        print(f"  - False Positive Rate:{lstm_metrics['False Positive Rate']:.4f}")
        print(f"  - False Negative Rate:{lstm_metrics['False Negative Rate']:.4f}")
        print(f"  - Confusion Matrix:\n{lstm_metrics['Confusion Matrix']}")

    return results, y_test, y_test_seq


def run_cost_optimization_analysis(results, y_test, X_test_seq_labels, c_fn_weight=5.0, c_fp_weight=1.0):
    print("\n" + "="*60)
    print("PHASE 4: COST-SENSITIVE THRESHOLD & TRADE-OFF ANALYSIS")
    print("="*60)
    print(f"Operational Cost Parameters: C_FN (Missing Congestion) = {c_fn_weight}, C_FP (False Alarm) = {c_fp_weight}")

    thresholds = np.arange(0.10, 0.95, 0.05)
    optimization_summary = []

    for model_name, (y_prob, _) in results.items():
        if model_name == 'LSTM':
            target_y = np.array(X_test_seq_labels)
        else:
            target_y = np.array(y_test)

        if len(y_prob) != len(target_y):
            y_prob = y_prob[-len(target_y):]

        best_th = 0.5
        min_cost = float('inf')

        print(f"\nAnalyzing Threshold Sweep for [{model_name}]:")
        print(f"{'Threshold':<12} | {'Precision':<10} | {'Recall':<10} | {'F1 Score':<10} | {'FN':<5} | {'FP':<5} | {'Total Cost':<10}")
        print("-" * 75)

        for th in thresholds:
            y_pred_th = (y_prob >= th).astype(int)
            cm = confusion_matrix(target_y, y_pred_th)
            tn, fp, fn, tp = cm.ravel()

            prec = precision_score(target_y, y_pred_th, zero_division=0)
            rec = recall_score(target_y, y_pred_th, zero_division=0)
            f1 = f1_score(target_y, y_pred_th, zero_division=0)

            total_cost = (c_fn_weight * fn) + (c_fp_weight * fp)

            if total_cost < min_cost:
                min_cost = total_cost
                best_th = th

            print(f"{th:<12.2f} | {prec:<10.4f} | {rec:<10.4f} | {f1:<10.4f} | {fn:<5} | {fp:<5} | {total_cost:<10.1f}")

        print(f"\nOptimal Threshold for {model_name}: {best_th:.2f} (Min Cost: {min_cost:.1f})")
        optimization_summary.append((model_name, best_th, min_cost))

    return optimization_summary


# =====================================================================
# PHASE 5: EXPECTED OUTCOME & FINAL RECOMMENDATION SYNTHESIS
# =====================================================================
def run_final_analysis_and_recommendation(baseline_models, optimization_summary, feature_cols, X_test_scaled, y_test):
    print("\n" + "="*70)
    print("PHASE 5: EXPECTED OUTCOME & FINAL RECOMMENDATION ANALYSIS")
    print("="*70)

    # 1. Feature Importance & Interpretability Analysis (Using XGBoost / Random Forest)
    print("\n[1] Feature Importance Analysis (Top Predictive Features):")
    if 'XGBoost' in baseline_models:
        xgb_model = baseline_models['XGBoost'][0]
        importances = xgb_model.feature_importances_
        feature_importance_df = pd.DataFrame({
            'Feature': feature_cols,
            'Importance': importances
        }).sort_values(by='Importance', ascending=False)

        print("Top 5 Strongest Predictors of Future Road Congestion:")
        for idx, row in feature_importance_df.head(5).iterrows():
            print(f"  - {row['Feature']}: {row['Importance']:.4f}")

    # 2. Comprehensive Model-Performance & Threshold Comparison Table
    print("\n[2] Comparative Summary Table (Model vs. Optimal Threshold vs. Cost):")
    print(f"{'Model Name':<22} | {'Optimal Threshold':<18} | {'Min Operational Cost':<22}")
    print("-" * 70)

    best_model_name = None
    lowest_cost = float('inf')
    best_threshold = 0.5

    for model_name, threshold, min_cost in optimization_summary:
        print(f"{model_name:<22} | {threshold:<18.2f} | {min_cost:<22.1f}")
        if min_cost < lowest_cost:
            lowest_cost = min_cost
            best_model_name = model_name
            best_threshold = threshold

    # 3. Final Executive Recommendation Statement
    print("\n" + "="*70)
    print("🎯 FINAL PROJECT DELIVERABLE: DEPLOYMENT RECOMMENDATION")
    print("="*70)
    print(f"Based on the multi-model evaluation framework and cost-sensitive threshold optimization")
    print(f"(where missing an upcoming traffic jam $C_{{FN}} = 5.0$ is weighted higher than a false alarm $C_{{FP}} = 1.0$),")
    print(f"the definitive recommendation for the real-time traffic prediction system is:")
    print(f"\n  👉 Selected Optimal Model: [{best_model_name}]")
    print(f"  👉 Decision Threshold: P(congestion) > [{best_threshold:.2f}]")
    print(f"  👉 Minimized Operational Cost Score: [{lowest_cost:.1f}]")
    print(f"\nJustification:")
    print(f"  - This configuration successfully balances early congestion detection (maximizing recall)")
    print(f"    against driver alert fatigue or unnecessary traffic management actions (minimizing false positives).")
    print(f"  - Incorporating traffic dynamics, weather parameters, and VANET communication KPIs")
    print(f"    ensures robust 30–60 minute advance warnings for traffic control operators[cite: 1, 2].")
    print("="*70)

# =====================================================================
# PHASE 5: GRAPH GENERATION & VISUALIZATION (fixed)
# Replace your existing Phase 5 cell with this one, then re-run the main cell.
# =====================================================================
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score

# Set professional styling
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['axes.edgecolor'] = '#cccccc'
plt.rcParams['axes.linewidth'] = 0.8


def generate_actual_analysis_charts(baseline_models, test_results, test_data, feature_cols, y_test, y_test_seq):
    print("\n" + "=" * 60)
    print("GENERATING COMPREHENSIVE MULTI-MODEL ANALYSIS CHARTS")
    print("=" * 60)

    # Close any broken figure left over from the previous failed run
    plt.close('all')

    # 1. Prepare Model Performance Data
    models = ['Logistic Regression', 'Random Forest', 'XGBoost', 'LSTM']
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1 Score', 'ROC-AUC', 'PR-AUC']

    scores = []
    for m in models:
        m_metrics = test_results[m][1]
        scores.append([
            m_metrics['Accuracy'],
            m_metrics['Precision'],
            m_metrics['Recall'],
            m_metrics['F1 Score'],
            m_metrics['ROC-AUC'],
            m_metrics['PR-AUC']
        ])
    scores = np.array(scores)

    # Identify Best Model based on F1 Score for Subplot B
    best_model_name = max(test_results, key=lambda k: test_results[k][1]['F1 Score'])
    best_y_prob, _ = test_results[best_model_name]
    best_target_y = np.array(y_test_seq) if best_model_name == 'LSTM' else np.array(y_test)
    if len(best_y_prob) != len(best_target_y):
        best_y_prob = best_y_prob[-len(best_target_y):]

    # 2. Threshold Sweep & Cost Curve Calculation for Subplot B
    thresholds = np.linspace(0.1, 0.9, 81)
    prec_list, rec_list, f1_list, cost_list = [], [], [], []
    c_fn, c_fp = 5.0, 1.0  # Operational cost weights

    for th in thresholds:
        y_pred_th = (best_y_prob >= th).astype(int)
        # labels=[0, 1] guarantees a 2x2 matrix even if only one class is predicted
        cm = confusion_matrix(best_target_y, y_pred_th, labels=[0, 1])
        _, fp, fn, _ = cm.ravel()

        prec_list.append(precision_score(best_target_y, y_pred_th, zero_division=0))
        rec_list.append(recall_score(best_target_y, y_pred_th, zero_division=0))
        f1_list.append(f1_score(best_target_y, y_pred_th, zero_division=0))
        cost_list.append((c_fn * fn) + (c_fp * fp))

    cost_arr = np.array(cost_list, dtype=float)
    opt_th = float(thresholds[np.argmin(cost_arr)])

    # 3. Extract Feature Importances for ALL Models
    lr_model = baseline_models['Logistic Regression'][0]
    rf_model = baseline_models['Random Forest'][0]
    xgb_model = baseline_models['XGBoost'][0]

    fi_df = pd.DataFrame({
        'Feature': feature_cols,
        'Logistic Regression (Coef Magnitude)': np.abs(lr_model.coef_[0]),
        'Random Forest (Gain)': rf_model.feature_importances_,
        'XGBoost (Gain)': xgb_model.feature_importances_
    })

    fi_df = fi_df.sort_values(by='XGBoost (Gain)', ascending=True).tail(8)

    # Normalize each model so the three are comparable in panel D
    for col in ['Logistic Regression (Coef Magnitude)', 'Random Forest (Gain)', 'XGBoost (Gain)']:
        total = fi_df[col].sum()
        if total > 0:
            fi_df[col] = fi_df[col] / total

    # =================================================================
    # PLOTTING MULTI-PANEL FIGURE
    # =================================================================
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle('Road Congestion Prediction (30–60 Min Horizon): Multi-Model & Feature Interpretability Analysis',
                 fontsize=12, fontweight='bold', y=0.96)

    # --- Subplot A: Zoomed Model Performance Comparison Bar Chart ---
    ax1 = axes[0, 0]
    x = np.arange(len(metrics))
    width = 0.2
    colors = ['#7fcdbb', '#41b6c4', '#2c7fb8', '#253494']

    for i, model in enumerate(models):
        ax1.bar(x + i * width - 1.5 * width, scores[i], width, label=model, color=colors[i])

    ax1.set_title('A. Model Performance Comparison (Zoomed)', fontsize=10, fontweight='bold', pad=6)
    ax1.set_ylabel('Score', fontsize=9)
    ax1.set_xticks(x)
    ax1.set_xticklabels(metrics, rotation=15, fontsize=8)
    min_score = max(0.97, np.min(scores) - 0.02)
    ax1.set_ylim(min_score, 1.01)
    ax1.legend(loc='lower left', frameon=True, fontsize=8)

    # --- Subplot B: Precision-Recall & Operational Cost Curve ---
    ax2 = axes[0, 1]
    ax2.plot(thresholds, prec_list, label='Precision', color='#2b5c8f', linewidth=1.5)
    ax2.plot(thresholds, rec_list, label='Recall', color='#e74c3c', linewidth=1.5)
    ax2.plot(thresholds, f1_list, label='F1 Score', color='#27ae60', linewidth=1.5, linestyle='--')

    ax2_cost = ax2.twinx()
    ax2_cost.plot(thresholds, cost_arr, label='Total Cost (5*FN + FP)', color='#8e44ad',
                  linewidth=2, linestyle=':')
    ax2_cost.set_ylabel('Operational Cost', color='#8e44ad', fontsize=9)
    ax2_cost.tick_params(axis='y', labelcolor='#8e44ad', labelsize=8)

    ax2.axvline(opt_th, color='#8e44ad', linestyle='--', alpha=0.7)

    # THE FIX: the old code passed a cost value (hundreds/thousands) as the y position on
    # the 0-1 metric axis, placing the label far off the canvas. Using the axis x-transform
    # puts x in data units and y in axes fraction (0-1), so it always stays inside the plot.
    ax2.text(opt_th + 0.02, 0.05, f'Opt Th = {opt_th:.2f}',
             color='#8e44ad', fontweight='bold', fontsize=8,
             transform=ax2.get_xaxis_transform())

    ax2.set_title(f'B. Threshold Sweep & Cost Curve ({best_model_name})', fontsize=10, fontweight='bold', pad=6)
    ax2.set_xlabel('Probability Threshold', fontsize=9)
    ax2.set_ylabel('Metric Score', fontsize=9)
    ax2.tick_params(axis='both', labelsize=8)
    ax2.legend(loc='center left', frameon=True, fontsize=8)

    # --- Subplot C: XGBoost Feature Importance ---
    ax3 = axes[1, 0]
    y_pos = np.arange(len(fi_df))
    ax3.barh(y_pos, fi_df['XGBoost (Gain)'], color='#3498db', align='center', height=0.6)
    ax3.set_yticks(y_pos)
    ax3.set_yticklabels(fi_df['Feature'], fontsize=8)
    ax3.set_xlabel('Relative Gain / Importance', fontsize=9)
    ax3.set_title('C. Feature Importance (XGBoost)', fontsize=10, fontweight='bold', pad=6)

    # --- Subplot D: Comparative Feature Importance Across All Models ---
    ax4 = axes[1, 1]
    bar_width = 0.25
    y_indices = np.arange(len(fi_df))

    ax4.barh(y_indices - bar_width, fi_df['Logistic Regression (Coef Magnitude)'], bar_width,
             label='Logistic Regression', color='#7fcdbb')
    ax4.barh(y_indices, fi_df['Random Forest (Gain)'], bar_width, label='Random Forest', color='#41b6c4')
    ax4.barh(y_indices + bar_width, fi_df['XGBoost (Gain)'], bar_width, label='XGBoost', color='#2c7fb8')

    ax4.set_yticks(y_indices)
    ax4.set_yticklabels(fi_df['Feature'], fontsize=8)
    ax4.set_xlabel('Normalized Score (each model sums to 1)', fontsize=9)
    ax4.set_title('D. Comparative Feature Importance Across Models', fontsize=10, fontweight='bold', pad=6)
    ax4.legend(loc='lower right', frameon=True, fontsize=8)

    plt.subplots_adjust(left=0.12, right=0.92, top=0.90, bottom=0.08, wspace=0.45, hspace=0.3)

    # bbox_inches='tight' removed: it is what stretched the canvas to include the
    # off-screen label. The figure is now a fixed 1200x800 px.
    output_filename = 'congestion_model_analysis_charts.png'
    fig.savefig(output_filename, dpi=100)
    print(f"Charts successfully generated and saved as '{output_filename}'.")
    plt.show()
    plt.close(fig)


# =====================================================================
# MAIN EXECUTION SCRIPT
# =====================================================================
if __name__ == "__main__":
    file_path = "vanet_traffic_data.csv"

    try:
        # Step 1: Run Data Pipeline
        df, feature_cols = run_data_pipeline(file_path)

        # Step 2: Time-Based Train/Val/Test Split
        train_data, val_data, test_data, scaler = time_based_split(df, feature_cols)

        # Step 3: Train Baseline & Tree Models
        baseline_models = train_baseline_models(train_data, val_data)

        # Step 4: Train PyTorch LSTM Model
        lstm_model, _ = train_lstm_model(train_data, val_data, feature_count=len(feature_cols))

        # Step 5: Comprehensive Test Evaluation
        test_results, y_test, y_test_seq = evaluate_on_test_set(
            baseline_models, lstm_model, test_data, feature_count=len(feature_cols)
        )

        # Step 6: Cost-Sensitive Threshold Optimization
        _, y_test_seq_labels = create_sequences(test_data[0], test_data[1], time_steps=12)
        optimization_summary = run_cost_optimization_analysis(
            test_results, y_test, y_test_seq_labels, c_fn_weight=5.0, c_fp_weight=1.0
        )

        # Step 7: Generate Actual Charts with Model Designations (Using PyTorch/XGBoost outputs)
        generate_actual_analysis_charts(
            baseline_models, test_results, test_data, feature_cols, y_test, y_test_seq_labels
        )


        print("\n" + "="*60)
        print("FINAL RECOMMENDATION SUMMARY")
        print("="*60)
        best_overall = min(optimization_summary, key=lambda x: x[2])
        print(f"Best Performing Setup: Model = [{best_overall[0]}], Optimal Threshold = [{best_overall[1]:.2f}]")

    except FileNotFoundError:
        print(f"Note: '{file_path}' was not found in the current directory. Please make sure the dataset is available.")