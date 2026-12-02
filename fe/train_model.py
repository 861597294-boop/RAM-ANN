#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ML Neural Network - Extraction Rate Prediction & Optimization
Input:  Mass of DES (B), Extraction Temperature (C), Extraction Time (D)
Output: Extraction Rate % (E)
Target: Find BCD combination with highest recovery rate
"""

import numpy as np
import pandas as pd
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent

# ==================== 1. Load Data ====================
print("=" * 70)
print("Step 1: Data Loading & Preprocessing")
print("=" * 70)

df = pd.read_excel(SCRIPT_DIR / '机器学习数据.xlsx')
cols = df.columns.tolist()
print(f"Original columns: {cols}")

# Rename columns
df.columns = ['ID', 'Mass_DES_g', 'Temp_C', 'Time_min', 'Extraction_Rate_pct']
print(f"\nFirst 5 rows:\n{df.head()}")
print(f"\nDescribe:\n{df.describe()}")

# Extract X (input) and y (output)
X = df[['Mass_DES_g', 'Temp_C', 'Time_min']].values.astype(np.float32)
y = df['Extraction_Rate_pct'].values.astype(np.float32).reshape(-1, 1)

print(f"\nX shape: {X.shape}, y shape: {y.shape}")
print(f"X range: Mass=[{X[:,0].min():.1f}, {X[:,0].max():.1f}], "
      f"Temp=[{X[:,1].min():.0f}, {X[:,1].max():.0f}], "
      f"Time=[{X[:,2].min():.0f}, {X[:,2].max():.0f}]")
print(f"y range: [{y.min():.1f}, {y.max():.1f}] %")

# ==================== 2. Normalization ====================
print("\n" + "=" * 70)
print("Step 2: Data Normalization")
print("=" * 70)

from sklearn.preprocessing import StandardScaler

scaler_X = StandardScaler()
scaler_y = StandardScaler()

X_scaled = scaler_X.fit_transform(X)
y_scaled = scaler_y.fit_transform(y)

print(f"X_scaled mean: {X_scaled.mean(axis=0)}")
print(f"X_scaled std:  {X_scaled.std(axis=0)}")

# ==================== 3. Neural Network Model ====================
print("\n" + "=" * 70)
print("Step 3: PyTorch Neural Network Model")
print("=" * 70)

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

# Set random seeds
torch.manual_seed(42)
np.random.seed(42)

class ExtractionNet(nn.Module):
    """Small neural network for extraction rate prediction"""
    def __init__(self, input_dim=3, hidden_dim=8):
        super(ExtractionNet, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x):
        return self.net(x)

model = ExtractionNet()
print(model)
total_params = sum(p.numel() for p in model.parameters())
print(f"Total params: {total_params}")

# ==================== 4. Leave-One-Out Cross Validation ====================
print("\n" + "=" * 70)
print("Step 4: Leave-One-Out Cross Validation")
print("=" * 70)

from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

loo = LeaveOneOut()
n_splits = loo.get_n_splits(X_scaled)
cv_name = "Leave-One-Out CV"

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")
print(f"CV strategy: {cv_name} ({n_splits} splits)")

def train_one_fold(X_train, y_train, X_val, y_val, epochs=2000):
    """Train a single fold"""
    X_train_t = torch.FloatTensor(X_train)
    y_train_t = torch.FloatTensor(y_train)
    X_val_t = torch.FloatTensor(X_val)
    y_val_t = torch.FloatTensor(y_val)

    dataset = TensorDataset(X_train_t, y_train_t)
    loader = DataLoader(dataset, batch_size=8, shuffle=True)

    model_fold = ExtractionNet()
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model_fold.parameters(), lr=0.001, weight_decay=0.01)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min',
                                                      factor=0.5, patience=200,
                                                      min_lr=1e-6)

    best_val_loss = float('inf')
    best_state = None
    patience_counter = 0

    for epoch in range(epochs):
        model_fold.train()
        for batch_X, batch_y in loader:
            optimizer.zero_grad()
            pred = model_fold(batch_X)
            loss = criterion(pred, batch_y)
            loss.backward()
            optimizer.step()

        # Validation
        model_fold.eval()
        with torch.no_grad():
            val_pred = model_fold(X_val_t)
            val_loss = criterion(val_pred, y_val_t).item()

        scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.clone() for k, v in model_fold.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter > 500:
            break

    model_fold.load_state_dict(best_state)
    model_fold.eval()
    with torch.no_grad():
        val_pred = model_fold(X_val_t).numpy()

    return model_fold, val_pred, best_val_loss

# Run Leave-One-Out CV
all_val_preds = []
all_val_trues = []
fold_results = []

for fold, (train_idx, val_idx) in enumerate(loo.split(X_scaled)):
    X_train, X_val = X_scaled[train_idx], X_scaled[val_idx]
    y_train, y_val = y_scaled[train_idx], y_scaled[val_idx]

    _, val_pred_scaled, val_loss = train_one_fold(X_train, y_train, X_val, y_val)

    # Inverse normalization
    val_pred = scaler_y.inverse_transform(val_pred_scaled)
    val_true = scaler_y.inverse_transform(y_val)

    fold_rmse = np.sqrt(mean_squared_error(val_true, val_pred))
    fold_mae = mean_absolute_error(val_true, val_pred)
    fold_abs_error = float(np.abs(val_true.flatten()[0] - val_pred.flatten()[0]))

    fold_results.append({
        'fold': fold + 1,
        'rmse': fold_rmse,
        'mae': fold_mae,
        'abs_error': fold_abs_error,
        'val_loss': val_loss
    })

    all_val_preds.append(val_pred)
    all_val_trues.append(val_true)

    print(
        f"LOO {fold+1:02d}/{n_splits}: "
        f"True={val_true.flatten()[0]:.3f}, Pred={val_pred.flatten()[0]:.3f}, "
        f"AbsErr={fold_abs_error:.3f}"
    )

# Aggregate all folds
all_preds = np.vstack(all_val_preds).flatten()
all_trues = np.vstack(all_val_trues).flatten()

overall_r2 = r2_score(all_trues, all_preds)
overall_rmse = np.sqrt(mean_squared_error(all_trues, all_preds))
overall_mae = mean_absolute_error(all_trues, all_preds)

print(f"\n{'-' * 50}")
print(f"Overall CV Results:")
print(f"  R2   = {overall_r2:.4f}")
print(f"  RMSE = {overall_rmse:.4f} %")
print(f"  MAE  = {overall_mae:.4f} %")
print("  Note: R2 is calculated from all pooled leave-one-out predictions.")

# ==================== 5. Train Final Model ====================
print("\n" + "=" * 70)
print("Step 5: Training Final Model on Full Dataset")
print("=" * 70)

X_tensor = torch.FloatTensor(X_scaled)
y_tensor = torch.FloatTensor(y_scaled)
dataset_full = TensorDataset(X_tensor, y_tensor)
loader_full = DataLoader(dataset_full, batch_size=8, shuffle=True)

final_model = ExtractionNet()
criterion = nn.MSELoss()
optimizer = optim.Adam(final_model.parameters(), lr=0.001, weight_decay=0.01)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min',
                                                  factor=0.5, patience=300,
                                                  min_lr=1e-6)

best_loss = float('inf')
best_final_state = None
final_epochs = 3000
final_losses = []

for epoch in range(final_epochs):
    final_model.train()
    for batch_X, batch_y in loader_full:
        optimizer.zero_grad()
        pred = final_model(batch_X)
        loss = criterion(pred, batch_y)
        loss.backward()
        optimizer.step()

    final_model.eval()
    with torch.no_grad():
        full_pred = final_model(X_tensor)
        full_loss = criterion(full_pred, y_tensor).item()
    final_losses.append(full_loss)

    scheduler.step(full_loss)

    if full_loss < best_loss:
        best_loss = full_loss
        best_final_state = {k: v.clone() for k, v in final_model.state_dict().items()}

    if (epoch + 1) % 500 == 0:
        print(f"  Epoch {epoch+1}/{final_epochs}, Loss: {full_loss:.6f}")

final_model.load_state_dict(best_final_state)
print(f"Final model trained. Best Loss: {best_loss:.6f}")

# Full dataset prediction
final_model.eval()
with torch.no_grad():
    y_pred_scaled = final_model(X_tensor).numpy()
y_pred_all = scaler_y.inverse_transform(y_pred_scaled).flatten()
y_true_all = y.flatten()

final_r2 = r2_score(y_true_all, y_pred_all)
final_rmse = np.sqrt(mean_squared_error(y_true_all, y_pred_all))
final_mae = mean_absolute_error(y_true_all, y_pred_all)

print(f"\nFull Dataset Fit:")
print(f"  R2   = {final_r2:.4f}")
print(f"  RMSE = {final_rmse:.4f} %")
print(f"  MAE  = {final_mae:.4f} %")

# ==================== 6. Fine Grid Search ====================
print("\n" + "=" * 70)
print("Step 6: Fine Grid Search - Finding Optimal BCD")
print("=" * 70)

# Generate fine grid in parameter space
mass_range = np.linspace(0.8, 2.2, 50)     # Mass of DES: 0.8 ~ 2.2 g
temp_range = np.linspace(55, 85, 50)        # Temperature: 55 ~ 85 degC
time_range = np.linspace(25, 65, 50)        # Time: 25 ~ 65 min

Mass_grid, Temp_grid, Time_grid = np.meshgrid(mass_range, temp_range, time_range, indexing='ij')
grid_points = np.column_stack([
    Mass_grid.ravel(),
    Temp_grid.ravel(),
    Time_grid.ravel()
]).astype(np.float32)

print(f"Grid search points: {len(grid_points)}")

# Predict with final model
grid_scaled = scaler_X.transform(grid_points)
grid_tensor = torch.FloatTensor(grid_scaled)

final_model.eval()
with torch.no_grad():
    grid_preds_scaled = final_model(grid_tensor).numpy()
grid_preds = scaler_y.inverse_transform(grid_preds_scaled).flatten()

# Find maximum
best_idx = np.argmax(grid_preds)
best_mass = grid_points[best_idx, 0]
best_temp = grid_points[best_idx, 1]
best_time = grid_points[best_idx, 2]
best_rate = grid_preds[best_idx]

print(f"\n{'*' * 35}")
print(f"Grid Search Global Optimal:")
print(f"  Mass of DES (B)        = {best_mass:.2f} g")
print(f"  Extraction Temp (C)    = {best_temp:.1f} degC")
print(f"  Extraction Time (D)    = {best_time:.1f} min")
print(f"  Predicted Max Rate (E) = {best_rate:.2f} %")
print(f"{'*' * 35}")

# Top 10 optimal conditions
top_indices = np.argsort(grid_preds)[-10:][::-1]
print(f"\nTop 10 Optimal Conditions:")
print(f"{'Rank':<6}{'Mass(g)':<12}{'Temp(degC)':<14}{'Time(min)':<14}{'Predicted Rate(%)':<18}")
print("-" * 64)
for rank, idx in enumerate(top_indices):
    print(f"{rank+1:<6}{grid_points[idx,0]:<12.2f}{grid_points[idx,1]:<14.1f}"
          f"{grid_points[idx,2]:<14.1f}{grid_preds[idx]:<18.2f}")

# ==================== 7. Random Search + Hill Climbing ====================
print("\n" + "=" * 70)
print("Step 7: Random Search + Hill Climbing Optimization")
print("=" * 70)

def predict_rate(mass, temp, time):
    """Predict extraction rate"""
    point = np.array([[mass, temp, time]], dtype=np.float32)
    point_scaled = scaler_X.transform(point)
    point_tensor = torch.FloatTensor(point_scaled)
    final_model.eval()
    with torch.no_grad():
        pred_scaled = final_model(point_tensor).numpy()
    return scaler_y.inverse_transform(pred_scaled).flatten()[0]

# Random search
np.random.seed(42)
n_random = 100000
random_mass = np.random.uniform(0.8, 2.2, n_random)
random_temp = np.random.uniform(55, 85, n_random)
random_time = np.random.uniform(25, 65, n_random)
random_points = np.column_stack([random_mass, random_temp, random_time]).astype(np.float32)

random_scaled = scaler_X.transform(random_points)
random_tensor = torch.FloatTensor(random_scaled)
final_model.eval()
with torch.no_grad():
    random_preds_scaled = final_model(random_tensor).numpy()
random_preds = scaler_y.inverse_transform(random_preds_scaled).flatten()

best_random_idx = np.argmax(random_preds)
best_random_mass = random_points[best_random_idx, 0]
best_random_temp = random_points[best_random_idx, 1]
best_random_time = random_points[best_random_idx, 2]
best_random_rate = random_preds[best_random_idx]

print(f"\nRandom Search Best:")
print(f"  Mass={best_random_mass:.3f} g, Temp={best_random_temp:.2f} degC, "
      f"Time={best_random_time:.2f} min -> Rate={best_random_rate:.3f} %")

# Hill climbing from random best
print(f"\nHill climbing from random optimum...")
current = np.array([best_random_mass, best_random_temp, best_random_time])
current_rate = best_random_rate
step_sizes = np.array([0.01, 0.5, 0.5])  # mass step, temp step, time step
bounds = np.array([[0.8, 2.2], [55, 85], [25, 65]])

for iteration in range(200):
    improved = False
    for dim in range(3):
        for direction in [-1, 1]:
            candidate = current.copy()
            candidate[dim] += direction * step_sizes[dim]
            if candidate[dim] < bounds[dim][0] or candidate[dim] > bounds[dim][1]:
                continue
            cand_rate = predict_rate(candidate[0], candidate[1], candidate[2])
            if cand_rate > current_rate:
                current = candidate
                current_rate = cand_rate
                improved = True
                break
        if improved:
            break
    if not improved:
        step_sizes *= 0.5
        if np.all(step_sizes < 1e-6):
            break

print(f"\n{'*' * 35}")
print(f"Hill-Climbed Optimal Conditions:")
print(f"  Mass of DES (B)        = {current[0]:.3f} g")
print(f"  Extraction Temp (C)    = {current[1]:.2f} degC")
print(f"  Extraction Time (D)    = {current[2]:.2f} min")
print(f"  Predicted Max Rate (E) = {current_rate:.3f} %")
print(f"{'*' * 35}")

# ==================== 8. Compare with Original Data ====================
print("\n" + "=" * 70)
print("Step 8: Comparison with Original Data")
print("=" * 70)

print(f"\nOriginal data max rate: {y.max():.1f}%")
print(f"Model predicted max:    {current_rate:.2f}%")
print(f"Improvement:            {current_rate - y.max():.2f} percentage points")

print(f"\nOriginal Data (sorted by rate):")
df_sorted = df.copy()
df_sorted['Predicted'] = y_pred_all
df_sorted['Residual'] = df_sorted['Extraction_Rate_pct'] - df_sorted['Predicted']
print(df_sorted.sort_values('Extraction_Rate_pct', ascending=False)
      [['Mass_DES_g', 'Temp_C', 'Time_min', 'Extraction_Rate_pct', 'Predicted', 'Residual']]
      .to_string())

# ==================== 9. Save Prediction Data ====================
print("\n" + "=" * 70)
print("Step 9: Save Prediction Data")
print("=" * 70)

best_time_rounded = round(current[2])
surface_mass = np.linspace(0.8, 2.2, 100)
surface_temp = np.linspace(55, 85, 100)
M_surface, T_surface = np.meshgrid(surface_mass, surface_temp)
surface_points_mt = np.column_stack([
    M_surface.ravel(),
    T_surface.ravel(),
    np.full(M_surface.size, best_time_rounded, dtype=np.float32),
]).astype(np.float32)
surface_points_mt_scaled = scaler_X.transform(surface_points_mt)
with torch.no_grad():
    surface_rates_mt = scaler_y.inverse_transform(
        final_model(torch.FloatTensor(surface_points_mt_scaled)).numpy()
    ).reshape(M_surface.shape)

surface_time = np.linspace(25, 65, 100)
T2_surface, Ti_surface = np.meshgrid(surface_temp, surface_time)
surface_points_tt = np.column_stack([
    np.full(T2_surface.size, current[0], dtype=np.float32),
    T2_surface.ravel(),
    Ti_surface.ravel(),
]).astype(np.float32)
surface_points_tt_scaled = scaler_X.transform(surface_points_tt)
with torch.no_grad():
    surface_rates_tt = scaler_y.inverse_transform(
        final_model(torch.FloatTensor(surface_points_tt_scaled)).numpy()
    ).reshape(T2_surface.shape)

results_path = SCRIPT_DIR / 'training_results.npz'
np.savez(
    results_path,
    X=X,
    y_true_all=y_true_all,
    y_pred_all=y_pred_all,
    cv_trues=all_trues,
    cv_preds=all_preds,
    fold_nums=np.array([r['fold'] for r in fold_results], dtype=np.int32),
    fold_rmses=np.array([r['rmse'] for r in fold_results], dtype=np.float32),
    fold_maes=np.array([r['mae'] for r in fold_results], dtype=np.float32),
    fold_abs_errors=np.array([r['abs_error'] for r in fold_results], dtype=np.float32),
    fold_val_losses=np.array([r['val_loss'] for r in fold_results], dtype=np.float32),
    cv_strategy=np.array([cv_name]),
    final_losses=np.array(final_losses, dtype=np.float32),
    current=current.astype(np.float32),
    current_rate=np.array([current_rate], dtype=np.float32),
    overall_r2=np.array([overall_r2], dtype=np.float32),
    overall_rmse=np.array([overall_rmse], dtype=np.float32),
    overall_mae=np.array([overall_mae], dtype=np.float32),
    final_r2=np.array([final_r2], dtype=np.float32),
    final_rmse=np.array([final_rmse], dtype=np.float32),
    final_mae=np.array([final_mae], dtype=np.float32),
    surface_mass=surface_mass.astype(np.float32),
    surface_temp=surface_temp.astype(np.float32),
    surface_time=surface_time.astype(np.float32),
    surface_rates_mt=surface_rates_mt.astype(np.float32),
    surface_rates_tt=surface_rates_tt.astype(np.float32),
    best_time_rounded=np.array([best_time_rounded], dtype=np.float32),
)
print(f"Prediction data saved to: {results_path}")

# ==================== 10. Final Summary ====================
print("\n" + "=" * 70)
print("Final Summary")
print("=" * 70)

print(f"""
+======================================================================+
|                    ML Optimization Results Report                    |
+======================================================================+
|                                                                      |
|  [Model]    Single Hidden Layer (3->8->1) + L2 Weight Decay 0.01   |
|  [CV]       Leave-One-Out CV ({n_splits} splits)                         |
|                                                                      |
|  [Performance]                                                       |
|    R2 Score  (CV)      = {overall_r2:.4f}                                     |
|    R2 Score  (Full)    = {final_r2:.4f}                                     |
|    RMSE      (CV)      = {overall_rmse:.4f} %                                   |
|    RMSE      (Full)    = {final_rmse:.4f} %                                   |
|    MAE       (CV)      = {overall_mae:.4f} %                                   |
|    MAE       (Full)    = {final_mae:.4f} %                                   |
|                                                                      |
|  [Original Max Rate in Data]   {y.max():.1f}%                                   |
|  [Predicted Max Rate]          {current_rate:.3f}%                                   |
|  [Improvement]                 {current_rate - y.max():.3f} pp                                 |
|                                                                      |
|  [Optimal Conditions]                                                |
|    Mass of DES (B)        = {current[0]:.3f} g                              |
|    Extraction Temp (C)    = {current[1]:.2f} degC                            |
|    Extraction Time (D)    = {current[2]:.2f} min                              |
|                                                                      |
+======================================================================+
""")

print("All done!")
print("Prediction data: training_results.npz")
print("Model: trained in memory")

# Save model for later use
torch.save({
    'model_state_dict': final_model.state_dict(),
    'scaler_X': scaler_X,
    'scaler_y': scaler_y,
    'X_mean': scaler_X.mean_,
    'X_std': scaler_X.scale_,
    'y_mean': scaler_y.mean_,
    'y_std': scaler_y.scale_,
}, SCRIPT_DIR / 'extraction_model.pt')
print(f"Model saved to: extraction_model.pt")
