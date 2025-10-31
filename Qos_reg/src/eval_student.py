import torch
import torch.nn as nn
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from model import StudentNet
from dataset import get_dataloaders
import os

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 128
SAVE_DIR = "../saved_models"
MODEL_PATH = os.path.join(SAVE_DIR, "student_best.pth")

print(f" Evaluating Student model on: {DEVICE}")

# Load data
_, _, test_loader, input_dim, scaler_X, scaler_y = get_dataloaders(batch_size=BATCH_SIZE)

# Load model
model = StudentNet(input_dim=input_dim).to(DEVICE)
if os.path.exists(MODEL_PATH):
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    print(f" Loaded model from {MODEL_PATH}")
    
    # Count params
    params = sum(p.numel() for p in model.parameters())
    print(f"   Parameters: {params:,}")
else:
    print(f" Model not found at {MODEL_PATH}")
    exit(1)

model.eval()
y_true, y_pred = [], []

print(" Running inference on test set...")
with torch.no_grad():
    for Xb, yb in test_loader:
        Xb = Xb.to(DEVICE)
        preds = model(Xb).cpu().numpy()
        y_pred.extend(preds)
        y_true.extend(yb.numpy())

y_true = np.array(y_true).reshape(-1, 1)
y_pred = np.array(y_pred).reshape(-1, 1)

# Inverse transform for real-world metrics
y_true_real = scaler_y.inverse_transform(y_true)
y_pred_real = scaler_y.inverse_transform(y_pred)

# Calculate metrics
rmse = np.sqrt(mean_squared_error(y_true_real, y_pred_real))
mae = mean_absolute_error(y_true_real, y_pred_real)
r2 = r2_score(y_true_real, y_pred_real)

print(f"\n Final Student Test Results:")
print(f"   RMSE: {rmse:.4f}")
print(f"   MAE:  {mae:.4f}")
print(f"   R²:   {r2:.5f}")

if r2 > 0.9:
    print(f"\n EXCELLENT! Student R² = {r2:.3f} (Teacher was 0.958)")
elif r2 > 0.7:
    print(f"\n GOOD! Student R² = {r2:.3f} > 0.7")
else:
    print(f"\n R² = {r2:.3f} < 0.7 - Distillation needs improvement")
