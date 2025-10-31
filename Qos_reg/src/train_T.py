import os
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import numpy as np

from model import TeacherNet
from dataset import get_dataloaders
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Configuration
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EPOCHS = 100
BATCH_SIZE = 128
LR = 1e-3
EARLY_STOPPING_PATIENCE = 10
SAVE_DIR = "../saved_models"
os.makedirs(SAVE_DIR, exist_ok=True)

print(f" Training on: {DEVICE}")


train_loader, val_loader, test_loader, input_dim, scaler_X, scaler_y = get_dataloaders(batch_size=BATCH_SIZE)


model = TeacherNet(input_dim=input_dim).to(DEVICE)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=1e-5)


scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', factor=0.5, patience=5, verbose=True
)

# Count parameters
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"\n TeacherNet Architecture:")
print(f"   Total parameters: {total_params:,}")
print(f"   Trainable parameters: {trainable_params:,}")

# Training loop with early stopping
best_val_loss = float('inf')
patience_counter = 0
train_losses = []
val_losses = []

print(f"\n Starting training for {EPOCHS} epochs...")
print(f"   Early stopping patience: {EARLY_STOPPING_PATIENCE}")
print(f"   Initial LR: {LR}")

for epoch in range(1, EPOCHS + 1):
    # ========== Training ==========
    model.train()
    train_loss = 0.0
    
    for Xb, yb in tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}", leave=False):
        Xb, yb = Xb.to(DEVICE), yb.to(DEVICE).view(-1, 1)
        
        optimizer.zero_grad()
        preds = model(Xb)
        loss = criterion(preds, yb)
        loss.backward()
        optimizer.step()
        
        train_loss += loss.item()
    
    avg_train_loss = train_loss / len(train_loader)
    train_losses.append(avg_train_loss)
    
    # ========== Validation ==========
    model.eval()
    val_loss = 0.0
    
    with torch.no_grad():
        for Xb, yb in val_loader:
            Xb, yb = Xb.to(DEVICE), yb.to(DEVICE).view(-1, 1)
            preds = model(Xb)
            loss = criterion(preds, yb)
            val_loss += loss.item()
    
    avg_val_loss = val_loss / len(val_loader)
    val_losses.append(avg_val_loss)
    
    # Update learning rate scheduler
    scheduler.step(avg_val_loss)
    
    # Print progress
    if epoch % 5 == 0 or epoch == 1:
        current_lr = optimizer.param_groups[0]['lr']
        print(f"\n Epoch {epoch}/{EPOCHS}")
        print(f"   Train Loss: {avg_train_loss:.5f}")
        print(f"   Val Loss:   {avg_val_loss:.5f}")
        print(f"   LR:         {current_lr:.6f}")
    
    # Save best model
    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        patience_counter = 0
        best_model_path = os.path.join(SAVE_DIR, "teacher_best.pth")
        torch.save(model.state_dict(), best_model_path)
        if epoch % 5 == 0 or epoch == 1:
            print(f"    New best model saved! (val_loss: {best_val_loss:.5f})")
    else:
        patience_counter += 1
    
    # Early stopping
    if patience_counter >= EARLY_STOPPING_PATIENCE:
        print(f"\n Early stopping triggered at epoch {epoch}")
        print(f"   Best validation loss: {best_val_loss:.5f}")
        break

# Save final model
final_model_path = os.path.join(SAVE_DIR, "teacher_final.pth")
torch.save(model.state_dict(), final_model_path)
print(f"\n Final model saved: {final_model_path}")

# Load best model for evaluation
model.load_state_dict(torch.load(best_model_path))
print(f" Loaded best model for evaluation")

# ========== Test Evaluation ==========
print(f"\n Evaluating on test set...")
model.eval()
y_true, y_pred = [], []

with torch.no_grad():
    for Xb, yb in test_loader:
        Xb = Xb.to(DEVICE)
        preds = model(Xb).cpu().numpy()
        y_pred.extend(preds)
        y_true.extend(yb.numpy())

y_true = np.array(y_true).reshape(-1, 1)
y_pred = np.array(y_pred).reshape(-1, 1)

# Metrics on normalized data
rmse_norm = np.sqrt(mean_squared_error(y_true, y_pred))
mae_norm = mean_absolute_error(y_true, y_pred)
r2_norm = r2_score(y_true, y_pred)

# Inverse transform for real-world metrics
y_true_real = scaler_y.inverse_transform(y_true)
y_pred_real = scaler_y.inverse_transform(y_pred)

rmse = np.sqrt(mean_squared_error(y_true_real, y_pred_real))
mae = mean_absolute_error(y_true_real, y_pred_real)
r2 = r2_score(y_true_real, y_pred_real)

print(f"\n Test Results (Normalized):")
print(f"   RMSE: {rmse_norm:.5f}")
print(f"   MAE:  {mae_norm:.5f}")
print(f"   R²:   {r2_norm:.5f}")

print(f"\n Test Results (Real Scale):")
print(f"   RMSE: {rmse:.4f}")
print(f"   MAE:  {mae:.4f}")
print(f"   R²:   {r2:.5f}")

if r2 > 0.7:
    print(f"\n  R² = {r2:.3f} > 0.7")
else:
    print(f"\n R² = {r2:.3f} < 0.7 - Further improvements needed")

# Save predictions and training history
np.savez(
    os.path.join(SAVE_DIR, "teacher_results.npz"),
    y_true=y_true_real,
    y_pred=y_pred_real,
    train_losses=train_losses,
    val_losses=val_losses,
    metrics={'rmse': rmse, 'mae': mae, 'r2': r2}
)
print(f"\n Results saved to: {SAVE_DIR}/teacher_results.npz")
