import os
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

from dataset import get_dataloaders
from model import TeacherNet, StudentNet

# Configuration
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EPOCHS = 100
BATCH_SIZE = 128
LR = 1e-3
TEMPERATURE = 4.0      # Soften regression predictions (higher T = softer)
ALPHA = 0.7            # Weight for soft loss (distillation) vs hard loss
EARLY_STOPPING_PATIENCE = 15
TEACHER_PATH = "../saved_models/teacher_best.pth"
SAVE_DIR = "../saved_models"
os.makedirs(SAVE_DIR, exist_ok=True)


class KDLossRegression(nn.Module):
    """
    Knowledge Distillation loss for regression tasks.
    Combines:
      - soft loss: MSE between teacher & student outputs (distillation)
      - hard loss: MSE between student and ground truth
    """
    def __init__(self, alpha=0.7, temperature=4.0):
        super(KDLossRegression, self).__init__()
        self.alpha = alpha
        self.temperature = temperature
        self.mse = nn.MSELoss()
        # self.l1 = nn.L1Loss()

    def forward(self, student_out, teacher_out, y_true):
    
        
        # Student loss (hard targets)
        hard_loss = self.mse(student_out, y_true)

        # Weighted sum
        total_loss = self.alpha * soft_loss + (1 - self.alpha) * hard_loss
        return total_loss


def train_student_kd_regression():
    print(f" Training Student with Distillation on: {DEVICE}")
    
    # Load data
    train_loader, val_loader, test_loader, input_dim, scaler_X, scaler_y = get_dataloaders(batch_size=BATCH_SIZE)
    
    # Load Teacher
    print(f" Loading Teacher from {TEACHER_PATH}...")
    teacher = TeacherNet(input_dim=input_dim).to(DEVICE)
    if os.path.exists(TEACHER_PATH):
        teacher.load_state_dict(torch.load(TEACHER_PATH, map_location=DEVICE))
        print("    Teacher loaded successfully")
    else:
        print("    Teacher model not found! Please train teacher first.")
        return

    teacher.eval()  
    
    # Initialize Student
    print(f" Initializing Student...")
    student = StudentNet(input_dim=input_dim).to(DEVICE)
    
    # Count parameters
    teacher_params = sum(p.numel() for p in teacher.parameters())
    student_params = sum(p.numel() for p in student.parameters())
    print(f"   Teacher params: {teacher_params:,}")
    print(f"   Student params: {student_params:,}")
    print(f"   Compression ratio: {student_params/teacher_params:.2%}")

    # Optimizer & Loss
    criterion = KDLossRegression(alpha=ALPHA, temperature=TEMPERATURE)
    optimizer = optim.Adam(student.parameters(), lr=LR)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5, verbose=True)

    # Training loop
    best_val_loss = float('inf')
    patience_counter = 0
    train_losses = []
    val_losses = []

    print(f"\n Starting Distillation for {EPOCHS} epochs...")

    for epoch in range(1, EPOCHS + 1):
        # ========== Training ==========
        student.train()
        train_loss = 0.0
        
        for Xb, yb in tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}", leave=False):
            Xb, yb = Xb.to(DEVICE), yb.to(DEVICE).view(-1, 1)

            # Get Teacher predictions (no grad)
            with torch.no_grad():
                teacher_pred = teacher(Xb)

            # Student predictions
            optimizer.zero_grad()
            student_pred = student(Xb)
            
            # Calculate KD loss
            loss = criterion(student_pred, teacher_pred, yb)
            
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        avg_train_loss = train_loss / len(train_loader)
        train_losses.append(avg_train_loss)



        # ========== Validation ==========
        student.eval()
        val_loss = 0.0
        
        with torch.no_grad():
            for Xb, yb in val_loader:
                Xb, yb = Xb.to(DEVICE), yb.to(DEVICE).view(-1, 1)
                teacher_pred = teacher(Xb)
                student_pred = student(Xb)
                loss = criterion(student_pred, teacher_pred, yb)
                val_loss += loss.item()
        
        avg_val_loss = val_loss / len(val_loader)
        val_losses.append(avg_val_loss)
        
        # Scheduler step
        scheduler.step(avg_val_loss)

        # Print progress
        if epoch % 5 == 0 or epoch == 1:
            print(f"\n Epoch {epoch}/{EPOCHS}")
            print(f"   Train Loss (KD): {avg_train_loss:.5f}")
            print(f"   Val Loss (KD):   {avg_val_loss:.5f}")

        # Save best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0
            torch.save(student.state_dict(), os.path.join(SAVE_DIR, "student_best.pth"))
            if epoch % 5 == 0 or epoch == 1:
                print(f"    New best student saved!")
        else:
            patience_counter += 1
            
        # Early stopping
        if patience_counter >= EARLY_STOPPING_PATIENCE:
            print(f"\n Early stopping triggered at epoch {epoch}")
            break

    # Evaluate best student
    evaluate_student(os.path.join(SAVE_DIR, "student_best.pth"), test_loader, scaler_y)


def evaluate_student(model_path, test_loader, scaler_y):
    print(f"\n Evaluating Best Student Model...")
    
    # Load student
    input_dim = test_loader.dataset.tensors[0].shape[1]
    student = StudentNet(input_dim=input_dim).to(DEVICE)
    student.load_state_dict(torch.load(model_path, map_location=DEVICE))
    student.eval()

    y_true, y_pred = [], []

    with torch.no_grad():
        for Xb, yb in test_loader:
            Xb = Xb.to(DEVICE)
            preds = student(Xb).cpu().numpy()
            y_pred.extend(preds)
            y_true.extend(yb.numpy())

    y_true = np.array(y_true).reshape(-1, 1)
    y_pred = np.array(y_pred).reshape(-1, 1)

    # Inverse transform
    y_true_real = scaler_y.inverse_transform(y_true)
    y_pred_real = scaler_y.inverse_transform(y_pred)

    # Compute metrics
    rmse = np.sqrt(mean_squared_error(y_true_real, y_pred_real))
    mae = mean_absolute_error(y_true_real, y_pred_real)
    r2 = r2_score(y_true_real, y_pred_real)

    print(f"\n Student Performance:")
    print(f"   RMSE: {rmse:.4f}")
    print(f"   MAE:  {mae:.4f}")
    print(f"   R²:   {r2:.5f}")
    
    if r2 > 0.9:
        print(" Excellent distillation result!")
    elif r2 > 0.7:
        print(" Good result, student learned well.")
    else:
        print(" Student struggled to learn from teacher.")


if __name__ == "__main__":
    train_student_kd_regression()
