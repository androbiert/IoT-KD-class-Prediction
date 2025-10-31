import os
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

from dataset import get_dataloaders
from model import TeacherNet, StudentNet



DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EPOCHS = 15
BATCH_SIZE = 128
LR = 1e-3
TEMPERATURE = 2.0        # Softening factor for distillation
ALPHA = 0.5              # Balance between teacher & ground truth loss
MODEL_PATH = "../saved_models"
os.makedirs(MODEL_PATH, exist_ok=True)


class DistillationLoss(nn.Module):
    def __init__(self, temperature=4.0, alpha=0.5):
        super(DistillationLoss, self).__init__()
        self.temperature = temperature
        self.alpha = alpha
        self.ce_loss = nn.CrossEntropyLoss()
        self.kl_div = nn.KLDivLoss(reduction="batchmean")

    def forward(self, student_logits, teacher_logits, labels):
        """
        Combine standard CE loss and soft-target KL divergence.
        """
        T = self.temperature

        # Soft targets from teacher
        soft_teacher = torch.softmax(teacher_logits / T, dim=1)
        soft_student = torch.log_softmax(student_logits / T, dim=1)

        kd_loss = self.kl_div(soft_student, soft_teacher) * (T * T)
        ce_loss = self.ce_loss(student_logits, labels)

        return self.alpha * ce_loss + (1 - self.alpha) * kd_loss


def train_student(teacher_ckpt="../saved_models/teacher_model.pth"):
    
    train_loader, test_loader, input_dim = get_dataloaders(batch_size=BATCH_SIZE)
    print(f" Dataset ready with {input_dim} features")


    teacher = TeacherNet(input_dim=input_dim, num_classes=2).to(DEVICE)
    teacher.load_state_dict(torch.load(teacher_ckpt, map_location=DEVICE))
    teacher.eval()
    print(" Teacher model loaded successfully.")


    student = StudentNet(input_dim=input_dim, num_classes=2).to(DEVICE)


    criterion = DistillationLoss(temperature=TEMPERATURE, alpha=ALPHA)
    optimizer = optim.Adam(student.parameters(), lr=LR)

    for epoch in range(EPOCHS):
        student.train()
        running_loss = 0.0

        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}")
        for Xb, yb in loop:
            Xb, yb = Xb.to(DEVICE), yb.to(DEVICE)

            optimizer.zero_grad()

            with torch.no_grad():
                teacher_logits = teacher(Xb)

            student_logits = student(Xb)
            loss = criterion(student_logits, teacher_logits, yb)

            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            loop.set_postfix(loss=loss.item())

        avg_loss = running_loss / len(train_loader)
        print(f" Epoch {epoch+1}/{EPOCHS} | Loss: {avg_loss:.5f}")

    # Save model
    torch.save(student.state_dict(), os.path.join(MODEL_PATH, "student_model.pth"))
    print(" Student model saved successfully!")



def evaluate_student(model_path="../saved_models/student_model.pth"):
    _, test_loader, input_dim = get_dataloaders(batch_size=BATCH_SIZE)

    student = StudentNet(input_dim=input_dim, num_classes=2).to(DEVICE)
    student.load_state_dict(torch.load(model_path, map_location=DEVICE))
    student.eval()

    y_true, y_pred = [], []

    with torch.no_grad():
        for Xb, yb in test_loader:
            Xb, yb = Xb.to(DEVICE), yb.to(DEVICE)
            preds = torch.argmax(student(Xb), dim=1)
            y_true.extend(yb.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())

    print("\n Classification Report:")
    print(classification_report(y_true, y_pred))
    print("Confusion Matrix:\n", confusion_matrix(y_true, y_pred))
    print(f" Accuracy: {accuracy_score(y_true, y_pred):.4f}")



if __name__ == "__main__":
    train_student()
    evaluate_student()
