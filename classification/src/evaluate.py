import os
import torch
import torch.nn as nn
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve
)
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

from dataset import get_dataloaders
from model import TeacherNet, StudentNet



DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_TYPE = "student"   # or "student"
MODEL_PATH = f"../saved_models/{MODEL_TYPE}_model.pth"


# ============================================================
#  LOAD MODEL
# ============================================================
def load_model(model_type, input_dim, num_classes=2):
    if model_type == "teacher":
        model = TeacherNet(input_dim=input_dim, num_classes=num_classes)
    elif model_type == "student":
        model = StudentNet(input_dim=input_dim, num_classes=num_classes)
    else:
        raise ValueError(" Invalid model type: must be 'teacher' or 'student'.")

    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
    print(f"Loaded {model_type.upper()} model from {MODEL_PATH}")
    return model


# ============================================================
#  EVALUATION FUNCTION
# ============================================================
def evaluate_model(model, test_loader):
    y_true, y_pred, y_probs = [], [], []

    with torch.no_grad():
        for Xb, yb in test_loader:
            Xb, yb = Xb.to(DEVICE), yb.to(DEVICE)
            outputs = model(Xb)
            probs = torch.softmax(outputs, dim=1)
            preds = torch.argmax(probs, dim=1)

            y_true.extend(yb.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())
            y_probs.extend(probs[:, 1].cpu().numpy())

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    y_probs = np.array(y_probs)

    # Metrics
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred)
    rec = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    auc = roc_auc_score(y_true, y_probs)

    print("\n Classification Report:")
    print(classification_report(y_true, y_pred, digits=4))
    print(" Accuracy:", round(acc, 4))
    print(" Precision:", round(prec, 4))
    print(" Recall:", round(rec, 4))
    print(" F1-score:", round(f1, 4))
    print(" ROC-AUC:", round(auc, 4))

    return y_true, y_pred, y_probs


def plot_confusion_matrix(y_true, y_pred, model_type):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False)
    plt.title(f"Confusion Matrix — {model_type.title()} Model")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    plt.savefig(f'confusion_matrix_{model_type}')
    plt.show()



def plot_roc_curve(y_true, y_probs, model_type):
    fpr, tpr, _ = roc_curve(y_true, y_probs)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label=f"{model_type.title()} (AUC = {roc_auc_score(y_true, y_probs):.4f})")
    plt.plot([0, 1], [0, 1], 'r--')
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend()
    plt.grid(True)
    plt.savefig(f'roc_curve_{model_type}')
    plt.show()




if __name__ == "__main__":
    print(f" Evaluating {MODEL_TYPE.upper()} Model...")
    train_loader, test_loader, input_dim = get_dataloaders()

    model = load_model(MODEL_TYPE, input_dim=input_dim)
    y_true, y_pred, y_probs = evaluate_model(model, test_loader)

    plot_confusion_matrix(y_true, y_pred, MODEL_TYPE)
    plot_roc_curve(y_true, y_probs, MODEL_TYPE)
