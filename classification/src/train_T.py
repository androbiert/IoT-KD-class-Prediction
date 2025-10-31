import os
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
# from torch.utils.data import DataLoader, TensorDataset
from dataset import get_dataloaders
from tqdm import tqdm
import pandas as pd
import numpy as np

from model import TeacherNet



DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EPOCHS = 30
BATCH_SIZE = 128
LR = 1e-3
SAVE_PATH = "../saved_models"
os.makedirs(SAVE_PATH, exist_ok=True)



def train_teacher(model, train_loader, criterion, optimizer, epochs=EPOCHS):
    model.train()
    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        train_loop = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}")

        for i,(X_batch, y_batch) in enumerate(train_loop):
            X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch}/{epochs} | Loss: {avg_loss:.4f}")


def evaluate(model, test_loader):
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            X_batch = X_batch.to(DEVICE)
            outputs = model(X_batch)
            preds = torch.argmax(outputs, dim=1).cpu().numpy()

            y_true.extend(y_batch.numpy())
            y_pred.extend(preds)

    print("\n Classification Report:")
    print(classification_report(y_true, y_pred))
    print(" Accuracy:", accuracy_score(y_true, y_pred))
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_true, y_pred))



if __name__ == "__main__":

    print(" Loading IoT dataset...")
    train_loader, test_loader, input_dim = get_dataloaders()
   

    model = TeacherNet(input_dim=input_dim, num_classes=2).to(DEVICE)


    print(f" Dataset ready: {input_dim} features")
    model = TeacherNet(input_dim=input_dim, num_classes=2).to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)

    print("\n Training Teacher Model...")
    train_teacher(model, train_loader, criterion, optimizer)

    print("\n Evaluating Teacher Model...")
    evaluate(model, test_loader)

    torch.save(model.state_dict(), os.path.join(SAVE_PATH, "teacher_model.pth"))
    print(f"\n Model saved to: {os.path.join(SAVE_PATH, 'teacher_model.pth')}")
