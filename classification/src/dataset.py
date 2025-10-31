import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


class IoTDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def preprocess_iot_data(csv_path="../../data/cls.csv"):
    """
    Load and preprocess IoT dataset:
      - Read CSV
      - Drop redundant columns
      - Normalize features
    """
    df = pd.read_csv(csv_path)

    # Split features and labels
    X = df.drop(columns=["is_attack", "scenario"], errors="ignore").values
    y = df["is_attack"].values.astype(np.int64)

    # Normalize features
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    return X, y, df.columns



def get_dataloaders(
    csv_path="../../data/cls.csv",
    batch_size=128,
    test_size=0.2,
    random_state=42
):
    """
    Loads dataset, splits into train/test, and returns DataLoaders.
    """
    X, y, feature_names = preprocess_iot_data(csv_path)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    train_dataset = IoTDataset(X_train, y_train)
    test_dataset = IoTDataset(X_test, y_test)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, test_loader, X_train.shape[1]


if __name__ == "__main__":
    print(" Loading IoT dataset...")
    train_loader, test_loader, input_dim = get_dataloaders()
    print(f" Input dimension: {input_dim}")
    Xb, yb = next(iter(train_loader))
    print(f" Batch example — X shape: {Xb.shape}, y shape: {yb.shape}")
