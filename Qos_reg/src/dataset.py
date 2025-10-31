
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from preprocessing import load_and_preprocess_data

def get_dataloaders(batch_size=128, val_size=0.15, test_size=0.15):
    """
    Prepare DataLoaders for throughput regression with proper train/val/test splits.
    
    Args:
        batch_size: Batch size for DataLoaders
        val_size: Proportion of data for validation (default: 0.15)
        test_size: Proportion of data for test (default: 0.15)
        
    Returns:
        train_loader, val_loader, test_loader, input_dim, scaler_X, scaler_y
    """
    df = load_and_preprocess_data()

    # Features that leak information about throughput
    leak_throughput = [
        "fwd_num_bytes", "bwd_num_bytes",
        "fwd_mean_iat", "bwd_mean_iat",
        "fwd_std_iat", "bwd_std_iat",
        "fwd_min_iat", "bwd_min_iat",
        "fwd_max_iat", "bwd_max_iat"
    ]

    # Drop throughput_original if it exists (from log transform)
    drop_cols = leak_throughput + ["is_attack", "scenario", "throughput", "throughput_original"]
    
    # Features and target
    X = df.drop(columns=drop_cols, errors="ignore").values
    y = df["throughput"].values.reshape(-1, 1)
    
    print(f"\n Creating data splits...")
    print(f"   Total samples: {len(X):,}")
    print(f"   Features: {X.shape[1]}")

    # First split: separate test set
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42
    )
    
    # Second split: separate train and validation
    val_ratio = val_size / (1 - test_size)  # Adjust val_size relative to remaining data
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_ratio, random_state=42
    )

    print(f"   Train: {len(X_train):,} ({len(X_train)/len(X):.1%})")
    print(f"   Val:   {len(X_val):,} ({len(X_val)/len(X):.1%})")
    print(f"   Test:  {len(X_test):,} ({len(X_test)/len(X):.1%})")

    # Scaling (fit only on training data!)
    scaler_X = StandardScaler()
    scaler_y = StandardScaler()

    X_train = scaler_X.fit_transform(X_train)
    X_val = scaler_X.transform(X_val)
    X_test = scaler_X.transform(X_test)
    
    y_train = scaler_y.fit_transform(y_train)
    y_val = scaler_y.transform(y_val)
    y_test = scaler_y.transform(y_test)

    # Convert to PyTorch tensors
    X_train = torch.tensor(X_train, dtype=torch.float32)
    X_val = torch.tensor(X_val, dtype=torch.float32)
    X_test = torch.tensor(X_test, dtype=torch.float32)
    
    y_train = torch.tensor(y_train, dtype=torch.float32)
    y_val = torch.tensor(y_val, dtype=torch.float32)
    y_test = torch.tensor(y_test, dtype=torch.float32)

    # Create DataLoaders
    train_loader = DataLoader(
        TensorDataset(X_train, y_train), 
        batch_size=batch_size, 
        shuffle=True
    )
    val_loader = DataLoader(
        TensorDataset(X_val, y_val), 
        batch_size=batch_size, 
        shuffle=False
    )
    test_loader = DataLoader(
        TensorDataset(X_test, y_test), 
        batch_size=batch_size, 
        shuffle=False
    )

    input_dim = X_train.shape[1]
    print(f"\n Data loaders ready | Input dim: {input_dim}")

    return train_loader, val_loader, test_loader, input_dim, scaler_X, scaler_y


if __name__ == "__main__":
    train_loader, val_loader, test_loader, input_dim, _, _ = get_dataloaders()
    
    print(f"\n Verification:")
    print(f"   Train batches: {len(train_loader)}")
    print(f"   Val batches: {len(val_loader)}")
    print(f"   Test batches: {len(test_loader)}")
