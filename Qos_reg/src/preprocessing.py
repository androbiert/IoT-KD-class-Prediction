
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder

def load_and_preprocess_data(path="../../data/data.csv", threshold=1.0e8, use_log=True):
    """
    Load and preprocess the dataset for throughput regression.
    Includes encoding, feature generation, outlier removal, and optional log transformation.
    
    Args:
        path: Path to the data CSV file
        threshold: Maximum throughput value in bytes/sec (default: 100 Mbps)
        use_log: Whether to apply log1p transformation to throughput (recommended)
    
    Returns:
        df_clean: Preprocessed DataFrame
    """

    # Load CSV
    print(f" Loading data from: {path}")
    df = pd.read_csv(path)
    initial_count = len(df)
    print(f"   Initial samples: {initial_count:,}")
    
    # Drop IP and port columns (not useful for regression)
    df = df.drop(["ip_src", "ip_dst", "prt_src", "prt_dst"], axis=1, errors="ignore")

    # Encode categorical features
    for col in ["proto", "scenario"]:
        if col in df.columns:
            df[col] = LabelEncoder().fit_transform(df[col])
            print(f"   Encoded '{col}': {df[col].nunique()} unique values")

    # Compute throughput feature (bytes/second)
    df["throughput"] = (df["fwd_num_bytes"] + df["bwd_num_bytes"]) / (
        df[["fwd_mean_iat", "bwd_mean_iat"]].mean(axis=1) + 1e-6
    )
    
    # Display initial throughput statistics
    print(f"\n Throughput statistics BEFORE cleaning:")
    print(f"   Min: {df['throughput'].min():.2e} bytes/sec")
    print(f"   Max: {df['throughput'].max():.2e} bytes/sec ({df['throughput'].max()/1e6:.1f} Mbps)")
    print(f"   Mean: {df['throughput'].mean():.2e} bytes/sec")
    print(f"   Median: {df['throughput'].median():.2e} bytes/sec")

    # Remove unrealistic throughput values (outliers)
    df_clean = df[df["throughput"] <= threshold].copy()
    removed = initial_count - len(df_clean)
    
    print(f"\n🧹 Outlier removal (threshold: {threshold/1e6:.0f} Mbps):")
    print(f"   Removed: {removed:,} samples ({removed/initial_count:.2%})")
    print(f"   Remaining: {len(df_clean):,} samples")
    
    # Remove any NaN or infinite values
    df_clean = df_clean.replace([np.inf, -np.inf], np.nan)
    nan_count = df_clean.isna().any(axis=1).sum()
    if nan_count > 0:
        print(f"   Removing {nan_count} rows with NaN/Inf values")
        df_clean = df_clean.dropna()
    
    # Apply log1p transformation (stabilizes large values)
    if use_log:
        print(f"\n Applying log1p transformation to throughput")
        df_clean["throughput_original"] = df_clean["throughput"].copy()
        df_clean["throughput"] = np.log1p(df_clean["throughput"])
        print(f"   Transformed range: [{df_clean['throughput'].min():.2f}, {df_clean['throughput'].max():.2f}]")
    
    # Final statistics
    print(f"\n Throughput statistics AFTER preprocessing:")
    print(df_clean["throughput"].describe())

    return df_clean


if __name__ == "__main__":
    df = load_and_preprocess_data()
    print(f"\n Final shape: {df.shape}")
    print(f" Features: {list(df.columns)}")
