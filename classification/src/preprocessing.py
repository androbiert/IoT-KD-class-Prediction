
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder

# Load data
df = pd.read_csv("../../data/data.csv")
print("Original shape:", df.shape)

# Drop non-informative identifiers (IP, ports)
df = df.drop(["ip_src", "ip_dst", "prt_src", "prt_dst"], axis=1)


for col in ["proto", "scenario"]:
    df[col] = LabelEncoder().fit_transform(df[col])


df["mean_iat"] = df[["fwd_mean_iat", "bwd_mean_iat"]].mean(axis=1)
df["std_iat"] = df[["fwd_std_iat", "bwd_std_iat"]].mean(axis=1)
df["min_iat"] = df[["fwd_min_iat", "bwd_min_iat"]].min(axis=1)
df["max_iat"] = df[["fwd_max_iat", "bwd_max_iat"]].max(axis=1)

df["mean_pkt_len"] = df[["fwd_mean_pkt_len", "bwd_mean_pkt_len"]].mean(axis=1)
df["std_pkt_len"] = df[["fwd_std_pkt_len", "bwd_std_pkt_len"]].mean(axis=1)
df["min_pkt_len"] = df[["fwd_min_pkt_len", "bwd_min_pkt_len"]].min(axis=1)
df["max_pkt_len"] = df[["fwd_max_pkt_len", "bwd_max_pkt_len"]].max(axis=1)

df["total_pkts"] = df["fwd_num_pkts"] + df["bwd_num_pkts"]
df["total_bytes"] = df["fwd_num_bytes"] + df["bwd_num_bytes"]

flag_cols = [
    "fwd_num_psh_flags", "bwd_num_psh_flags",
    "fwd_num_rst_flags", "bwd_num_rst_flags",
    "fwd_num_urg_flags", "bwd_num_urg_flags"
]
df["total_flags"] = df[flag_cols].sum(axis=1)

# Drop redundant columns
df = df.drop(columns=[c for c in df.columns if c.startswith(("fwd_", "bwd_"))])
print(" Reduced feature set:", df.shape)

# Save cleaned dataset
df.to_csv("../../data/cls.csv", index=False)
print(" Saved to data/cls.csv")
