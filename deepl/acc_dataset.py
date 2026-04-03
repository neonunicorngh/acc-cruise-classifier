import os
import glob
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


def zero_order_hold_align(speed_df, acc_df):
    speed_df = speed_df.copy()
    acc_df = acc_df.copy()

    speed_df["Time"] = pd.to_numeric(speed_df["Time"], errors="coerce")
    acc_df["Time"] = pd.to_numeric(acc_df["Time"], errors="coerce")
    speed_df["Message"] = pd.to_numeric(speed_df["Message"], errors="coerce")
    acc_df["Message"] = pd.to_numeric(acc_df["Message"], errors="coerce")

    speed_df = speed_df.dropna(subset=["Time", "Message"])
    acc_df = acc_df.dropna(subset=["Time", "Message"])

    speed_df = speed_df.sort_values("Time").drop_duplicates(subset=["Time"], keep="last").reset_index(drop=True)
    acc_df = acc_df.sort_values("Time").drop_duplicates(subset=["Time"], keep="last").reset_index(drop=True)

    merged = pd.merge_asof(
        speed_df,
        acc_df[["Time", "Message"]],
        on="Time",
        direction="backward"
    )

    merged = merged.dropna().reset_index(drop=True)
    return merged


def build_windows(values, labels, k=50):
    X, y = [], []
    for i in range(k, len(values)):
        X.append(values[i-k:i+1])   # length k+1
        y.append(labels[i])
    return np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.float32)


def load_one_experiment(speed_csv, acc_csv, k=50):
    speed_df = pd.read_csv(speed_csv)[["Time", "Message"]].copy()
    acc_df = pd.read_csv(acc_csv)[["Time", "Message"]].copy()

    speed_df["Message"] = pd.to_numeric(speed_df["Message"], errors="coerce") / 3.6
    acc_df["Message"] = (pd.to_numeric(acc_df["Message"], errors="coerce") == 6).astype(float)

    merged = zero_order_hold_align(speed_df, acc_df)

    v = merged["Message_x"].values.astype(np.float32)
    y = merged["Message_y"].values.astype(np.float32)

    X, Y = build_windows(v, y, k=k)
    return X, Y


class ACCDataset(Dataset):
    def __init__(self, X, y, mean=None, std=None):
        self.X = X.astype(np.float32)
        self.y = y.astype(np.float32)

        if mean is None or std is None:
            self.mean = self.X.mean(axis=0, keepdims=True)
            self.std = self.X.std(axis=0, keepdims=True) + 1e-8
        else:
            self.mean = mean
            self.std = std

        self.Xn = (self.X - self.mean) / self.std

    def __len__(self):
        return len(self.Xn)

    def __getitem__(self, idx):
        return (
            torch.tensor(self.Xn[idx], dtype=torch.float32),
            torch.tensor(self.y[idx], dtype=torch.float32)
        )


def collect_experiments(data_dir):
    speed_files = sorted(glob.glob(os.path.join(data_dir, "*decoded_wheel_speed_fl.csv")))
    experiments = []

    for speed_csv in speed_files:
        acc_csv = speed_csv.replace(
            "_CAN_Messages_decoded_wheel_speed_fl.csv",
            "_CAN_Messages_decoded_acc_status.csv"
        )
        if os.path.exists(acc_csv):
            experiments.append((speed_csv, acc_csv))

    return experiments