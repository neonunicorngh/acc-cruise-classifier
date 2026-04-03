import os
import json
import random
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from deepl.acc_dataset import load_one_experiment, ACCDataset, collect_experiments
from deepl.acc_classifier import ACCNet
from deepl.losses import AccuracyLoss


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pick_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_train_val_split(experiments, val_ratio=0.2, seed=42):
    rng = np.random.RandomState(seed)
    idx = np.arange(len(experiments))
    rng.shuffle(idx)
    n_val = max(1, int(len(experiments) * val_ratio))
    val_idx = set(idx[:n_val])

    train_exps = [experiments[i] for i in range(len(experiments)) if i not in val_idx]
    val_exps = [experiments[i] for i in range(len(experiments)) if i in val_idx]
    return train_exps, val_exps


def build_dataset_from_experiments(experiments, k=50, mean=None, std=None):
    X_all, y_all = [], []

    for speed_csv, acc_csv in experiments:
        X, y = load_one_experiment(speed_csv, acc_csv, k=k)
        if len(X) > 0:
            X_all.append(X)
            y_all.append(y)

    if len(X_all) == 0:
        raise RuntimeError("No samples were created from the experiment list.")

    X_all = np.concatenate(X_all, axis=0)
    y_all = np.concatenate(y_all, axis=0)

    return ACCDataset(X_all, y_all, mean=mean, std=std)


def compute_metrics(y_true, probs, threshold=0.5):
    preds = (probs >= threshold).astype(np.float32)
    return {
        "accuracy": accuracy_score(y_true, preds),
        "precision": precision_score(y_true, preds, zero_division=0),
        "recall": recall_score(y_true, preds, zero_division=0),
        "f1": f1_score(y_true, preds, zero_division=0),
    }


def evaluate_and_find_best_threshold_for_accuracy(model, loader, device):
    model.eval()
    y_true, y_prob = [], []

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            logits = model(x)
            probs = torch.sigmoid(logits).cpu().numpy()
            y_true.extend(y.numpy())
            y_prob.extend(probs)

    y_true = np.asarray(y_true, dtype=np.float32)
    y_prob = np.asarray(y_prob, dtype=np.float32)

    thresholds = np.arange(0.05, 0.96, 0.01)

    best_threshold = 0.5
    best_metrics = compute_metrics(y_true, y_prob, threshold=0.5)

    for th in thresholds:
        metrics = compute_metrics(y_true, y_prob, threshold=th)
        if metrics["accuracy"] > best_metrics["accuracy"]:
            best_metrics = metrics
            best_threshold = float(th)

    return best_metrics, best_threshold


def main(args):
    set_seed(args.seed)
    device = pick_device()
    print("Using device:", device)

    experiments = collect_experiments(args.data_dir)
    print("Matched experiments:", len(experiments))

    train_exps, val_exps = make_train_val_split(experiments, val_ratio=args.val_ratio, seed=args.seed)
    print("Train experiments:", len(train_exps))
    print("Val experiments:", len(val_exps))

    train_ds_tmp = build_dataset_from_experiments(train_exps, k=args.k)
    mean, std = train_ds_tmp.mean, train_ds_tmp.std

    train_ds = build_dataset_from_experiments(train_exps, k=args.k, mean=mean, std=std)
    val_ds = build_dataset_from_experiments(val_exps, k=args.k, mean=mean, std=std)

    print("Train samples:", len(train_ds))
    print("Val samples:", len(val_ds))

    y_train = train_ds.y.astype(int)
    class_counts = np.bincount(y_train, minlength=2)
    print("Train class counts:", class_counts)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=torch.cuda.is_available()
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=torch.cuda.is_available()
    )

    model = ACCNet(input_window=args.k + 1, dropout=args.dropout).to(device)
    criterion = AccuracyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", patience=4, factor=0.5
    )

    os.makedirs(args.out_dir, exist_ok=True)
    best_acc = -1.0
    best_threshold = 0.5
    patience_counter = 0

    for epoch in range(args.epochs):
        model.train()
        losses = []

        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        metrics, threshold = evaluate_and_find_best_threshold_for_accuracy(model, val_loader, device)
        scheduler.step(metrics["accuracy"])

        print(
            f"Epoch {epoch+1:03d}/{args.epochs} | "
            f"loss={np.mean(losses):.4f} | "
            f"val_acc={metrics['accuracy']:.4f} | "
            f"val_precision={metrics['precision']:.4f} | "
            f"val_recall={metrics['recall']:.4f} | "
            f"val_f1={metrics['f1']:.4f} | "
            f"best_th={threshold:.2f}"
        )

        if metrics["accuracy"] > best_acc:
            best_acc = metrics["accuracy"]
            best_threshold = threshold
            patience_counter = 0

            torch.save(model.state_dict(), os.path.join(args.out_dir, "best_accnet.pt"))

            with open(os.path.join(args.out_dir, "scaler.json"), "w") as f:
                json.dump(
                    {
                        "mean": mean.squeeze().tolist(),
                        "std": std.squeeze().tolist(),
                        "k": args.k,
                        "threshold": best_threshold,
                        "model_type": "cnn1d_accuracy"
                    },
                    f,
                    indent=2
                )

            print("Saved best model.")
        else:
            patience_counter += 1

        if patience_counter >= args.early_stop_patience:
            print("Early stopping triggered.")
            break

    print("Best validation accuracy:", best_acc)
    print("Best threshold:", best_threshold)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--out_dir", type=str, default="outputs_accuracy_final")
    parser.add_argument("--k", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--lr", type=float, default=8e-4)
    parser.add_argument("--val_ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--early_stop_patience", type=int, default=8)
    args = parser.parse_args()
    main(args)