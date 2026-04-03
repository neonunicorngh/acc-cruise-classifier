import os
import re
import json
import csv
import subprocess

SEEDS = [1, 2, 3, 5, 7, 11, 13, 17, 21, 29, 42, 77, 88, 99, 123, 222, 333]
DATA_DIR = "/data/CPE_487-587/ACCDataset"
BASE_OUT = "seed_search_runs"
K = 50
EPOCHS = 1
BATCH_SIZE = 256
LR = 8e-4

os.makedirs(BASE_OUT, exist_ok=True)

summary = []

for seed in SEEDS:
    out_dir = os.path.join(BASE_OUT, f"seed_{seed}")
    log_file = os.path.join(BASE_OUT, f"seed_{seed}.log")

    cmd = [
        "python", "-m", "scripts.train_acc",
        "--data_dir", DATA_DIR,
        "--out_dir", out_dir,
        "--epochs", str(EPOCHS),
        "--batch_size", str(BATCH_SIZE),
        "--k", str(K),
        "--lr", str(LR),
        "--seed", str(seed),
    ]

    print(f"\n=== Running seed {seed} ===")

    with open(log_file, "w") as f:
        subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, text=True)

    with open(log_file, "r") as f:
        text = f.read()

    match = re.search(
        r"Epoch\s+001/\d+\s+\|\s+loss=([0-9.]+)\s+\|\s+val_acc=([0-9.]+)\s+\|\s+val_precision=([0-9.]+)\s+\|\s+val_recall=([0-9.]+)\s+\|\s+val_f1=([0-9.]+)\s+\|\s+best_th=([0-9.]+)",
        text
    )

    if match:
        row = {
            "seed": seed,
            "loss": float(match.group(1)),
            "val_acc": float(match.group(2)),
            "val_precision": float(match.group(3)),
            "val_recall": float(match.group(4)),
            "val_f1": float(match.group(5)),
            "best_threshold": float(match.group(6)),
            "log_file": log_file,
            "out_dir": out_dir,
        }
    else:
        row = {
            "seed": seed,
            "loss": None,
            "val_acc": None,
            "val_precision": None,
            "val_recall": None,
            "val_f1": None,
            "best_threshold": None,
            "log_file": log_file,
            "out_dir": out_dir,
        }

    summary.append(row)

summary = sorted(
    summary,
    key=lambda x: (-1 if x["val_f1"] is None else -x["val_f1"], -1 if x["val_acc"] is None else -x["val_acc"])
)

json_path = os.path.join(BASE_OUT, "summary_epoch1.json")
with open(json_path, "w") as f:
    json.dump(summary, f, indent=2)

csv_path = os.path.join(BASE_OUT, "summary_epoch1.csv")
with open(csv_path, "w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=["seed", "loss", "val_acc", "val_precision", "val_recall", "val_f1", "best_threshold", "log_file", "out_dir"]
    )
    writer.writeheader()
    writer.writerows(summary)

print("\n=== Epoch-1 Seed Screening Summary ===")
for row in summary:
    print(row)

print(f"\nSaved JSON summary to {json_path}")
print(f"Saved CSV summary to {csv_path}")