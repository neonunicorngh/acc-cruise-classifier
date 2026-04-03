import json
import argparse
import numpy as np
import torch
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

from deepl.acc_dataset import load_one_experiment
from deepl.acc_classifier import ACCNet


def main(args):
    with open(args.scaler_json, "r") as f:
        scaler = json.load(f)

    mean = np.asarray(scaler["mean"], dtype=np.float32)[None, :]
    std = np.asarray(scaler["std"], dtype=np.float32)[None, :]
    k = int(scaler["k"])
    threshold = float(scaler.get("threshold", 0.5))

    X, y = load_one_experiment(args.speed_csv, args.acc_csv, k=k)
    Xn = (X - mean) / std

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ACCNet(input_window=k + 1, dropout=0.0).to(device)
    model.load_state_dict(torch.load(args.ckpt, map_location=device))
    model.eval()

    probs_all = []
    with torch.no_grad():
        for i in range(0, len(Xn), args.batch_size):
            xb = torch.tensor(Xn[i:i + args.batch_size], dtype=torch.float32).to(device)
            logits = model(xb)
            probs = torch.sigmoid(logits).cpu().numpy()
            probs_all.append(probs)

    probs_all = np.concatenate(probs_all, axis=0)
    preds = (probs_all >= threshold).astype(np.float32)

    print("Device:", device)
    print("Threshold:", threshold)
    print("Samples:", len(y))
    print(f"Accuracy : {accuracy_score(y, preds):.4f}")
    print(f"Precision: {precision_score(y, preds, zero_division=0):.4f}")
    print(f"Recall   : {recall_score(y, preds, zero_division=0):.4f}")
    print(f"F1       : {f1_score(y, preds, zero_division=0):.4f}")
    print("Confusion matrix:")
    print(confusion_matrix(y, preds))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--speed_csv", type=str, required=True)
    parser.add_argument("--acc_csv", type=str, required=True)
    parser.add_argument("--ckpt", type=str, default="outputs_final_cnn/best_accnet.pt")
    parser.add_argument("--scaler_json", type=str, default="outputs_final_cnn/scaler.json")
    parser.add_argument("--batch_size", type=int, default=4096)
    args = parser.parse_args()
    main(args)