import argparse
import json
import torch
from deepl.acc_classifier import ACCNet


def main(args):
    with open(args.scaler_json, "r") as f:
        scaler = json.load(f)

    k = int(scaler["k"])

    model = ACCNet(input_window=k + 1, dropout=0.0)
    model.load_state_dict(torch.load(args.ckpt, map_location="cpu"))
    model.eval()

    dummy = torch.randn(1, k + 1)

    torch.onnx.export(
        model,
        dummy,
        args.onnx_out,
        input_names=["speed_window"],
        output_names=["logits"],
        dynamic_axes={
            "speed_window": {0: "batch_size"},
            "logits": {0: "batch_size"}
        },
        opset_version=18
    )

    print("Saved ONNX model to:", args.onnx_out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, default="outputs_final_cnn/best_accnet.pt")
    parser.add_argument("--scaler_json", type=str, default="outputs_final_cnn/scaler.json")
    parser.add_argument("--onnx_out", type=str, default="outputs_final_cnn/accnet.onnx")
    args = parser.parse_args()
    main(args)