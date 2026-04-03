# ACC Cruise Control State Classifier

## Overview
This project builds a supervised learning model to predict whether Adaptive Cruise Control (ACC) is enabled using vehicle speed data.

Binary classification:
- 0 → ACC OFF
- 1 → ACC ON (original label = 6)

---

## Dataset
- Path: `/data/CPE_487-587/ACCDataset`
- Input: wheel speed signals
- Label: ACC status

### Preprocessing
- Converted speed from km/h → m/s
- Used Zero-Order Hold to align labels with speed timestamps
- Built temporal features using previous speed values

---

## Model

We model:

y_t = f(v_t, v_{t-1}, ..., v_{t-k})

### Final Setup
- k = 10
- seed = 13
- Model = Fully Connected Neural Network

### Architecture
- Linear → BatchNorm → ReLU → Dropout
- Linear → BatchNorm → ReLU → Dropout
- Linear → Output

---

## Training
- Loss: Binary Cross Entropy
- Optimizer: Adam
- Learning rate: 8e-4
- Batch size: 256
- Early stopping used

---

## Validation Results

- Accuracy: 0.8062
- Precision: 0.7916
- Recall: 0.9336
- F1 Score: 0.8567
- Threshold: 0.46

---

## Discussion
The model achieves high recall, meaning it detects ACC activation well.

However, accuracy is limited (~80%) because:
- Speed alone does not fully define ACC behavior

Missing signals likely include:
- throttle
- brake
- radar distance

---

## Saved Model (Submission)

Located in: outputs_final_submission/

Files:
- best_accnet.pt → trained model
- scaler.json → normalization info
- accnet.onnx → deployment model
- accnet.onnx.data → ONNX weights

---

## How to Run

### Train
```bash
bash scripts/run_train.sh