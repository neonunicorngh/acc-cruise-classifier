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
- Loss: Binary Cross Entropy (final model)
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

## Additional Experiments

### Focal Tversky Loss (Imbalance Handling)

An additional experiment was conducted using **Focal Tversky Loss** to address class imbalance.

#### Results
- Accuracy: ~0.62  
- Precision: ~0.62  
- Recall: 1.00  
- F1 Score: ~0.77  

#### Observation
The model collapsed to predicting the positive class (ACC ON) for most samples, resulting in:
- Perfect recall
- Poor precision and accuracy

#### Conclusion
Focal Tversky Loss caused overprediction of the positive class and degraded performance.  
Therefore, Binary Cross Entropy was selected for the final model.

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

Located in: `outputs_final_submission/`

Files:
- `best_accnet.pt` → trained PyTorch model  
- `scaler.json` → normalization parameters  
- `accnet.onnx` → deployment model  
- `accnet.onnx.data` → ONNX weights  

---

## How to Run

### Train
```bash
bash scripts/run_train.sh

---

## Notes
- Tried larger window (k = 50) → no major improvement
- Final choice: k = 10 (simpler + required)
- Multiple seeds tested → seed 13 performed best