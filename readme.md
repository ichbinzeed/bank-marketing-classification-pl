# Bank Marketing Classification — PyTorch Lightning

A binary classification project that predicts whether a bank client will subscribe to a term deposit, based on the [Bank Marketing dataset](https://archive.ics.uci.edu/ml/datasets/Bank+Marketing).

Built with **PyTorch Lightning** to practice clean, production-style deep learning workflows.

---

## What this project does

- Predicts a yes/no outcome from customer and campaign data
- Trains a fully connected neural network with BatchNorm and Dropout
- Tracks metrics (accuracy, AUC-ROC) at every epoch using TorchMetrics
- Saves the best model automatically with ModelCheckpoint
- Stops early if the model stops improving (EarlyStopping)

---

## Results

| Metric | Value |
|--------|-------|
| AUC-ROC | **0.9393** |

![Confusion Matrix and ROC Curve](output.png)

---

## Tech stack

- **PyTorch + PyTorch Lightning** — model training and structure
- **TorchMetrics** — accuracy and AUC tracking
- **Pandas + NumPy** — data preprocessing (one-hot encoding, z-score normalization)
- **Scikit-learn** — evaluation (classification report, confusion matrix)
- **Matplotlib + Seaborn** — visualization

---

## Skills demonstrated

- Building a `LightningDataModule` with train/val/test splits and no data leakage
- Designing a `LightningModule` with a clean training loop
- Using callbacks for early stopping, checkpointing, and LR monitoring
- Evaluating a binary classifier with ROC curve and confusion matrix

---

## How to run

```bash
pip install lightning torchmetrics scikit-learn pandas matplotlib seaborn
```

Open `Clasi.ipynb` and run all cells.

> Dataset: `banking.csv` (not included — download from UCI repository)
