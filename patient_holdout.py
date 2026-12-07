"""Fit image and tabular classifiers with one patient-disjoint holdout."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit
from torch import nn
from torch.utils.data import DataLoader, Dataset
from xgboost import XGBClassifier

FEATURES = ["age", "bp", "cholesterol"]


def split_rows(csv_path, seed=42):
    frame = pd.read_csv(csv_path, dtype={"patient_id": "string"})
    required = ["patient_id", "image_path", "label", *FEATURES]
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError("Missing CSV columns: " + ", ".join(missing))
    if frame[required].isna().any().any():
        raise ValueError("A required input field is missing.")
    frame = frame[required].copy()
    frame["patient_id"] = frame.patient_id.str.strip()
    if (frame.patient_id == "").any() or not frame.label.isin([0, 1]).all():
        raise ValueError("Each row needs a patient ID and a binary label.")
    if not np.isfinite(frame[FEATURES].to_numpy(dtype=float)).all():
        raise ValueError("Tabular features must be finite.")
    frame["image_path"] = [(Path(csv_path).parent / name).resolve() for name in frame.image_path]
    if frame.groupby("image_path").patient_id.nunique().max() > 1:
        raise ValueError("The same image path belongs to different patient IDs.")
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    train_idx, test_idx = next(splitter.split(frame, groups=frame.patient_id))
    train, test = frame.iloc[train_idx], frame.iloc[test_idx]
    if train.label.nunique() != 2:
        raise ValueError("Both labels must occur in the training patients.")
    return train, test


class Scans(Dataset):
    def __init__(self, frame):
        self.paths = frame.image_path.tolist()
        self.tabular = torch.tensor(frame[FEATURES].to_numpy(dtype=np.float32))
        self.labels = torch.tensor(frame.label.to_numpy(dtype=np.int64))

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as im:
            pixels = np.array(im.convert("RGB").resize((64, 64)), dtype=np.float32) / 255
        return torch.from_numpy(pixels).permute(2, 0, 1), self.tabular[index], self.labels[index]


def combined(loader, encoder):
    blocks, outcomes = [], []
    encoder.eval()
    with torch.no_grad():
        for images, tabular, labels in loader:
            blocks.append(torch.cat((tabular, encoder(images)), dim=1).numpy())
            outcomes.append(labels.numpy())
    return np.concatenate(blocks), np.concatenate(outcomes)


def run(csv_path, epochs=2, seed=42):
    if epochs < 1:
        raise ValueError("At least one training epoch is required.")
    torch.manual_seed(seed)
    train, holdout = split_rows(csv_path, seed)
    train_data = Scans(train)
    encoder = nn.Sequential(
        nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d((4, 4)),
        nn.Flatten(), nn.Linear(32 * 4 * 4, 64), nn.ReLU(),
    )
    classifier = nn.Sequential(encoder, nn.Linear(64, 2))
    optimizer = torch.optim.Adam(classifier.parameters(), lr=0.001)
    training_batches = DataLoader(train_data, batch_size=8, shuffle=True)
    for _ in range(epochs):
        for images, _, labels in training_batches:
            optimizer.zero_grad()
            nn.functional.cross_entropy(classifier(images), labels).backward()
            optimizer.step()

    x_train, y_train = combined(DataLoader(train_data, batch_size=8), encoder)
    model = XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, random_state=seed, n_jobs=1)
    model.fit(x_train, y_train)
    x_test, y_test = combined(DataLoader(Scans(holdout), batch_size=8), encoder)
    predicted = model.predict(x_test)
    tabular_model = XGBClassifier(**model.get_params())
    tabular_model.fit(x_train[:, :len(FEATURES)], y_train)
    tabular_predictions = tabular_model.predict(x_test[:, :len(FEATURES)])
    majority = int(np.argmax(np.bincount(y_train, minlength=2)))
    comparisons = {
        "training_majority": np.full_like(y_test, majority),
        "tabular_only": tabular_predictions,
        "image_and_tabular": predicted,
    }
    return {
        "seed": seed, "train_patients": int(train.patient_id.nunique()),
        "holdout_patients": int(holdout.patient_id.nunique()), "train_rows": len(train),
        "holdout_rows": len(holdout), "correct_holdout_rows": int((predicted == y_test).sum()),
        "row_accuracy": float((predicted == y_test).mean()),
        "holdout_predictions": {
            name: {"correct": int((values == y_test).sum()),
                   "true_positive": int(((values == 1) & (y_test == 1)).sum()),
                   "false_positive": int(((values == 1) & (y_test == 0)).sum()),
                   "true_negative": int(((values == 0) & (y_test == 0)).sum()),
                   "false_negative": int(((values == 0) & (y_test == 1)).sum())}
            for name, values in comparisons.items()
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    print(json.dumps(run(args.csv, args.epochs, args.seed), indent=2))
