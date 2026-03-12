from __future__ import annotations

import argparse
import json
import os
import platform
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import cv2
import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from backend.ml.features import DEFAULT_HOG_CONFIG, hog_config_dict, extract_hog_features
from backend.ml.preprocess import DEFAULT_PREPROCESS_CONFIG, preprocess_bgr_to_gray


def iter_images(dataset_dir: Path, class_names: list[str]) -> tuple[list[np.ndarray], list[str]]:
    X: list[np.ndarray] = []
    y: list[str] = []
    for label in class_names:
        class_dir = dataset_dir / label
        if not class_dir.exists():
            continue
        for filename in os.listdir(class_dir):
            image_path = class_dir / filename
            try:
                img = cv2.imread(str(image_path))
                if img is None:
                    continue
                gray = preprocess_bgr_to_gray(img, DEFAULT_PREPROCESS_CONFIG)
                feats = extract_hog_features(gray, DEFAULT_HOG_CONFIG)
                X.append(feats.astype(np.float32))
                y.append(label)
            except Exception:
                continue
    return X, y


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", type=str, default="dataset/train", help="Folder with class subfolders.")
    parser.add_argument("--classes", type=str, default="NORMAL,PNEUMONIA", help="Comma-separated class folder names.")
    parser.add_argument("--output", type=str, default="backend/model/model.joblib", help="Where to save model artifact.")
    parser.add_argument("--metrics-out", type=str, default="backend/model/metrics.json", help="Where to save metrics JSON.")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    dataset_dir = Path(args.dataset_dir)
    class_names = [c.strip() for c in args.classes.split(",") if c.strip()]

    X_list, y_list = iter_images(dataset_dir, class_names)
    if not X_list:
        raise SystemExit(f"No training images found under: {dataset_dir}")

    X = np.stack(X_list, axis=0)
    y = np.array(y_list)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=args.test_size,
        random_state=args.seed,
        stratify=y if len(np.unique(y)) > 1 else None,
    )

    base = Pipeline(
        steps=[
            ("scaler", StandardScaler(with_mean=True, with_std=True)),
            ("svc", LinearSVC(random_state=args.seed)),
        ]
    )

    # Calibrate to obtain predict_proba for confidence output
    clf = CalibratedClassifierCV(base, method="sigmoid", cv=3)
    clf.fit(X_train, y_train)

    pred = clf.predict(X_test)
    acc = float(accuracy_score(y_test, pred))

    labels_sorted = sorted(list(set(y_list)))
    report = classification_report(y_test, pred, labels=labels_sorted, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_test, pred, labels=labels_sorted).tolist()

    artifact_path = Path(args.output)
    artifact_path.parent.mkdir(parents=True, exist_ok=True)

    artifact = {
        "model": clf,
        "class_names": labels_sorted,
        "preprocess": asdict(DEFAULT_PREPROCESS_CONFIG),
        "hog": hog_config_dict(DEFAULT_HOG_CONFIG),
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
    }
    joblib.dump(artifact, artifact_path)

    metrics = {
        "accuracy": acc,
        "labels": labels_sorted,
        "confusion_matrix": cm,
        "classification_report": report,
        "n_train": int(X_train.shape[0]),
        "n_test": int(X_test.shape[0]),
    }
    metrics_path = Path(args.metrics_out)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("Saved model to:", artifact_path)
    print("Saved metrics to:", metrics_path)
    print("Accuracy:", acc)


if __name__ == "__main__":
    main()

