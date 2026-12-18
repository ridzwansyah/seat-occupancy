"""Train and compare YOLOv8n and YOLO11n for seat occupancy.

Usage:  python3 train_seats.py /path/to/occupancy_preprocessed.zip
Run the same command again to resume after an interruption.
"""
import collections, csv, glob, os, sys, zipfile
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

EPOCHS = int(os.getenv("EPOCHS", 50))
IMGSZ = int(os.getenv("IMGSZ", 640))
BATCH = int(os.getenv("BATCH", 16))
FRACTION = float(os.getenv("FRACTION", 1.0))  # below 1.0 only for a quick trial
DUP_THRESHOLD = 0.85
MODELS = ["yolov8n", "yolo11n"]


def build_clean_split(root, work):
    """Drop train/valid images that are near-copies of test (or, for train, valid) images."""
    files = sorted(glob.glob(str(root / "*" / "images" / "*")))
    split = np.array([Path(f).parts[-3] for f in files])

    def vec(img):
        a = cv2.resize(img, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
        a -= a.mean()
        return a / (np.linalg.norm(a) + 1e-6)

    grey = [cv2.imread(f, cv2.IMREAD_GRAYSCALE) for f in files]
    a = np.stack([vec(g) for g in grey])
    b = np.stack([vec(cv2.flip(g, 1)) for g in grey])
    sim = np.maximum(a @ a.T, a @ b.T)

    test = split == "test"
    keep = {
        "train": (split == "train") & ~(sim[:, test | (split == "valid")] > DUP_THRESHOLD).any(1),
        "valid": (split == "valid") & ~(sim[:, test] > DUP_THRESHOLD).any(1),
        "test": test,
    }
    for name, mask in keep.items():
        chosen = [files[i] for i in np.where(mask)[0]]
        (work / f"{name}.txt").write_text("\n".join(chosen))
        print(f"{name}: {len(chosen)} images")

    yaml = work / "data.yaml"
    yaml.write_text(
        f"train: '{work / 'train.txt'}'\nval: '{work / 'valid.txt'}'\ntest: '{work / 'test.txt'}'\n"
        "names:\n  0: Empty Seat\n  1: Occupied Seat\n"
    )
    return yaml


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    work = Path.cwd() / "seat_work"
    data_dir = work / "data"
    if not data_dir.exists():
        with zipfile.ZipFile(sys.argv[1]) as z:
            z.extractall(data_dir)
    root = next(data_dir.rglob("data.yaml")).parent
    yaml = build_clean_split(root, work)

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print("Training on:", device)
    runs = work / "runs"
    rows = []
    for name in MODELS:
        run = runs / name
        last, done = run / "weights" / "last.pt", run / "done.flag"
        if not done.exists():
            if last.exists():
                YOLO(last).train(resume=True)
            else:
                YOLO(f"{name}.pt").train(
                    data=str(yaml), epochs=EPOCHS, imgsz=IMGSZ, batch=BATCH, device=device,
                    patience=10, save_period=1, seed=0, fraction=FRACTION,
                    project=str(runs), name=name, exist_ok=True,
                )
            done.touch()

        model = YOLO(run / "weights" / "best.pt")
        res = model.val(data=str(yaml), split="test", imgsz=IMGSZ, device=device,
                        project=str(runs), name=f"{name}_test", exist_ok=True)
        with open(run / "results.csv") as f:
            epochs_run = sum(1 for _ in csv.DictReader(f))
        ap50 = {res.names[c]: res.box.class_result(i)[2] for i, c in enumerate(res.box.ap_class_index)}
        rows.append([name, epochs_run, res.box.mp, res.box.mr, res.box.map50, res.box.map,
                     ap50.get("Empty Seat", 0), ap50.get("Occupied Seat", 0), res.speed["inference"]])

    head = ["Model", "Epochs", "Precision", "Recall", "mAP50", "mAP50-95",
            "Empty AP50", "Occupied AP50", "Inference ms"]
    lines = ["| " + " | ".join(head) + " |", "|" + " --- |" * len(head)]
    for r in rows:
        lines.append("| " + " | ".join([r[0], str(r[1])] + [f"{v:.3f}" for v in r[2:8]] + [f"{r[8]:.1f}"]) + " |")
    summary = f"Image size {IMGSZ}, batch {BATCH}, device {device}\n\n" + "\n".join(lines) + "\n"
    (work / "results_summary.md").write_text(summary)
    print(summary)


if __name__ == "__main__":
    main()
