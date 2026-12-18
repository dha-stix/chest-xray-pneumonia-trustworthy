"""
Step 1: audit the data BEFORE training (most tutorials skip this).

Questions:
  1. Are the classes balanced?                       -> affects which metrics are honest
  2. Are there duplicate images (and do any cross train/test)? -> leakage = fake-good scores
  3. Do NORMAL and PNEUMONIA images differ in brightness/contrast/borders in ways that
     have nothing to do with the disease?            -> possible "shortcuts" a model could cheat with

Dataset: PneumoniaMNIST (MedMNIST+, 128x128), from the Kermany et al. paediatric chest X-ray set.
Run:  python data_audit.py
"""
from pathlib import Path
import hashlib

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parent
NPZ = ROOT / "data" / "pneumoniamnist_128.npz"
OUT = ROOT / "results"; OUT.mkdir(exist_ok=True)
CLASSES = ["NORMAL", "PNEUMONIA"]


def load_all() -> tuple[np.ndarray, pd.DataFrame]:
    d = np.load(NPZ)
    imgs, rows = [], []
    for split in ["train", "val", "test"]:
        x, y = d[f"{split}_images"], d[f"{split}_labels"].ravel()
        imgs.append(x)
        rows += [dict(split=split, label=CLASSES[v]) for v in y]
    return np.concatenate(imgs), pd.DataFrame(rows)


def main():
    imgs, df = load_all()
    f = imgs.astype(np.float32) / 255
    df["brightness"] = f.mean((1, 2))
    df["contrast"] = f.std((1, 2))
    df["border_brightness"] = np.concatenate([f[:, :8].reshape(len(f), -1), f[:, -8:].reshape(len(f), -1),
                                              f[:, :, :8].reshape(len(f), -1), f[:, :, -8:].reshape(len(f), -1)], 1).mean(1)
    df["exact_hash"] = [hashlib.md5(im.tobytes()).hexdigest() for im in imgs]
    # near-duplicate hash: shrink to 16x16, binarise around the median ("average hash")
    small = f.reshape(len(f), 16, 8, 16, 8).mean((2, 4))
    df["ahash"] = [hashlib.md5((s > np.median(s)).tobytes()).hexdigest() for s in small]

    report = []
    # 1. balance
    bal = pd.crosstab(df.split, df.label, margins=True)
    report.append("## 1. Class balance\n" + bal.to_string())
    pct = 100 * (df[df.split == "train"].label == "PNEUMONIA").mean()
    report.append(f"Train is {pct:.0f}% PNEUMONIA -> a model that always says 'pneumonia' gets {pct:.0f}% accuracy. "
                  "Accuracy alone is misleading; use sensitivity, specificity and AUC.")

    # 2. duplicates
    for col, name in [("exact_hash", "exact "), ("ahash", "near-")]:
        g = df.groupby(col)
        dup_groups = g.filter(lambda x: len(x) > 1)
        cross = g.filter(lambda x: x.split.nunique() > 1)
        conflict = g.filter(lambda x: x.label.nunique() > 1)
        report.append(f"## 2. {name}duplicates (exact = identical pixels; near- = same 16x16 average hash)\n"
                      f"images in a duplicate group: {len(dup_groups)} | groups spanning >1 split: "
                      f"{cross[col].nunique()} | groups with conflicting labels: {conflict[col].nunique()}")
    df.to_csv(OUT / "audit_per_image.csv", index=False)

    # 3. non-disease differences between classes
    stats = df.groupby("label")[["brightness", "contrast", "border_brightness"]].agg(["mean", "std"]).round(3)
    report.append("## 3. Image statistics by class (possible shortcuts)\n" + stats.to_string())

    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(1, 4, figsize=(22, 4.5))
    sns.countplot(data=df, x="split", hue="label", ax=ax[0]); ax[0].set_title("Class balance per split")
    for a, col in zip(ax[1:], ["brightness", "contrast", "border_brightness"]):
        sns.kdeplot(data=df, x=col, hue="label", common_norm=False, fill=True, ax=a)
        a.set_title(f"{col.replace('_', ' ')} by class")
    plt.tight_layout(); plt.savefig(OUT / "audit_distributions.png", dpi=110); plt.close()

    fig, ax = plt.subplots(2, 6, figsize=(18, 6.5))
    rng = np.random.default_rng(1)
    for r, c in enumerate(CLASSES):
        for j, i in enumerate(rng.choice(np.where((df.label == c) & (df.split == "train"))[0], 6, replace=False)):
            ax[r, j].imshow(imgs[i], cmap="gray"); ax[r, j].axis("off"); ax[r, j].set_title(c, fontsize=10)
    plt.tight_layout(); plt.savefig(OUT / "audit_examples.png", dpi=100); plt.close()

    text = "\n\n".join(report)
    (OUT / "audit_report.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
