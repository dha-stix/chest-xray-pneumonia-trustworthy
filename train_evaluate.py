"""
Step 2: a pneumonia classifier evaluated the way a clinician would care about.

  * Leakage removed: test images that are exact copies of train/val images are dropped.
  * Imbalance handled: positive-class weighting in the loss (train is 74% pneumonia).
  * No horizontal flips in augmentation: flipping a chest X-ray puts the heart on the wrong side.
  * Two operating points: the default 0.5 threshold, and a "screening" threshold picked on the
    VALIDATION set so that sensitivity >= 95% (missing pneumonia is worse than a false alarm).
  * Reported: sensitivity, specificity, AUC, confusion matrix -- not just accuracy.
  * Explainability: Grad-CAM heatmaps for right and wrong predictions.
  * Shortcut check: how well can a model do using ONLY global brightness/contrast?
  * Robustness: how does AUC fall when test images are blurred, noisy or low-contrast
    (i.e. a worse X-ray machine / acquisition)?

Run:  python train_evaluate.py   (≈10 min on an Apple M1 GPU)
"""
from pathlib import Path
import hashlib, time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix
from sklearn.linear_model import LogisticRegression
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parent
NPZ = ROOT / "data" / "pneumoniamnist_128.npz"
OUT = ROOT / "results"; OUT.mkdir(exist_ok=True)
DEVICE = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
EPOCHS, BATCH, LR = 15, 64, 1e-3
torch.manual_seed(0); np.random.seed(0)


# ------------------------------------------------------------------ data
def load():
    d = dict(np.load(NPZ))          # decompress each array once
    sets = {s: (d[f"{s}_images"].astype(np.float32) / 255, d[f"{s}_labels"].ravel().astype(np.float32))
            for s in ["train", "val", "test"]}
    seen = {hashlib.md5(im.tobytes()).hexdigest() for s in ["train", "val"] for im in d[f"{s}_images"]}
    keep = np.array([hashlib.md5(im.tobytes()).hexdigest() not in seen for im in d["test_images"]])
    print(f"Removed {(~keep).sum()} test images that also appear in train/val (leakage)")
    sets["test"] = (sets["test"][0][keep], sets["test"][1][keep])
    return sets


def make_model():
    m = torchvision.models.resnet18(weights=None, num_classes=1)      # trained from scratch
    m.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False)                      # X-rays are 1-channel
    return m


def augment(x):
    """Small rotations, shifts and zoom + brightness/contrast jitter. No left-right flip."""
    n = x.shape[0]
    ang = (torch.rand(n, device=x.device) - .5) * 2 * np.deg2rad(8)
    scale = 1 + (torch.rand(n, device=x.device) - .5) * 0.15
    tx, ty = [(torch.rand(n, device=x.device) - .5) * 0.12 for _ in range(2)]
    cos, sin = torch.cos(ang) / scale, torch.sin(ang) / scale
    theta = torch.stack([torch.stack([cos, -sin, tx], 1), torch.stack([sin, cos, ty], 1)], 1)
    x = F.grid_sample(x, F.affine_grid(theta, x.shape, align_corners=False), padding_mode="border", align_corners=False)
    gain = 1 + (torch.rand(n, 1, 1, 1, device=x.device) - .5) * 0.3
    bias = (torch.rand(n, 1, 1, 1, device=x.device) - .5) * 0.1
    return (x * gain + bias).clamp(0, 1)


@torch.no_grad()
def predict(model, x, batch=256):
    model.eval()
    return np.concatenate([torch.sigmoid(model(torch.from_numpy(x[i:i + batch, None]).to(DEVICE))).cpu().numpy().ravel()
                           for i in range(0, len(x), batch)])


def metrics(y, p, thr):
    tn, fp, fn, tp = confusion_matrix(y, p >= thr, labels=[0, 1]).ravel()
    return dict(threshold=round(float(thr), 3), AUC=roc_auc_score(y, p), sensitivity=tp / (tp + fn),
                specificity=tn / (tn + fp), accuracy=(tp + tn) / len(y), TP=tp, FN=fn, TN=tn, FP=fp)


# ------------------------------------------------------------------ train
def train(sets):
    xtr, ytr = sets["train"]; xva, yva = sets["val"]
    dl = DataLoader(TensorDataset(torch.from_numpy(xtr[:, None]), torch.from_numpy(ytr)), batch_size=BATCH, shuffle=True)
    model = make_model().to(DEVICE)
    pos_weight = torch.tensor([float((ytr == 0).sum() / (ytr == 1).sum())], dtype=torch.float32, device=DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=EPOCHS * len(dl))
    best, log = -1, []
    for ep in range(1, EPOCHS + 1):
        model.train(); t0 = time.time(); ls = []
        for x, y in dl:
            x, y = augment(x.to(DEVICE)), y.to(DEVICE)
            loss = F.binary_cross_entropy_with_logits(model(x).ravel(), y, pos_weight=pos_weight)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); ls.append(loss.item())
        auc = roc_auc_score(yva, predict(model, xva))
        log.append(dict(epoch=ep, loss=np.mean(ls), val_auc=auc))
        flag = ""
        if auc > best:
            best = auc; torch.save(model.state_dict(), OUT / "resnet18_best.pt"); flag = "  <- best"
        print(f"epoch {ep:2d} loss {np.mean(ls):.3f} val AUC {auc:.4f} ({time.time() - t0:.0f}s){flag}", flush=True)
    pd.DataFrame(log).to_csv(OUT / "training_log.csv", index=False)
    model.load_state_dict(torch.load(OUT / "resnet18_best.pt", map_location=DEVICE))
    return model


# ------------------------------------------------------------------ analyses
def shortcut_check(sets):
    """Train a tiny logistic regression on 3 global numbers only. If it scores well,
    the dataset contains non-medical cues a deep model could also exploit."""
    feats = lambda x: np.stack([x.mean((1, 2)), x.std((1, 2)), x[:, :8].mean((1, 2))], 1)
    lr = LogisticRegression(max_iter=1000).fit(feats(sets["train"][0]), sets["train"][1])
    return roc_auc_score(sets["test"][1], lr.predict_proba(feats(sets["test"][0]))[:, 1])


def degrade(x, kind, level):
    if kind == "blur":
        return np.stack([ndi.gaussian_filter(i, level) for i in x]) if level else x
    if kind == "noise":
        return np.clip(x + np.random.default_rng(0).normal(0, level, x.shape), 0, 1).astype(np.float32)
    if kind == "low contrast":
        return (0.5 + (x - 0.5) * (1 - level)).astype(np.float32)


def gradcam_figure(model, x, y, p, thr):
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.model_targets import BinaryClassifierOutputTarget
    pred = p >= thr
    groups = {"True positive": (y == 1) & pred, "True negative": (y == 0) & ~pred,
              "False positive": (y == 0) & pred, "False negative": (y == 1) & ~pred}
    model = model.to("cpu").eval()
    cam = GradCAM(model=model, target_layers=[model.layer4[-1]])
    fig, ax = plt.subplots(4, 4, figsize=(13, 13.5))
    rng = np.random.default_rng(3)
    for r, (name, m) in enumerate(groups.items()):
        idx = np.where(m)[0]
        pick = rng.choice(idx, min(4, len(idx)), replace=False) if len(idx) else []
        for c in range(4):
            a = ax[r, c]; a.axis("off")
            if c >= len(pick):
                continue
            i = pick[c]
            heat = cam(input_tensor=torch.from_numpy(x[i][None, None]), targets=[BinaryClassifierOutputTarget(1)])[0]
            a.imshow(x[i], cmap="gray"); a.imshow(heat, cmap="jet", alpha=0.35)
            a.set_title(f"{name}\np(pneumonia)={p[i]:.2f}", fontsize=10)
    plt.suptitle("Grad-CAM: where the model looks when it says 'pneumonia'", fontsize=14)
    plt.tight_layout(); plt.savefig(OUT / "gradcam.png", dpi=100); plt.close()
    model.to(DEVICE)


def main():
    sets = load()
    for s, (x, y) in sets.items():
        print(f"{s}: {len(y)} images, {100 * y.mean():.0f}% pneumonia")
    print(f"device={DEVICE}")
    model = train(sets)

    xva, yva = sets["val"]; xte, yte = sets["test"]
    pva, pte = predict(model, xva), predict(model, xte)
    fpr, tpr, thr = roc_curve(yva, pva)
    screen_thr = thr[np.argmax(tpr >= 0.95)]               # first threshold reaching 95% sensitivity on VAL
    res = pd.DataFrame([dict(operating_point="default (0.5)", **metrics(yte, pte, 0.5)),
                        dict(operating_point="screening (val sens>=95%)", **metrics(yte, pte, screen_thr))]).round(3)
    res.to_csv(OUT / "test_metrics.csv", index=False)
    print("\nTEST results:\n" + res.to_string(index=False))

    sc = shortcut_check(sets)
    print(f"\nShortcut check: logistic regression on brightness/contrast/border ONLY -> test AUC {sc:.3f}")

    rows = []
    for kind, levels in [("blur", [0, 0.5, 1, 1.5, 2]), ("noise", [0, 0.03, 0.06, 0.1, 0.15]),
                         ("low contrast", [0, 0.2, 0.4, 0.6, 0.8])]:
        for lv in levels:
            pd_ = predict(model, degrade(xte, kind, lv))
            rows.append(dict(degradation=kind, level=lv, AUC=roc_auc_score(yte, pd_),
                             sensitivity=((pd_ >= screen_thr) & (yte == 1)).sum() / (yte == 1).sum(),
                             specificity=((pd_ < screen_thr) & (yte == 0)).sum() / (yte == 0).sum()))
    rob = pd.DataFrame(rows).round(3); rob.to_csv(OUT / "robustness.csv", index=False)
    print("\nRobustness to image degradation:\n" + rob.to_string(index=False))

    # ---- figures
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(1, 3, figsize=(18, 5))
    f, t, _ = roc_curve(yte, pte)
    ax[0].plot(f, t, lw=2, label=f"ResNet-18 (AUC {roc_auc_score(yte, pte):.3f})")
    ax[0].plot([0, 1], [0, 1], "k--", lw=1); ax[0].set(xlabel="1 - specificity", ylabel="sensitivity", title="ROC curve (test)")
    for name, th, mk in [("0.5", 0.5, "o"), ("screening", screen_thr, "s")]:
        m = metrics(yte, pte, th); ax[0].plot(1 - m["specificity"], m["sensitivity"], mk, ms=10, label=f"threshold {name}")
    ax[0].legend(loc="lower right")
    cm = confusion_matrix(yte, pte >= screen_thr)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax[1], cbar=False,
                xticklabels=["pred NORMAL", "pred PNEUMONIA"], yticklabels=["NORMAL", "PNEUMONIA"])
    ax[1].set_title(f"Confusion matrix, screening threshold {screen_thr:.2f}")
    sns.lineplot(data=rob, x=rob.groupby("degradation").cumcount(), y="AUC", hue="degradation", marker="o", ax=ax[2])
    ax[2].set(xlabel="degradation strength (0 = original)", title="Robustness: AUC vs image quality")
    plt.tight_layout(); plt.savefig(OUT / "evaluation.png", dpi=110); plt.close()

    examples = [("blur", 2), ("noise", 0.1), ("low contrast", 0.6)]
    fig, ax = plt.subplots(1, 4, figsize=(14, 4))
    ax[0].imshow(xte[0], cmap="gray", vmin=0, vmax=1); ax[0].set_title("original")
    for a, (k, lv) in zip(ax[1:], examples):
        a.imshow(degrade(xte[:1], k, lv)[0], cmap="gray", vmin=0, vmax=1); a.set_title(f"{k} ({lv})")
    for a in ax: a.axis("off")
    plt.tight_layout(); plt.savefig(OUT / "degradation_examples.png", dpi=100); plt.close()

    gradcam_figure(model, xte, yte, pte, screen_thr)
    print("Figures written to", OUT)


if __name__ == "__main__":
    main()
