# A Pneumonia Classifier You Can (Partly) Trust

A chest X-ray pneumonia classifier where the focus isn't a high accuracy number, but **checking whether that number can be believed**: a data audit, clinically meaningful metrics, explainability, a shortcut test, and robustness to image quality.

**Skills shown:** exploratory data analysis and data cleaning on images, CNN training in PyTorch, handling class imbalance, ROC/AUC, sensitivity/specificity and threshold choice, Grad-CAM, robustness testing.

![evaluation](results/evaluation.png)

## Data
PneumoniaMNIST (MedMNIST+, 128×128): 5,856 paediatric chest X-rays from Kermany et al. (2018), with the official train/val/test split.

## Step 1: Data audit before training (`data_audit.py`)
| Question | Finding | Consequence |
|---|---|---|
| Class balance? | Train is **74% pneumonia**; test is 62% | Always guessing "pneumonia" gives 74% accuracy, so I use **sensitivity, specificity and AUC** instead |
| Duplicates? | 56 images sit in duplicate groups; 8 groups cross **train ↔ val** (none involve test) | The validation score is slightly optimistic; the test score is clean |
| Non-medical differences between classes? | Normal X-rays have clearly **higher contrast** (0.19 vs 0.14 pixel std) and slightly lower brightness | A model could "cheat" by using contrast instead of lung findings. Tested in step 4. |

![audit](results/audit_distributions.png)

## Step 2: Model
ResNet-18 adapted to 1-channel images and trained **from scratch** (15 epochs, about 7 minutes on an Apple M1).
- **Class-weighted loss** to handle the imbalance.
- **Augmentation:** small rotations, shifts, zoom, brightness/contrast. Deliberately **no left-right flips**, because a flipped chest X-ray puts the heart on the wrong side.
- **Two decision thresholds:** the default 0.5, and a **screening threshold** chosen on the *validation* set to keep sensitivity ≥ 95%. For a screening tool, missing pneumonia is worse than a false alarm.

## Step 3: Results (test set, 624 images)
| Threshold | AUC | Sensitivity | Specificity | Missed pneumonia (FN) | False alarms (FP) |
|---|---|---|---|---|---|
| 0.5 | 0.987 | 0.992 | 0.876 | 3 | 29 |
| Screening (0.73, set on val) | 0.987 | 0.982 | 0.893 | 7 | 25 |

Validation AUC was 0.999 but test AUC is 0.987. The test set was held out separately by the dataset authors, while validation was carved out of the training pool (and shares 8 duplicate groups with it). The class mix differs too. This is a small reminder that validation scores flatter a model.

## Step 4: Can the numbers be trusted?
**Shortcut check.** A logistic regression that sees **only three numbers per image** (mean brightness, contrast, top-border brightness) reaches **test AUC 0.83**. So most of the separation can be achieved without looking at the lungs at all. That doesn't prove the CNN cheats, but the cue is there to be exploited.

**Robustness to image quality** (mimicking a worse X-ray machine or exposure):

| Degradation | AUC | Sensitivity | Specificity |
|---|---|---|---|
| none | 0.987 | 0.98 | 0.89 |
| blur σ=2 px | 0.983 | 1.00 | 0.68 |
| noise σ=0.06 | 0.902 | 0.95 | 0.68 |
| noise σ=0.15 | 0.794 | 0.97 | 0.24 |
| contrast −60% | 0.975 | 1.00 | **0.10** |
| contrast −80% | 0.949 | 1.00 | **0.00** |

The key observation: when contrast drops, the model calls **almost every** image pneumonia (specificity → 0), while AUC barely moves. That's exactly what you'd expect if the model had partly learned *"low contrast = pneumonia"*, the shortcut found in the audit. Ranking stays OK, but the fixed threshold becomes useless. In practice, a hospital with a different X-ray machine would need to recalibrate.

![degradation](results/degradation_examples.png)

**Grad-CAM (where the model looks).** In true positives the heat usually sits on the lower lung fields. But in several cases it lands on image corners, the shoulder or the diaphragm edge, and one missed case has ECG electrodes on the chest. Grad-CAM at this resolution is coarse (a 4×4 feature map), so it's a hint to investigate, not proof.

![gradcam](results/gradcam.png)

## What I learned
1. **High accuracy is the start of the analysis, not the end.** AUC 0.987 looks excellent, but a three-number model already gets 0.83.
2. **Acquisition matters.** Noise and contrast changes, which are physical properties of how the image was captured, broke the decision threshold even when AUC looked fine.
3. **Choose the threshold for the clinical use case**, on validation data, and report sensitivity and specificity.

## Next steps
- Normalise contrast (e.g. histogram equalisation / CLAHE) before training, and re-test the shortcut
- Train with noise and contrast augmentation, then re-run the robustness test
- Test on an external dataset from another hospital (true generalisation)
- Compare with ImageNet-pretrained weights (transfer learning)

## Run it
Needs Python 3.12. Tested on macOS (Apple M1); uses an Apple or NVIDIA GPU automatically if present, otherwise the CPU.
```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python download_data.py            # public data into data/ (checksummed, resumable)
python data_audit.py         # seconds
python train_evaluate.py     # ~9 min on an Apple M1 GPU
```
Re-running on the same machine reproduces the numbers above exactly.

---
*A learning project, not a diagnostic tool.*
