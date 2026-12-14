import pandas as pd
import numpy as np

df = pd.read_csv(r"C:\Minor Dataset\Training\MC_results_DR.csv")

print("=" * 65)
print("DR - THRESHOLD ADJUSTMENT ANALYSIS")
print("=" * 65)
print("Total samples:", len(df))
print("Uncertainty range: [{:.6f}, {:.6f}]".format(df["Uncertainty"].min(), df["Uncertainty"].max()))
print("Uncertainty mean: {:.6f}".format(df["Uncertainty"].mean()))
print("Uncertainty median: {:.6f}".format(df["Uncertainty"].median()))
print()

baseline_acc = (df["Label"] == df["Prediction"]).mean()
print("Baseline Accuracy (no rejection): {:.2f}%".format(baseline_acc * 100))
print()

thresholds = [0.0005, 0.0008, 0.001, 0.0012, 0.0015, 0.0018, 0.002, 0.0025, 0.003, 0.004, 0.005, 0.006, 0.008, 0.01, 0.02]

header = "{:<12} {:<10} {:<10} {:<12} {:<12} {:<12}".format("Threshold", "Accepted", "Rejected", "Coverage", "Sel. Acc", "Improvement")
print(header)
print("-" * 65)

best_thresh = None
best_improvement = -999

for t in thresholds:
    selected = df[df["Uncertainty"] <= t]
    rejected = len(df) - len(selected)
    coverage = len(selected) / len(df)

    if len(selected) > 0:
        sel_acc = (selected["Label"] == selected["Prediction"]).mean()
        improvement = (sel_acc - baseline_acc) * 100
    else:
        sel_acc = 0
        improvement = 0

    if improvement > best_improvement and coverage > 0.1:
        best_improvement = improvement
        best_thresh = t

    print("{:<12.4f} {:<10} {:<10} {:<12.2%} {:<12.2f} {:+.2f}%".format(
        t, len(selected), rejected, coverage, sel_acc * 100, improvement
    ))

print()
print("=" * 65)
print("BEST THRESHOLD:", best_thresh)
print("=" * 65)

selected = df[df["Uncertainty"] <= best_thresh]
coverage = len(selected) / len(df)
sel_acc = (selected["Label"] == selected["Prediction"]).mean()

print("MC Dropout Accuracy : {:.2f}%".format(baseline_acc * 100))
print("Coverage            : {:.2%} ({}/{})".format(coverage, len(selected), len(df)))
print("Selective Accuracy  : {:.2f}%".format(sel_acc * 100))
print("Baseline Accuracy   : {:.2f}%".format(baseline_acc * 100))
print("Improvement         : {:+.2f}%".format((sel_acc - baseline_acc) * 100))
print("Samples Rejected    : {} (referred to expert)".format(len(df) - len(selected)))
