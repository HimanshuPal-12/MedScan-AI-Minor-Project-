import pandas as pd

CSV_PATH = r"C:\Minor Dataset\New Training\MC_results_DR_binary.csv"

df = pd.read_csv(CSV_PATH)

# Normal accuracy (before rejection)
accuracy = (df["Label"] == df["Prediction"]).mean()

print("MC Dropout Accuracy:", accuracy * 100)

THRESHOLD = 0.02

# accepted samples
selected = df[df["Uncertainty"] <= THRESHOLD]

coverage = len(selected) / len(df)
selective_acc = (selected["Label"] == selected["Prediction"]).mean()

print("Coverage:", coverage)
print("Selective Accuracy:", selective_acc * 100)

baseline_acc = (df["Label"] == df["Prediction"]).mean()
print("Baseline Accuracy:", baseline_acc * 100)