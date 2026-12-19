import json
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from .config import OUTPUT_DIR, TARGET
from .preprocessing import load_dataset, clean_dataframe, dataset_report


def run_eda(data_path):
    raw = load_dataset(data_path)
    report = dataset_report(raw, TARGET)
    df = clean_dataframe(raw, TARGET)
    with open(OUTPUT_DIR / "dataset_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)

    plt.figure(figsize=(11,6))
    order=df[TARGET].value_counts().index
    sns.countplot(data=df, x=TARGET, order=order)
    plt.xticks(rotation=35, ha="right"); plt.tight_layout()
    plt.savefig(OUTPUT_DIR/"attack_distribution.png", dpi=160); plt.close()

    missing=raw.isna().sum(); missing=missing[missing>0].sort_values(ascending=False)
    if len(missing):
        plt.figure(figsize=(11,5)); sns.barplot(x=missing.index,y=missing.values)
        plt.xticks(rotation=55,ha="right"); plt.ylabel("Missing values"); plt.tight_layout()
        plt.savefig(OUTPUT_DIR/"missing_values.png",dpi=160); plt.close()

    numeric=df.drop(columns=[TARGET]).select_dtypes(include="number")
    top=numeric.var(numeric_only=True).sort_values(ascending=False).head(20).index
    plt.figure(figsize=(14,11)); sns.heatmap(numeric[top].corr(),cmap="coolwarm",center=0)
    plt.tight_layout(); plt.savefig(OUTPUT_DIR/"correlation_heatmap_top20.png",dpi=160); plt.close()
    print(report)

if __name__ == "__main__":
    from .config import DATA_PATH
    run_eda(DATA_PATH)
