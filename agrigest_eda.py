"""Descriptive pre/post figures, without changing or reconstructing SMOTE data."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from agrigest_config import DATA, TARGET, FEATURES, ensure_output

LABELS = ["Household size", "Age of head", "Education years", "Adult crop workers",
          "Cooperative", "Savings group", "Land ownership", "Cotton", "Crop diversity",
          "Log assets", "Log income", "Log road distance"]

def main():
    out = ensure_output()
    raw = pd.read_csv(out / "agrigest_historical_extract.csv")
    synthetic = pd.read_csv(DATA / "agrigest_benin_1998_smote.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, data, title in zip(axes, [raw, synthetic], ["297 historical households", "570 augmented records"]):
        counts = data[TARGET].value_counts().reindex([0,1], fill_value=0)
        ax.bar(["Non-receipt", "Receipt"], counts)
        for i,n in enumerate(counts):ax.text(i, n+3, str(n), ha="center")
        ax.set_title(title); ax.set_ylabel("Records")
    fig.suptitle("SMOTE balances counts; it does not add independent households")
    fig.tight_layout(); fig.savefig(out / "agrigest_class_balance_pre_post.png", dpi=180); plt.close(fig)
    numeric = [FEATURES[i] for i in [0,1,2,3,8,9,10,11]]
    for data, tag in [(raw, "historical"), (synthetic, "augmented")]:
        fig, axes = plt.subplots(4, 2, figsize=(10, 12))
        for col,ax in zip(numeric, axes.ravel()):
            vals = data[col].dropna(); ax.hist(vals, bins=20, alpha=.75)
            ax.axvline(vals.mean(), color="red", linestyle="--", label="Mean")
            ax.axvline(vals.median(), color="green", linestyle=":", label="Median")
            ax.set_title(LABELS[FEATURES.index(col)]); ax.legend(fontsize=7)
        fig.suptitle(f"Predictor distributions in the {tag} sample")
        fig.tight_layout(); fig.savefig(out / f"agrigest_distributions_{tag}.png", dpi=150); plt.close(fig)
        corr = data[FEATURES+[TARGET]].corr()
        corr.to_csv(out / f"agrigest_correlations_{tag}.csv")
        names = LABELS+["Receipt"]
        fig, ax = plt.subplots(figsize=(11, 9))
        image = ax.imshow(corr, vmin=-1, vmax=1, cmap="coolwarm")
        ax.set_xticks(range(len(names)), names, rotation=60, ha="right", fontsize=8)
        ax.set_yticks(range(len(names)), names, fontsize=8)
        for i in range(len(names)):
            for j in range(len(names)):ax.text(j,i,f"{corr.iloc[i,j]:.2f}",ha="center",va="center",fontsize=6)
        ax.set_title(f"{tag.capitalize()} correlations are descriptive, not causal effects")
        fig.colorbar(image, ax=ax); fig.tight_layout()
        fig.savefig(out / f"agrigest_correlation_matrix_{tag}.png", dpi=160); plt.close(fig)
    print("EDA figures and correlation tables exported; no data augmentation performed.")

if __name__ == "__main__":
    main()
