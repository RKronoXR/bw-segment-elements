from pathlib import Path
import pandas as pd


BASE = Path("runs/segment/outputs/training")

rows = []

for results_file in sorted(BASE.glob("*/results.csv")):
    model_name = results_file.parent.name
    df = pd.read_csv(results_file)
    df.columns = [c.strip() for c in df.columns]

    best_row = df.loc[df["metrics/mAP50(M)"].idxmax()]

    rows.append({
        "model": model_name,
        "best_epoch": int(best_row["epoch"]),
        "box_mAP50": float(best_row["metrics/mAP50(B)"]),
        "box_mAP50_95": float(best_row["metrics/mAP50-95(B)"]),
        "mask_mAP50": float(best_row["metrics/mAP50(M)"]),
        "mask_mAP50_95": float(best_row["metrics/mAP50-95(M)"]),
        "best_pt": str(results_file.parent / "weights" / "best.pt"),
    })

summary = pd.DataFrame(rows)
summary = summary.sort_values("mask_mAP50", ascending=False)

out = BASE / "model_comparison.csv"
summary.to_csv(out, index=False)

print(summary.to_string(index=False))
print(f"\nSaved: {out}")
