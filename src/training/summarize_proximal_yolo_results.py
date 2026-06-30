from pathlib import Path
import pandas as pd


ROOT_CANDIDATES = [
    Path("runs/segment/runs/segment/outputs/training_proximal"),
    Path("runs/segment/outputs/training_proximal"),
]

OUT_CSV = Path("runs/segment/proximal_model_comparison.csv")


def find_root() -> Path:
    for root in ROOT_CANDIDATES:
        if root.exists():
            return root
    raise FileNotFoundError("No training_proximal directory found.")


def metric_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    normalized = {c.strip(): c for c in df.columns}
    for candidate in candidates:
        if candidate in normalized:
            return normalized[candidate]
    return None


def summarize_run(run_dir: Path) -> dict | None:
    results_csv = run_dir / "results.csv"
    best_pt = run_dir / "weights" / "best.pt"

    if not results_csv.exists() or not best_pt.exists():
        return None

    df = pd.read_csv(results_csv)
    df.columns = [c.strip() for c in df.columns]

    mask_map50_col = metric_column(df, ["metrics/mAP50(M)", "metrics/mAP50_mask"])
    mask_map5095_col = metric_column(df, ["metrics/mAP50-95(M)", "metrics/mAP50-95_mask"])
    box_map50_col = metric_column(df, ["metrics/mAP50(B)", "metrics/mAP50_box"])
    box_map5095_col = metric_column(df, ["metrics/mAP50-95(B)", "metrics/mAP50-95_box"])

    if mask_map50_col is None:
        raise ValueError(f"Could not find mask mAP50 column in {results_csv}. Columns: {list(df.columns)}")

    best_idx = df[mask_map50_col].idxmax()
    best_row = df.loc[best_idx]

    return {
        "model": run_dir.name,
        "best_epoch": int(best_idx + 1),
        "box_mAP50": float(best_row[box_map50_col]) if box_map50_col else None,
        "box_mAP50_95": float(best_row[box_map5095_col]) if box_map5095_col else None,
        "mask_mAP50": float(best_row[mask_map50_col]),
        "mask_mAP50_95": float(best_row[mask_map5095_col]) if mask_map5095_col else None,
        "best_pt": str(best_pt),
    }


def main() -> None:
    root = find_root()
    rows = []

    for run_dir in sorted(root.iterdir()):
        if not run_dir.is_dir():
            continue
        if run_dir.name.startswith("smoke_"):
            continue

        row = summarize_run(run_dir)
        if row:
            rows.append(row)

    if not rows:
        print("No completed proximal model runs found.")
        return

    df = pd.DataFrame(rows).sort_values("mask_mAP50", ascending=False)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)

    print(df.to_string(index=False))
    print(f"\nSaved: {OUT_CSV}")


if __name__ == "__main__":
    main()
