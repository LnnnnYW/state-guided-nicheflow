from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


DEFAULT_METRICS = [
    "train/loss_epoch",
    "train/flow_loss_epoch",
    "train/regime_kl_epoch",
    "val/nn_class/f1",
    "val/psd/mean",
    "val/spd/mean",
    "val/x/mse",
    "val/pos/mse",
    "test/nn_class/f1",
    "test/psd/mean",
    "test/spd/mean",
]


def find_metrics_csv(run_dir: Path, metrics_csv: str | None) -> Path:
    if metrics_csv is not None:
        path = Path(metrics_csv)
        if not path.exists():
            raise FileNotFoundError(f"Metrics CSV does not exist: {path}")
        return path

    matches = sorted(run_dir.glob("csv/version_*/metrics.csv"))
    if not matches:
        raise FileNotFoundError(
            f"No CSVLogger metrics file found under {run_dir / 'csv'}. "
            "Run training with logger=csv first."
        )
    return matches[-1]


def compact_metric_frame(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    if metric not in df.columns:
        return pd.DataFrame()

    cols = ["step", metric]
    if "epoch" in df.columns:
        cols.insert(1, "epoch")

    out = df.loc[df[metric].notna(), cols].copy()
    return out


def plot_metrics(df: pd.DataFrame, metrics: list[str], output_path: Path) -> None:
    available = [metric for metric in metrics if metric in df.columns and df[metric].notna().any()]
    if not available:
        raise ValueError("None of the requested metrics exist in the CSV file.")

    ncols = 2
    nrows = (len(available) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(12, 3.4 * nrows), constrained_layout=True)
    axes = axes.reshape(-1)

    for ax, metric in zip(axes, available):
        metric_df = compact_metric_frame(df, metric)
        ax.plot(metric_df["step"], metric_df[metric], marker="o", linewidth=1.6, markersize=3)
        if len(metric_df) == 1:
            step = metric_df["step"].iloc[0]
            value = metric_df[metric].iloc[0]
            ax.annotate(
                f"{value:.4g}",
                xy=(step, value),
                xytext=(6, 6),
                textcoords="offset points",
                fontsize=9,
            )
        ax.set_title(metric)
        ax.set_xlabel("step")
        ax.grid(alpha=0.25)

    for ax in axes[len(available):]:
        ax.axis("off")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def plot_summary_bars(df: pd.DataFrame, metrics: list[str], output_path: Path) -> None:
    rows = []
    for metric in metrics:
        metric_df = compact_metric_frame(df, metric)
        if metric_df.empty:
            continue
        rows.append((metric, metric_df[metric].iloc[-1]))

    if not rows:
        return

    labels, values = zip(*rows, strict=False)
    fig_height = max(4.0, 0.35 * len(labels))
    fig, ax = plt.subplots(figsize=(10, fig_height), constrained_layout=True)
    y = range(len(labels))
    ax.barh(y, values, color="#4c78a8", alpha=0.85)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_title("Last recorded metric values")
    ax.grid(axis="x", alpha=0.25)

    for idx, value in enumerate(values):
        ax.text(value, idx, f" {value:.4g}", va="center", fontsize=9)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def write_summary(df: pd.DataFrame, metrics: list[str], output_path: Path) -> None:
    rows = []
    for metric in metrics:
        metric_df = compact_metric_frame(df, metric)
        if metric_df.empty:
            continue

        last = metric_df.iloc[-1]
        best_idx = metric_df[metric].idxmax() if "f1" in metric or "accuracy" in metric else metric_df[metric].idxmin()
        best = metric_df.loc[best_idx]
        rows.append(
            {
                "metric": metric,
                "last_step": last["step"],
                "last_value": last[metric],
                "best_step": best["step"],
                "best_value": best[metric],
            }
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_path, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot CSVLogger metrics for NicheFlow runs.")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--metrics-csv", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--metrics", nargs="*", default=DEFAULT_METRICS)
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    metrics_csv = find_metrics_csv(run_dir=run_dir, metrics_csv=args.metrics_csv)
    output_dir = Path(args.output_dir) if args.output_dir else run_dir / "figures" / "metrics"

    df = pd.read_csv(metrics_csv)
    plot_path = output_dir / "metrics.png"
    bar_path = output_dir / "metric_summary_bars.png"
    summary_path = output_dir / "metric_summary.csv"

    plot_metrics(df=df, metrics=args.metrics, output_path=plot_path)
    plot_summary_bars(df=df, metrics=args.metrics, output_path=bar_path)
    write_summary(df=df, metrics=args.metrics, output_path=summary_path)

    print(f"Read {metrics_csv}")
    print(f"Wrote {plot_path}")
    print(f"Wrote {bar_path}")
    print(f"Wrote {summary_path}")


if __name__ == "__main__":
    main()
