from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

sys.path.append(str(Path(__file__).resolve().parents[1]))

from nicheflow.preprocessing import load_h5ad_dataset_dataclass


def move_batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {
        key: value.to(device) if isinstance(value, torch.Tensor) else value
        for key, value in batch.items()
    }


def resolve_checkpoint(run_dir: Path, ckpt_path: str | None) -> Path:
    if ckpt_path is not None:
        path = Path(ckpt_path)
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint does not exist: {path}")
        return path

    checkpoint_dir = run_dir / "checkpoints"
    candidates = [
        checkpoint_dir / "last.ckpt",
        *sorted(checkpoint_dir.glob("*.ckpt")),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate

    raise FileNotFoundError(
        f"No checkpoint found in {checkpoint_dir}. Finish a training run first, "
        "or pass --ckpt-path explicitly."
    )


def load_run_config(run_dir: Path) -> DictConfig:
    config_path = run_dir / ".hydra" / "config.yaml"
    if not config_path.exists():
        raise FileNotFoundError(f"Could not find Hydra config: {config_path}")

    OmegaConf.register_new_resolver("add", lambda x, y: x + y, replace=True)
    cfg = OmegaConf.load(config_path)

    # The saved training config contains Hydra runtime interpolations such as
    # ${hydra:runtime.output_dir}. This script runs outside Hydra, so provide
    # concrete values for the fields we need before resolving model/data config.
    cfg.paths.output_dir = str(run_dir)
    cfg.paths.work_dir = str(Path.cwd())

    OmegaConf.resolve(cfg.data)
    OmegaConf.resolve(cfg.model)

    return cfg


def infer_timepoint(batch: dict[str, Any]) -> int:
    t2_ohe = batch["t2_ohe"]
    return int(t2_ohe[0, 0].argmax().item())


def get_palette(n_classes: int) -> np.ndarray:
    names = ["tab20", "tab20b", "tab20c"]
    colors = []
    for name in names:
        cmap = plt.get_cmap(name)
        colors.extend(cmap(np.linspace(0, 1, cmap.N)))
    colors = np.array(colors)
    if n_classes <= len(colors):
        return colors[:n_classes]

    repeats = int(np.ceil(n_classes / len(colors)))
    return np.tile(colors, (repeats, 1))[:n_classes]


def scatter_cell_types(
    ax: plt.Axes,
    pos: torch.Tensor,
    cell_types: torch.Tensor,
    palette: np.ndarray,
    title: str,
    size: float,
    alpha: float = 0.85,
) -> None:
    pos_np = pos.detach().cpu().numpy()
    ct_np = cell_types.detach().cpu().numpy().astype(int)
    colors = palette[ct_np]

    ax.scatter(
        pos_np[:, 0],
        pos_np[:, 1],
        s=size,
        c=colors,
        alpha=alpha,
        linewidths=0,
    )
    ax.set_title(title)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])


def scatter_positions(
    ax: plt.Axes,
    pos_true: torch.Tensor,
    pos_pred: torch.Tensor,
    title: str,
    true_size: float,
    pred_size: float,
) -> None:
    true_np = pos_true.detach().cpu().numpy()
    pred_np = pos_pred.detach().cpu().numpy()

    ax.scatter(
        true_np[:, 0],
        true_np[:, 1],
        s=true_size,
        c="#2f2f2f",
        alpha=0.2,
        linewidths=0,
        label="true",
    )
    ax.scatter(
        pred_np[:, 0],
        pred_np[:, 1],
        s=pred_size,
        c="#d62728",
        alpha=0.45,
        linewidths=0,
        label="prediction",
    )
    ax.set_title(title)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(frameon=False, loc="best")


def nearest_true_cell_types(
    pos_pred: torch.Tensor,
    pos_true: torch.Tensor,
    ct_true: torch.Tensor,
    chunk_size: int = 2048,
) -> torch.Tensor:
    nearest_ct: list[torch.Tensor] = []
    for start in range(0, pos_pred.size(0), chunk_size):
        end = start + chunk_size
        dist = torch.cdist(pos_pred[start:end], pos_true)
        idx = torch.argmin(dist, dim=-1)
        nearest_ct.append(ct_true[idx])
    return torch.cat(nearest_ct, dim=0)


def scatter_type_agreement(
    ax: plt.Axes,
    pos_pred: torch.Tensor,
    is_correct: torch.Tensor,
    title: str,
    size: float,
) -> None:
    pos_np = pos_pred.detach().cpu().numpy()
    correct_np = is_correct.detach().cpu().numpy().astype(bool)

    ax.scatter(
        pos_np[~correct_np, 0],
        pos_np[~correct_np, 1],
        s=size,
        c="#d62728",
        alpha=0.45,
        linewidths=0,
        label="wrong type",
    )
    ax.scatter(
        pos_np[correct_np, 0],
        pos_np[correct_np, 1],
        s=size,
        c="#2ca02c",
        alpha=0.65,
        linewidths=0,
        label="correct type",
    )
    ax.set_title(title)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(frameon=False, loc="best")


def plot_prediction(
    pos_true: torch.Tensor,
    ct_true: torch.Tensor,
    pos_pred: torch.Tensor,
    ct_pred: torch.Tensor,
    palette: np.ndarray,
    output_path: Path,
    title: str,
    class_names: list[str],
    true_size: float,
    pred_size: float,
    overlay_true_size: float,
    overlay_pred_size: float,
) -> None:
    nn_ct_true = nearest_true_cell_types(
        pos_pred=pos_pred,
        pos_true=pos_true,
        ct_true=ct_true,
    )
    is_correct = ct_pred == nn_ct_true
    nn_type_accuracy = is_correct.float().mean().item()

    fig, axes = plt.subplots(2, 2, figsize=(12, 11), constrained_layout=True)
    axes = axes.reshape(-1)

    scatter_cell_types(
        ax=axes[0],
        pos=pos_true,
        cell_types=ct_true,
        palette=palette,
        title="True target cell types",
        size=true_size,
        alpha=0.75,
    )
    scatter_cell_types(
        ax=axes[1],
        pos=pos_pred,
        cell_types=ct_pred,
        palette=palette,
        title="Predicted target cell types",
        size=pred_size,
        alpha=0.8,
    )
    scatter_positions(
        ax=axes[2],
        pos_true=pos_true,
        pos_pred=pos_pred,
        title="True vs predicted positions",
        true_size=overlay_true_size,
        pred_size=overlay_pred_size,
    )
    scatter_type_agreement(
        ax=axes[3],
        pos_pred=pos_pred,
        is_correct=is_correct,
        title=f"NN cell-type agreement: {nn_type_accuracy:.3f}",
        size=pred_size,
    )

    fig.suptitle(title)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220)
    plt.close(fig)

    summary_path = output_path.with_name(output_path.stem + "_summary.txt")
    summary_path.write_text(
        "\n".join(
            [
                f"nearest_neighbor_type_accuracy={nn_type_accuracy:.6f}",
                f"n_true_cells={pos_true.size(0)}",
                f"n_pred_cells={pos_pred.size(0)}",
            ]
        )
        + "\n"
    )

    legend_path = output_path.with_name(output_path.stem + "_legend.png")
    write_legend(
        ct_true=ct_true,
        ct_pred=ct_pred,
        palette=palette,
        class_names=class_names,
        output_path=legend_path,
    )


def write_legend(
    ct_true: torch.Tensor,
    ct_pred: torch.Tensor,
    palette: np.ndarray,
    class_names: list[str],
    output_path: Path,
) -> None:
    used = sorted(set(ct_true.detach().cpu().numpy().astype(int)).union(
        set(ct_pred.detach().cpu().numpy().astype(int))
    ))

    fig_height = max(3.0, 0.22 * len(used))
    fig, ax = plt.subplots(figsize=(4.5, fig_height), constrained_layout=True)
    ax.axis("off")

    for row, class_idx in enumerate(used):
        y = len(used) - row
        ax.scatter([0], [y], s=60, c=[palette[class_idx]], linewidths=0)
        label = class_names[class_idx] if class_idx < len(class_names) else f"class {class_idx}"
        ax.text(0.08, y, label, va="center", fontsize=8)

    ax.set_xlim(-0.05, 1)
    ax.set_ylim(0, len(used) + 1)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def subsample_points(
    pos: torch.Tensor,
    cell_types: torch.Tensor,
    max_points: int | None,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if max_points is None or pos.size(0) <= max_points:
        return pos, cell_types

    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    idx = torch.randperm(pos.size(0), generator=generator)[:max_points]
    return pos[idx], cell_types[idx]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Visualize NicheFlow/state-guided predictions in spatial coordinates."
    )
    parser.add_argument(
        "--run-dir",
        required=True,
        help="Training output directory, e.g. outputs/2026-05-07/00-04-15.",
    )
    parser.add_argument(
        "--ckpt-path",
        default=None,
        help="Optional Lightning checkpoint. Defaults to the first checkpoint in run-dir/checkpoints.",
    )
    parser.add_argument("--num-batches", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--max-true-points", type=int, default=None)
    parser.add_argument("--max-pred-points", type=int, default=None)
    parser.add_argument("--true-size", type=float, default=1.4)
    parser.add_argument("--pred-size", type=float, default=1.4)
    parser.add_argument("--overlay-true-size", type=float, default=1.0)
    parser.add_argument("--overlay-pred-size", type=float, default=1.2)
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Defaults to run-dir/figures/spatial_predictions.",
    )
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    cfg = load_run_config(run_dir=run_dir)
    ckpt_path = resolve_checkpoint(run_dir=run_dir, ckpt_path=args.ckpt_path)
    output_dir = (
        Path(args.output_dir)
        if args.output_dir is not None
        else run_dir / "figures" / "spatial_predictions"
    )

    torch.manual_seed(args.seed)
    device = torch.device(args.device)

    datamodule = instantiate(cfg.data.datamodule)
    datamodule.prepare_data()
    ds = load_h5ad_dataset_dataclass(cfg.data.datamodule.data_fp)
    palette = get_palette(n_classes=len(ds.ct_ordered))

    model = instantiate(cfg.model)
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.to(device)
    model.eval()

    dataloader = datamodule.val_dataloader()

    with torch.no_grad():
        for batch_idx, batch in enumerate(dataloader):
            if batch_idx >= args.num_batches:
                break

            batch = move_batch_to_device(batch, device)
            x_traj, pos_traj = model.sample_flow(batch=batch)
            x_pred = x_traj[-1].reshape(-1, x_traj[-1].size(-1))
            pos_pred = pos_traj[-1].reshape(-1, pos_traj[-1].size(-1)).detach().cpu()

            pred_logits = model.classifier(x_pred)
            ct_pred = torch.argmax(pred_logits, dim=-1).detach().cpu()

            pos_true = batch["global_pos_t2"].detach().cpu()
            ct_true = batch["global_ct_t2"].to(torch.long).detach().cpu()
            pos_true, ct_true = subsample_points(
                pos=pos_true,
                cell_types=ct_true,
                max_points=args.max_true_points,
                seed=args.seed + batch_idx,
            )
            pos_pred, ct_pred = subsample_points(
                pos=pos_pred,
                cell_types=ct_pred,
                max_points=args.max_pred_points,
                seed=args.seed + 10_000 + batch_idx,
            )

            timepoint = infer_timepoint(batch)
            output_path = output_dir / f"batch_{batch_idx:03d}_target_t{timepoint}_celltypes.png"
            plot_prediction(
                pos_true=pos_true,
                ct_true=ct_true,
                pos_pred=pos_pred,
                ct_pred=ct_pred,
                palette=palette,
                output_path=output_path,
                title=f"{cfg.task_name} | batch {batch_idx} | target timepoint {timepoint}",
                class_names=ds.ct_ordered,
                true_size=args.true_size,
                pred_size=args.pred_size,
                overlay_true_size=args.overlay_true_size,
                overlay_pred_size=args.overlay_pred_size,
            )
            print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
