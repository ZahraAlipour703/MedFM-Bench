import argparse
import csv
import json
import math
import os
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from monai.losses import DiceCELoss
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from src.data.patches import RandomBraTSPatchDataset
from src.datasets.brats import BraTSDataset
from src.datasets.subset import DatasetSubset
from src.engine.trainer import (
    train_one_epoch,
    validate_full_volume,
)
from src.registry import MODELS
from src.models import build_unet3d  # Import registers the unet3d builder.
from src.transforms import (
    zscore_normalize,
    normalize_label,
    to_tensor,
)
from src.utils.seed import set_seed
from src.utils.resume import validate_resume_config


def resolve_path(repo_root, value):
    path = Path(value)
    if not path.is_absolute():
        path = repo_root / path
    return path.resolve()


def transform(image, label):
    image = zscore_normalize(image)
    label = normalize_label(label)
    return to_tensor(image, label)


def load_and_validate_data(cfg, repo_root):
    root = resolve_path(repo_root, cfg.dataset.root_dir)
    split_path = resolve_path(repo_root, cfg.dataset.split_file)

    if not root.exists():
        raise FileNotFoundError(f"Dataset directory not found: {root}")
    if not split_path.exists():
        raise FileNotFoundError(f"Split file not found: {split_path}")

    dataset = BraTSDataset(root_dir=root, transform=transform)

    with split_path.open("r", encoding="utf-8") as handle:
        split = json.load(handle)

    required = {"train", "val", "test"}
    if not required.issubset(split):
        raise ValueError(f"Split file must contain {sorted(required)}")

    dataset_ids = {sample["patient_id"] for sample in dataset.samples}
    partitions = {name: list(split[name]) for name in required}

    for name, ids in partitions.items():
        if len(ids) != len(set(ids)):
            raise ValueError(f"Duplicate patient IDs in {name} partition.")

    train_ids = set(partitions["train"])
    val_ids = set(partitions["val"])
    test_ids = set(partitions["test"])

    if train_ids & val_ids:
        raise ValueError("Training/validation overlap.")
    if train_ids & test_ids:
        raise ValueError("Training/internal-test overlap.")
    if val_ids & test_ids:
        raise ValueError("Validation/internal-test overlap.")

    assigned = train_ids | val_ids | test_ids
    if assigned != dataset_ids:
        raise ValueError(
            "Split does not exactly match discovered dataset. "
            f"Missing: {len(dataset_ids - assigned)}, "
            f"unknown: {len(assigned - dataset_ids)}"
        )

    sample_map = {sample["patient_id"]: sample for sample in dataset.samples}
    train_samples = [sample_map[case_id] for case_id in partitions["train"]]
    val_samples = [sample_map[case_id] for case_id in partitions["val"]]

    train_subset = DatasetSubset(dataset, train_samples)
    val_subset = DatasetSubset(dataset, val_samples)

    patch_size = tuple(int(x) for x in cfg.training.patch_size)
    strides = tuple(int(x) for x in cfg.model.strides)
    divisor = math.prod(strides)

    if any(dimension % divisor != 0 for dimension in patch_size):
        raise ValueError(
            f"Patch dimensions must be divisible by {divisor}; "
            f"received {patch_size}."
        )

    patch_dataset = RandomBraTSPatchDataset(
        dataset=train_subset,
        patch_size=patch_size,
        foreground_prob=float(cfg.training.foreground_prob),
        foreground_classes=(1, 2, 3),
        random_flip=True,
    )

    return dataset, split, patch_dataset, val_subset


def build_model(cfg, device):
    model = MODELS.build(
        cfg.model.name,
        in_channels=int(cfg.model.in_channels),
        out_channels=int(cfg.model.out_channels),
        channels=tuple(cfg.model.channels),
        strides=tuple(cfg.model.strides),
        num_res_units=int(cfg.model.num_res_units),
        norm=str(cfg.model.norm),
        dropout=float(cfg.model.dropout),
    )
    return model.to(device)


def run_preflight(cfg, repo_root):
    print("\n=== MEDFM-BENCH PREFLIGHT ===", flush=True)
    set_seed(int(cfg.seed))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device, flush=True)

    dataset, split, patch_dataset, val_subset = load_and_validate_data(
        cfg, repo_root
    )

    print("\n=== PARTITION INTEGRITY ===")
    print("Total labelled cases:", len(dataset))
    print("Training:", len(split["train"]))
    print("Validation:", len(split["val"]))
    print("Internal test:", len(split["test"]), "(reserved; not loaded)")

    print("\n=== PATCH PREFLIGHT ===")
    patch = patch_dataset[0]
    expected_image_shape = (4, *tuple(int(x) for x in cfg.training.patch_size))
    expected_label_shape = tuple(int(x) for x in cfg.training.patch_size)

    assert tuple(patch["image"].shape) == expected_image_shape
    assert tuple(patch["label"].shape) == expected_label_shape
    assert patch["image"].dtype == torch.float32
    assert patch["label"].dtype == torch.int64
    assert torch.isfinite(patch["image"]).all()

    observed_labels = set(torch.unique(patch["label"]).tolist())
    assert observed_labels.issubset({0, 1, 2, 3})

    print("Patient:", patch["patient_id"])
    print("Selected class:", patch["sampling_class"])
    print("Image shape:", tuple(patch["image"].shape))
    print("Label shape:", tuple(patch["label"].shape))
    print("Observed labels:", sorted(observed_labels))
    del patch

    print("\n=== MODEL PREFLIGHT ===")
    model = build_model(cfg, device)
    parameters = sum(parameter.numel() for parameter in model.parameters())

    print("Model:", cfg.model.name)
    print("Parameters:", parameters)
    print("Input channels:", cfg.model.in_channels)
    print("Output classes:", cfg.model.out_channels)
    del model

    print("\n=== PREFLIGHT RESULT ===")
    print("Dataset/split integrity: PASS")
    print("Patch extraction: PASS")
    print("Model construction: PASS")
    print("Validation patients:", len(val_subset))
    print("CUDA available:", torch.cuda.is_available())
    print("\nPREFLIGHT: PASS", flush=True)


def capture_rng_state():
    state = {
        "python_rng_state": random.getstate(),
        "numpy_rng_state": np.random.get_state(),
        "torch_rng_state": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda_rng_state_all"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state):
    if not state:
        return
    random.setstate(state["python_rng_state"])
    np.random.set_state(state["numpy_rng_state"])
    torch.set_rng_state(state["torch_rng_state"].cpu())
    cuda_states = state.get("cuda_rng_state_all")
    if cuda_states is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([item.cpu() for item in cuda_states])


def atomic_torch_save(payload, destination):
    destination = Path(destination)
    temporary = destination.with_name(destination.name + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, destination)


def make_checkpoint(
    epoch,
    model,
    optimizer,
    scheduler,
    scaler,
    best_score,
    early_stop_best,
    bad_epochs,
    history_row,
    best_improved,
):
    payload = {
        "epoch": int(epoch),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "best_validation_score": float(best_score),
        "early_stop_best": float(early_stop_best),
        "bad_epochs": int(bad_epochs),
        "history_row": history_row,
        "best_improved": bool(best_improved),
        "rng_state": capture_rng_state(),
    }
    if scaler is not None:
        payload["scaler_state_dict"] = scaler.state_dict()
    return payload


def load_checkpoint(path, model, optimizer, scheduler, scaler, device, current_cfg=None):
    # Checkpoints are generated by this project and include Python/NumPy RNG state.
    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=False,
    )
    if current_cfg is not None:
        validate_resume_config(
            current_cfg,
            Path(path).parent / "config.yaml",
            checkpoint["epoch"],
        )
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

    if scaler is not None and "scaler_state_dict" in checkpoint:
        scaler.load_state_dict(checkpoint["scaler_state_dict"])

    restore_rng_state(checkpoint.get("rng_state"))
    print(
        f"Resumed from {path} at completed epoch {checkpoint['epoch']}.",
        flush=True,
    )
    return checkpoint


def resolve_resume_path(resume_value, output_root):
    if resume_value is None:
        return None

    if resume_value == "latest":
        candidates = list(output_root.glob("run_*/latest_checkpoint.pt"))
        if not candidates:
            print("No existing checkpoint found; starting a new run.")
            return None
        return max(candidates, key=lambda path: path.stat().st_mtime).resolve()

    candidate = Path(resume_value)
    if not candidate.is_absolute():
        candidate = (Path.cwd() / candidate).resolve()

    if candidate.is_dir():
        candidate = candidate / "latest_checkpoint.pt"

    if not candidate.is_file():
        raise FileNotFoundError(f"Resume checkpoint not found: {candidate}")

    return candidate


def reconcile_history(history_path, checkpoint):
    fields = [
        "epoch",
        "train_loss",
        "validation_score",
        "wt_dice",
        "tc_dice",
        "et_dice",
        "et_negative_patients",
        "et_negative_fp_mean",
        "et_negative_fp_max",
        "learning_rate",
        "epoch_seconds",
    ]

    completed_epoch = int(checkpoint["epoch"])
    rows_by_epoch = {}

    if history_path.exists():
        with history_path.open("r", newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                try:
                    epoch = int(row["epoch"])
                except (KeyError, TypeError, ValueError):
                    continue
                if epoch <= completed_epoch:
                    rows_by_epoch[epoch] = row

    last_row = checkpoint.get("history_row")
    if last_row:
        rows_by_epoch[completed_epoch] = {
            key: str(last_row.get(key, ""))
            for key in fields
        }

    with history_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for epoch in sorted(rows_by_epoch):
            writer.writerow(rows_by_epoch[epoch])

    return fields


def run_training(cfg, repo_root, resume_value=None):
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. Full 3D training requires a CUDA-enabled GPU."
        )

    device = torch.device("cuda")
    set_seed(int(cfg.seed))
    torch.backends.cudnn.benchmark = False

    _, split, patch_dataset, val_subset = load_and_validate_data(cfg, repo_root)
    workers = int(cfg.training.num_workers)

    train_loader = DataLoader(
        patch_dataset,
        batch_size=int(cfg.training.batch_size),
        shuffle=True,
        num_workers=workers,
        pin_memory=True,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_subset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )

    model = build_model(cfg, device)
    criterion = DiceCELoss(
        to_onehot_y=True,
        softmax=True,
        include_background=False,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg.training.learning_rate),
        weight_decay=float(cfg.training.weight_decay),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=3,
        min_lr=1e-6,
    )

    amp_enabled = bool(cfg.training.amp)
    scaler = (
        torch.amp.GradScaler("cuda", enabled=True)
        if amp_enabled
        else None
    )

    output_root = resolve_path(repo_root, cfg.experiment.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    resume_path = resolve_resume_path(resume_value, output_root)

    if resume_path is not None:
        run_dir = resume_path.parent
        saved_config = run_dir / "config.yaml"
        if not saved_config.is_file():
            raise FileNotFoundError(
                f"Original run configuration is missing: {saved_config}"
            )
        checkpoint = load_checkpoint(
            resume_path,
            model,
            optimizer,
            scheduler,
            scaler,
            device,
            current_cfg=cfg,
        )
        start_epoch = int(checkpoint["epoch"]) + 1
        best_score = float(checkpoint["best_validation_score"])
        early_stop_best = float(checkpoint.get("early_stop_best", best_score))
        bad_epochs = int(checkpoint.get("bad_epochs", 0))
        history_path = run_dir / "history.csv"
        fields = reconcile_history(history_path, checkpoint)

        # Recover best checkpoint if interruption occurred between latest
        # checkpoint and best-checkpoint writes.
        if checkpoint.get("best_improved", False):
            atomic_torch_save(checkpoint, run_dir / "best_model.pt")
    else:
        run_name = datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
        run_dir = output_root / run_name
        run_dir.mkdir(parents=True, exist_ok=False)
        OmegaConf.save(cfg, run_dir / "config.yaml")
        start_epoch = 1
        best_score = float("-inf")
        early_stop_best = float("-inf")
        bad_epochs = 0
        history_path = run_dir / "history.csv"
        fields = [
            "epoch",
            "train_loss",
            "validation_score",
            "wt_dice",
            "tc_dice",
            "et_dice",
            "et_negative_patients",
            "et_negative_fp_mean",
            "et_negative_fp_max",
            "learning_rate",
            "epoch_seconds",
        ]
        with history_path.open("w", newline="", encoding="utf-8") as handle:
            csv.DictWriter(handle, fieldnames=fields).writeheader()

    print("\n=== TRAINING STARTED ===", flush=True)
    print("Run directory:", run_dir)
    print("Training patients:", len(split["train"]))
    print("Validation patients:", len(split["val"]))
    print("Internal test patients: reserved")
    print("Steps per epoch:", len(train_loader))
    print("Starting epoch:", start_epoch)
    print("Maximum epochs:", int(cfg.training.epochs))
    print("Device:", device)
    print("AMP:", amp_enabled, flush=True)

    if start_epoch > int(cfg.training.epochs):
        print("Checkpoint already reached the configured epoch limit.")
        print("No training steps were run.")
        return run_dir

    for epoch in range(start_epoch, int(cfg.training.epochs) + 1):
        start_time = time.time()

        progress_loader = tqdm(
            train_loader,
            desc=f"Epoch {epoch}/{int(cfg.training.epochs)}",
            unit="patch",
            dynamic_ncols=True,
            leave=True,
        )
        train_result = train_one_epoch(
            model=model,
            loader=progress_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            scaler=scaler,
            amp_enabled=amp_enabled,
            max_grad_norm=float(cfg.training.max_grad_norm),
        )

        validation = validate_full_volume(
            model=model,
            loader=val_loader,
            device=device,
            roi_size=tuple(cfg.validation.roi_size),
            overlap=float(cfg.validation.overlap),
            amp_enabled=amp_enabled,
        )

        score = float(validation["score"])
        scheduler.step(score)
        current_lr = float(optimizer.param_groups[0]["lr"])
        elapsed = time.time() - start_time

        print(
            f"\nEpoch {epoch:03d} | "
            f"Train loss {train_result['loss']:.5f} | "
            f"WT {validation['wt_dice']:.4f} | "
            f"TC {validation['tc_dice']:.4f} | "
            f"ET {validation['et_dice']:.4f} | "
            f"Score {score:.4f} | "
            f"LR {current_lr:.2e} | "
            f"{elapsed:.1f}s",
            flush=True,
        )

        row = {
            "epoch": epoch,
            "train_loss": train_result["loss"],
            "validation_score": score,
            "wt_dice": validation["wt_dice"],
            "tc_dice": validation["tc_dice"],
            "et_dice": validation["et_dice"],
            "et_negative_patients": validation["et_negative_patients"],
            "et_negative_fp_mean": validation["et_negative_fp_voxels_mean"],
            "et_negative_fp_max": validation["et_negative_fp_voxels_max"],
            "learning_rate": current_lr,
            "epoch_seconds": elapsed,
        }

        best_improved = score > best_score
        if best_improved:
            best_score = score

        if score > early_stop_best + float(cfg.training.min_delta):
            early_stop_best = score
            bad_epochs = 0
        else:
            bad_epochs += 1

        checkpoint = make_checkpoint(
            epoch=epoch,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            best_score=best_score,
            early_stop_best=early_stop_best,
            bad_epochs=bad_epochs,
            history_row=row,
            best_improved=best_improved,
        )

        # Save latest first, atomically. It is the resume source of truth.
        atomic_torch_save(checkpoint, run_dir / "latest_checkpoint.pt")
        if best_improved:
            atomic_torch_save(checkpoint, run_dir / "best_model.pt")
            print("Best checkpoint updated.", flush=True)

        # Append history only after the checkpoint is safely saved.
        with history_path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writerow(row)
            handle.flush()
            os.fsync(handle.fileno())

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if bad_epochs >= int(cfg.training.patience):
            print(
                f"\nEarly stopping after {epoch} epochs.",
                flush=True,
            )
            break

    print("\n=== EXPERIMENT FINISHED ===", flush=True)
    print("Best validation score:", best_score)
    print("Output directory:", run_dir)
    print("History:", history_path)
    return run_dir


def main():
    parser = argparse.ArgumentParser(
        description="MedFM-Bench 3D U-Net experiment runner"
    )
    parser.add_argument(
        "--config",
        default="configs/config.yaml",
    )
    parser.add_argument(
        "--preflight",
        action="store_true",
        help="Validate data, patch extraction and model without training.",
    )
    parser.add_argument(
        "--resume",
        default=None,
        help=(
            "Resume from a checkpoint file, run directory, or 'latest' "
            "checkpoint under the configured experiment output directory."
        ),
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    config_path = resolve_path(repo_root, args.config)
    if not config_path.exists():
        raise FileNotFoundError(config_path)

    cfg = OmegaConf.load(config_path)

    if args.preflight:
        run_preflight(cfg, repo_root)
        return

    run_training(cfg, repo_root, resume_value=args.resume)


if __name__ == "__main__":
    main()
