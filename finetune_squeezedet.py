import argparse
import os
import random
import sys
from pathlib import Path
from typing import List


ROOT = Path(__file__).resolve().parent
SQUEEZE_ROOT = ROOT / "SqueezeDet-PyTorch"
SQUEEZE_SRC = SQUEEZE_ROOT / "src"
DEFAULT_BASE_MODEL = SQUEEZE_ROOT / "models" / "squeezedet_kitti_epoch280.pth"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Prepare KITTI splits and fine-tune SqueezeDet for better real-world performance."
    )
    parser.add_argument(
        "--train-root",
        type=Path,
        default=ROOT / "training",
        help="Directory containing KITTI-style training data (image_2 and label_2).",
    )
    parser.add_argument(
        "--test-root",
        type=Path,
        default=ROOT / "testing",
        help="Directory containing KITTI-style testing data (optional for this script).",
    )
    parser.add_argument(
        "--kitti-root",
        type=Path,
        default=ROOT / "kitti",
        help="Target KITTI folder used by SqueezeDet (contains training/testing/image_sets).",
    )
    parser.add_argument("--val-ratio", type=float, default=0.2, help="Validation split ratio.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for split generation.")
    parser.add_argument("--exp-id", type=str, default="realtime_finetune", help="Training experiment ID.")
    parser.add_argument("--base-model", type=Path, default=DEFAULT_BASE_MODEL, help="Checkpoint to fine-tune from.")
    parser.add_argument("--epochs", type=int, default=80, help="Number of fine-tuning epochs.")
    parser.add_argument("--batch-size", type=int, default=12, help="Training batch size.")
    parser.add_argument("--lr", type=float, default=0.001, help="Fine-tuning learning rate.")
    parser.add_argument("--gpus", type=str, default="0", help='GPU ids, e.g. "0" or "-1" for CPU.')
    parser.add_argument("--val-intervals", type=int, default=2, help="Validation interval in epochs.")
    parser.add_argument("--save-intervals", type=int, default=2, help="Checkpoint save interval in epochs.")
    parser.add_argument("--prepare-only", action="store_true", help="Only prepare data split files.")
    parser.add_argument(
        "--run-eval",
        action="store_true",
        help="Run validation-set evaluation after training using model_best.pth.",
    )
    return parser.parse_args()


def ensure_link(target_dir: Path, source_dir: Path):
    if os.path.lexists(target_dir):
        return
    if not source_dir.exists():
        raise FileNotFoundError(f"Source directory does not exist: {source_dir}")

    target_dir.parent.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        cmd = f'cmd /c mklink /J "{target_dir}" "{source_dir}"'
        result = os.system(cmd)
        if result != 0:
            raise RuntimeError(f"Failed to create junction {target_dir} -> {source_dir}")
    else:
        target_dir.symlink_to(source_dir, target_is_directory=True)


def build_split_files(train_image_dir: Path, image_sets_dir: Path, val_ratio: float, seed: int):
    if not train_image_dir.exists():
        raise FileNotFoundError(f"Training image directory not found: {train_image_dir}")

    image_ids = sorted(p.stem for p in train_image_dir.glob("*.png"))
    if len(image_ids) < 2:
        raise RuntimeError("Need at least 2 training images to build train/val split.")

    rnd = random.Random(seed)
    rnd.shuffle(image_ids)

    val_count = max(1, int(round(len(image_ids) * val_ratio)))
    val_count = min(val_count, len(image_ids) - 1)
    train_ids = sorted(image_ids[val_count:])
    val_ids = sorted(image_ids[:val_count])
    trainval_ids = sorted(image_ids)

    image_sets_dir.mkdir(parents=True, exist_ok=True)
    (image_sets_dir / "trainval.txt").write_text("\n".join(trainval_ids) + "\n", encoding="utf-8")
    (image_sets_dir / "train.txt").write_text("\n".join(train_ids) + "\n", encoding="utf-8")
    (image_sets_dir / "val.txt").write_text("\n".join(val_ids) + "\n", encoding="utf-8")

    print(f"Split created: train={len(train_ids)}, val={len(val_ids)}, total={len(trainval_ids)}")
    return train_ids, val_ids


def setup_import_path():
    src = str(SQUEEZE_SRC)
    if src not in sys.path:
        sys.path.insert(0, src)


def build_cfg(mode: str, cli_args: List[str], exp_id: str):
    setup_import_path()
    from utils.config import Config
    from utils.misc import init_env

    cfg = Config().parse([mode] + cli_args + ["--exp_id", exp_id])
    cfg = init_env(cfg)
    cfg.data_dir = str(ROOT)
    cfg.exp_dir = str(ROOT / "exp")
    cfg.save_dir = str(Path(cfg.exp_dir) / exp_id)
    cfg.debug_dir = str(Path(cfg.save_dir) / "debug")
    return cfg


def main():
    args = parse_args()

    if not (0.01 <= args.val_ratio <= 0.5):
        raise ValueError("val-ratio must be between 0.01 and 0.5")
    if args.epochs <= 0:
        raise ValueError("epochs must be > 0")
    if args.batch_size <= 0:
        raise ValueError("batch-size must be > 0")
    if args.lr <= 0:
        raise ValueError("lr must be > 0")
    if not args.base_model.exists():
        raise FileNotFoundError(f"Base model checkpoint not found: {args.base_model}")
    if not SQUEEZE_SRC.exists():
        raise FileNotFoundError(f"SqueezeDet source folder not found: {SQUEEZE_SRC}")

    args.kitti_root.mkdir(parents=True, exist_ok=True)
    ensure_link(args.kitti_root / "training", args.train_root)
    if args.test_root.exists():
        ensure_link(args.kitti_root / "testing", args.test_root)

    train_image_dir = args.kitti_root / "training" / "image_2"
    image_sets_dir = args.kitti_root / "image_sets"
    build_split_files(train_image_dir, image_sets_dir, args.val_ratio, args.seed)

    if args.prepare_only:
        print("Preparation complete. Skipping training (--prepare-only).")
        return

    train_cfg = build_cfg(
        mode="train",
        cli_args=[
            "--dataset",
            "kitti",
            "--load_model",
            str(args.base_model),
            "--num_epochs",
            str(args.epochs),
            "--batch_size",
            str(args.batch_size),
            "--lr",
            str(args.lr),
            "--gpus",
            args.gpus,
            "--val_intervals",
            str(args.val_intervals),
            "--save_intervals",
            str(args.save_intervals),
        ],
        exp_id=args.exp_id,
    )

    print(f"Starting training: exp_id={args.exp_id}")
    from train import train as train_entry

    train_entry(train_cfg)

    if args.run_eval:
        best_model = Path(train_cfg.save_dir) / "model_best.pth"
        if not best_model.exists():
            raise FileNotFoundError(f"Expected best checkpoint not found: {best_model}")

        eval_exp_id = f"{args.exp_id}_eval"
        eval_cfg = build_cfg(
            mode="eval",
            cli_args=[
                "--dataset",
                "kitti",
                "--load_model",
                str(best_model),
                "--gpus",
                args.gpus,
            ],
            exp_id=eval_exp_id,
        )
        print(f"Running evaluation: exp_id={eval_exp_id}")
        from eval import eval as eval_entry

        eval_entry(eval_cfg)


if __name__ == "__main__":
    main()
