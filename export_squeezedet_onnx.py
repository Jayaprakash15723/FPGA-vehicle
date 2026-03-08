import argparse
import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parent
SQUEEZE_ROOT = ROOT / "SqueezeDet-PyTorch"
SQUEEZE_SRC = SQUEEZE_ROOT / "src"
sys.path.insert(0, str(SQUEEZE_SRC))

from model.squeezedet import SqueezeDet
from utils.boxes import generate_anchors
from utils.config import Config
from utils.misc import init_env
from utils.model import load_model


KITTI_INPUT_SIZE = (384, 1248)
KITTI_CLASS_NAMES = ("Car", "Pedestrian", "Cyclist")
KITTI_ANCHORS_SEED = torch.tensor(
    [[34, 30], [75, 45], [38, 90], [127, 68], [80, 174], [196, 97], [194, 178], [283, 156], [381, 185]],
    dtype=torch.float32,
).numpy()


def parse_args():
    parser = argparse.ArgumentParser(description="Export SqueezeDet backbone+head to ONNX for accelerator toolchains.")
    parser.add_argument(
        "--model-path",
        type=Path,
        default=SQUEEZE_ROOT / "models" / "squeezedet_kitti_epoch280.pth",
        help="Path to SqueezeDet checkpoint.",
    )
    parser.add_argument(
        "--onnx-path",
        type=Path,
        default=ROOT / "squeezedet_base.onnx",
        help="Output ONNX file path.",
    )
    parser.add_argument("--opset", type=int, default=13, help="ONNX opset.")
    parser.add_argument("--batch-size", type=int, default=1, help="Export batch size.")
    return parser.parse_args()


def build_cfg():
    cfg = Config().parse(["demo", "--gpus", "-1"])
    cfg = init_env(cfg)
    cfg.input_size = KITTI_INPUT_SIZE
    cfg.class_names = KITTI_CLASS_NAMES
    cfg.num_classes = len(cfg.class_names)
    cfg.anchors_seed = KITTI_ANCHORS_SEED
    grid_size = tuple(x // 16 for x in cfg.input_size)
    cfg.anchors = generate_anchors(grid_size, cfg.input_size, cfg.anchors_seed)
    cfg.anchors_per_grid = cfg.anchors_seed.shape[0]
    cfg.num_anchors = cfg.anchors.shape[0]
    return cfg


def main():
    args = parse_args()
    if not args.model_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {args.model_path}")

    cfg = build_cfg()
    model = SqueezeDet(cfg)
    model = load_model(model, str(args.model_path))
    model = model.base.eval().cpu()

    dummy = torch.randn(args.batch_size, 3, KITTI_INPUT_SIZE[0], KITTI_INPUT_SIZE[1], dtype=torch.float32)
    args.onnx_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        torch.onnx.export(
            model,
            dummy,
            str(args.onnx_path),
            export_params=True,
            do_constant_folding=True,
            opset_version=args.opset,
            input_names=["image"],
            output_names=["pred"],
            dynamic_axes={"image": {0: "batch"}, "pred": {0: "batch"}},
        )
    except ModuleNotFoundError as exc:
        missing = exc.name or "required package"
        raise RuntimeError(
            f"ONNX export requires '{missing}'. Install with: pip install onnx onnxscript"
        ) from exc

    print(f"ONNX exported: {args.onnx_path}")
    print("Note: output 'pred' is raw ConvDet output; keep decode/NMS on CPU or implement separately in FPGA flow.")


if __name__ == "__main__":
    main()
