import argparse
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
SQUEEZE_ROOT = ROOT / "SqueezeDet-PyTorch"
SQUEEZE_SRC = SQUEEZE_ROOT / "src"
sys.path.insert(0, str(SQUEEZE_SRC))

from engine.detector import Detector
from model.squeezedet import SqueezeDet
from utils.boxes import generate_anchors
from utils.config import Config
from utils.image import resize, whiten
from utils.misc import init_env
from utils.model import load_model


KITTI_INPUT_SIZE = (384, 1248)  # (height, width)
KITTI_CLASS_NAMES = ("Car", "Pedestrian", "Cyclist")
KITTI_RGB_MEAN = np.array([93.877, 98.801, 95.923], dtype=np.float32).reshape(1, 1, 3)
KITTI_RGB_STD = np.array([78.782, 80.130, 81.200], dtype=np.float32).reshape(1, 1, 3)
KITTI_ANCHORS_SEED = np.array(
    [[34, 30], [75, 45], [38, 90], [127, 68], [80, 174], [196, 97], [194, 178], [283, 156], [381, 185]],
    dtype=np.float32,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Real-time obstacle detection and steering suggestions using webcam + SqueezeDet."
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=SQUEEZE_ROOT / "models" / "squeezedet_kitti_epoch280.pth",
        help="Path to trained SqueezeDet checkpoint.",
    )
    parser.add_argument(
        "--camera-index",
        type=int,
        default=-1,
        help="Webcam index. Use -1 to auto-select (prefers external USB camera).",
    )
    parser.add_argument(
        "--camera-scan-max",
        type=int,
        default=10,
        help="If selected camera index fails, auto-scan 0..N for a working camera.",
    )
    parser.add_argument(
        "--camera-backend",
        type=str,
        default="auto",
        choices=("auto", "dshow", "msmf"),
        help="Camera backend. On Windows, dshow is often best for USB webcams.",
    )
    parser.add_argument(
        "--list-cameras",
        action="store_true",
        help="List working cameras and exit.",
    )
    parser.add_argument("--gpus", type=str, default="-1", help='GPU ids like "0" or "-1" for CPU.')
    parser.add_argument("--score-thresh", type=float, default=0.2, help="Detection score threshold.")
    parser.add_argument("--nms-thresh", type=float, default=0.4, help="NMS IoU threshold.")
    parser.add_argument("--keep-top-k", type=int, default=128, help="Top-k boxes before NMS.")
    parser.add_argument(
        "--class-score-thresholds",
        type=str,
        default="Car:0.18,Pedestrian:0.28,Cyclist:0.28",
        help="Per-class score thresholds, e.g. 'Car:0.2,Pedestrian:0.3'.",
    )
    parser.add_argument("--warmup-frames", type=int, default=10, help="Frames to discard before inference.")
    parser.add_argument(
        "--runtime-seconds",
        type=float,
        default=0.0,
        help="How long to run. 0 means run until you press Q/ESC.",
    )
    parser.add_argument(
        "--obstacle-classes",
        type=str,
        default="Car,Pedestrian,Cyclist",
        help="Comma-separated class names considered as obstacles.",
    )
    parser.add_argument(
        "--min-box-area-ratio",
        type=float,
        default=0.0008,
        help="Ignore boxes smaller than this image area ratio in steering logic.",
    )
    parser.add_argument(
        "--center-block-threshold",
        type=float,
        default=0.0065,
        help="If center lane risk exceeds this, turn left/right.",
    )
    parser.add_argument(
        "--emergency-center-threshold",
        type=float,
        default=0.02,
        help="If center lane risk exceeds this, force an immediate turn to safer side.",
    )
    parser.add_argument(
        "--side-margin",
        type=float,
        default=0.0003,
        help="Margin used when comparing left vs right lane risk.",
    )
    parser.add_argument(
        "--center-danger-boost",
        type=float,
        default=1.35,
        help="Extra weight for obstacles near image center.",
    )
    parser.add_argument(
        "--nearby-y2-threshold",
        type=float,
        default=0.62,
        help="Boxes with bottom edge below this normalized Y are treated as nearby.",
    )
    parser.add_argument(
        "--nearby-danger-boost",
        type=float,
        default=1.35,
        help="Extra weight for nearby obstacles.",
    )
    parser.add_argument(
        "--obstacle-hold-seconds",
        type=float,
        default=0.35,
        help="Temporarily reuse last detections to smooth brief missed detections.",
    )
    parser.add_argument(
        "--decision-target-frames",
        type=float,
        default=5.0,
        help="Target analyzed frames per steering decision window.",
    )
    parser.add_argument(
        "--decision-min-seconds",
        type=float,
        default=0.25,
        help="Minimum decision window length in seconds.",
    )
    parser.add_argument(
        "--decision-max-seconds",
        type=float,
        default=0.9,
        help="Maximum decision window length in seconds.",
    )
    parser.add_argument("--frame-width", type=int, default=0, help="Optional camera width.")
    parser.add_argument("--frame-height", type=int, default=0, help="Optional camera height.")
    parser.add_argument(
        "--stretch-input",
        action="store_true",
        help="Use direct resize to KITTI input (legacy). Default preserves aspect ratio with letterboxing.",
    )
    parser.add_argument("--no-display", action="store_true", help="Disable OpenCV display window.")
    return parser.parse_args()


def build_runtime_cfg(args):
    selected_gpus = args.gpus
    if selected_gpus.strip() != "-1" and not torch.cuda.is_available():
        print("CUDA was requested but this PyTorch build has no CUDA support. Falling back to CPU (--gpus -1).")
        selected_gpus = "-1"

    cfg = Config().parse(["demo", "--gpus", selected_gpus])
    cfg = init_env(cfg)
    cfg.debug = 0
    cfg.load_model = str(args.model_path)
    cfg.score_thresh = args.score_thresh
    cfg.nms_thresh = args.nms_thresh
    cfg.keep_top_k = args.keep_top_k

    cfg.input_size = KITTI_INPUT_SIZE
    cfg.class_names = KITTI_CLASS_NAMES
    cfg.num_classes = len(cfg.class_names)
    cfg.rgb_mean = KITTI_RGB_MEAN
    cfg.rgb_std = KITTI_RGB_STD

    cfg.anchors_seed = KITTI_ANCHORS_SEED
    grid_size = tuple(x // 16 for x in cfg.input_size)
    cfg.anchors = generate_anchors(grid_size, cfg.input_size, cfg.anchors_seed)
    cfg.anchors_per_grid = cfg.anchors_seed.shape[0]
    cfg.num_anchors = cfg.anchors.shape[0]

    return cfg


def backend_order(camera_backend):
    if camera_backend != "auto":
        return [camera_backend]
    if sys.platform.startswith("win"):
        return ["dshow", "msmf", "auto"]
    return ["auto"]


def open_camera(index, backend_name):
    if backend_name == "dshow":
        return cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if backend_name == "msmf":
        return cv2.VideoCapture(index, cv2.CAP_MSMF)
    return cv2.VideoCapture(index)


def probe_camera(index, backend_name):
    cap = open_camera(index, backend_name)
    if not cap.isOpened():
        cap.release()
        return None

    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        return None

    h, w = frame.shape[:2]
    return {"index": index, "backend": backend_name, "width": w, "height": h}


def scan_cameras(scan_max, backends):
    found = []
    for backend_name in backends:
        for index in range(scan_max + 1):
            info = probe_camera(index, backend_name)
            if info is not None:
                found.append(info)
    return found


def pick_camera(args):
    backends = backend_order(args.camera_backend)
    candidates = scan_cameras(args.camera_scan_max, backends)

    if args.list_cameras:
        if not candidates:
            print("No working cameras found.")
        else:
            print("Working cameras:")
            for cam in candidates:
                print(
                    f"  index={cam['index']} backend={cam['backend']} "
                    f"resolution={cam['width']}x{cam['height']}"
                )
        return None, None, True

    if not candidates:
        raise RuntimeError(
            f"No working camera found in index range 0..{args.camera_scan_max}. "
            "Check USB connection and close other apps that use the camera."
        )

    if args.camera_index >= 0:
        chosen = next((c for c in candidates if c["index"] == args.camera_index), None)
        if chosen is None:
            raise RuntimeError(
                f"Camera index {args.camera_index} is not available. "
                "Use --list-cameras to see detected indexes."
            )
    else:
        unique_indices = sorted({c["index"] for c in candidates})
        # If multiple cameras exist, avoid index 0 (usually laptop internal cam).
        if len(unique_indices) > 1 and any(idx > 0 for idx in unique_indices):
            preferred_index = min(idx for idx in unique_indices if idx > 0)
        else:
            preferred_index = unique_indices[0]
        chosen = next(c for c in candidates if c["index"] == preferred_index)

    cap = open_camera(chosen["index"], chosen["backend"])
    if not cap.isOpened():
        raise RuntimeError(
            f"Failed to open camera index {chosen['index']} using backend {chosen['backend']}."
        )

    print(
        f"Using camera index {chosen['index']} via {chosen['backend']} "
        f"({chosen['width']}x{chosen['height']})."
    )
    return cap, chosen, False


def resize_with_letterbox(image, image_meta, target_size):
    src_h, src_w = image.shape[:2]
    dst_h, dst_w = target_size
    scale = min(dst_h / float(src_h), dst_w / float(src_w))

    resized_w = max(1, int(round(src_w * scale)))
    resized_h = max(1, int(round(src_h * scale)))
    resized = cv2.resize(image, (resized_w, resized_h))

    pad_left = (dst_w - resized_w) // 2
    pad_right = dst_w - resized_w - pad_left
    pad_top = (dst_h - resized_h) // 2
    pad_bottom = dst_h - resized_h - pad_top

    canvas = np.zeros((dst_h, dst_w, 3), dtype=image.dtype)
    canvas[pad_top : pad_top + resized_h, pad_left : pad_left + resized_w, :] = resized

    scales = np.array([resized_h / float(src_h), resized_w / float(src_w)], dtype=np.float32)
    image_meta.update(
        {
            "scales": scales,
            "padding": np.array([pad_top, pad_bottom, pad_left, pad_right], dtype=np.int16),
            "crops": np.zeros(4, dtype=np.int16),
        }
    )
    return canvas, image_meta


def preprocess_frame(frame_bgr, cfg, frame_id, stretch_input):
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    image_meta = {
        "image_id": f"webcam_{frame_id:06d}",
        "orig_size": np.array(frame_rgb.shape, dtype=np.int32),
    }

    image, image_meta = whiten(frame_rgb, image_meta, mean=cfg.rgb_mean, std=cfg.rgb_std)
    if stretch_input:
        image, image_meta, _ = resize(image, image_meta, cfg.input_size, boxes=None)
    else:
        image, image_meta = resize_with_letterbox(image, image_meta, cfg.input_size)

    image_tensor = torch.from_numpy(image.transpose(2, 0, 1)).unsqueeze(0).to(cfg.device)
    image_meta_tensor = {
        k: torch.from_numpy(v).unsqueeze(0).to(cfg.device) if isinstance(v, np.ndarray) else [v]
        for k, v in image_meta.items()
    }

    return {"image": image_tensor, "image_meta": image_meta_tensor}


def parse_class_thresholds(class_names, default_threshold, thresholds_text):
    thresholds = {name: default_threshold for name in class_names}
    if not thresholds_text:
        return thresholds

    for entry in thresholds_text.split(","):
        text = entry.strip()
        if not text:
            continue
        if ":" not in text:
            continue
        name, value = text.split(":", 1)
        class_name = name.strip()
        if class_name not in thresholds:
            continue
        try:
            thresholds[class_name] = float(value.strip())
        except ValueError:
            continue
    return thresholds


def extract_obstacles(det_result, class_names, obstacle_name_set, class_score_thresholds):
    obstacles = []
    if "class_ids" not in det_result:
        return obstacles

    class_ids = det_result["class_ids"]
    scores = det_result["scores"]
    boxes = det_result["boxes"]

    for cls_id, score, box in zip(class_ids, scores, boxes):
        cls_name = class_names[int(cls_id)]
        if cls_name not in obstacle_name_set:
            continue
        if float(score) < class_score_thresholds.get(cls_name, 0.0):
            continue
        obstacles.append(
            {
                "class_name": cls_name,
                "score": float(score),
                "box": box.astype(np.float32),
            }
        )
    return obstacles


def compute_lane_risks(
    obstacles,
    frame_shape,
    min_box_area_ratio,
    center_danger_boost,
    nearby_y2_threshold,
    nearby_danger_boost,
):
    frame_h, frame_w = frame_shape[:2]
    frame_area = float(frame_h * frame_w)
    lane_edges = [0.0, frame_w / 3.0, 2.0 * frame_w / 3.0, float(frame_w)]
    risks = np.zeros(3, dtype=np.float32)

    for obs in obstacles:
        x1, y1, x2, y2 = obs["box"]
        x1 = float(np.clip(x1, 0, frame_w - 1))
        x2 = float(np.clip(x2, 0, frame_w - 1))
        y1 = float(np.clip(y1, 0, frame_h - 1))
        y2 = float(np.clip(y2, 0, frame_h - 1))
        bw = max(0.0, x2 - x1)
        bh = max(0.0, y2 - y1)
        if bw <= 1 or bh <= 1:
            continue

        area_ratio = (bw * bh) / frame_area
        if area_ratio < min_box_area_ratio:
            continue

        proximity_weight = 0.4 + 0.6 * (y2 / frame_h)
        if (y2 / frame_h) >= nearby_y2_threshold:
            proximity_weight *= nearby_danger_boost

        box_center_x = ((x1 + x2) * 0.5) / frame_w
        center_alignment = 1.0 - min(1.0, abs(box_center_x - 0.5) * 2.0)
        center_weight = 1.0 + (center_danger_boost - 1.0) * center_alignment
        score = obs["score"]
        for lane_idx in range(3):
            overlap_w = max(0.0, min(x2, lane_edges[lane_idx + 1]) - max(x1, lane_edges[lane_idx]))
            if overlap_w <= 0:
                continue
            overlap_area_ratio = (overlap_w * bh) / frame_area
            lane_weight = center_weight if lane_idx == 1 else 1.0
            risks[lane_idx] += score * overlap_area_ratio * proximity_weight * lane_weight

    return risks


def choose_turn(
    lane_risks,
    center_block_threshold,
    emergency_center_threshold,
    side_margin,
    previous_turn,
):
    left_risk, center_risk, right_risk = lane_risks.tolist()

    if center_risk >= emergency_center_threshold:
        return "LEFT" if left_risk <= right_risk else "RIGHT"

    if center_risk < center_block_threshold:
        return "STRAIGHT"

    if left_risk + side_margin < right_risk:
        return "LEFT"
    if right_risk + side_margin < left_risk:
        return "RIGHT"

    if previous_turn in ("LEFT", "RIGHT"):
        return previous_turn
    return "LEFT" if left_risk <= right_risk else "RIGHT"


def estimate_fps(frame_timestamps):
    if len(frame_timestamps) < 2:
        return 0.0
    duration = frame_timestamps[-1] - frame_timestamps[0]
    if duration <= 0:
        return 0.0
    return (len(frame_timestamps) - 1) / duration


def compute_decision_period(fps, target_frames, min_seconds, max_seconds):
    if fps <= 0:
        return (min_seconds + max_seconds) / 2.0
    window = target_frames / fps
    return float(np.clip(window, min_seconds, max_seconds))


def draw_visuals(frame, obstacles, lane_risks, command, fps, infer_ms, decision_period):
    h, w = frame.shape[:2]
    lane_x1 = int(w / 3)
    lane_x2 = int(2 * w / 3)
    cv2.line(frame, (lane_x1, 0), (lane_x1, h), (255, 255, 0), 2)
    cv2.line(frame, (lane_x2, 0), (lane_x2, h), (255, 255, 0), 2)

    for obs in obstacles:
        x1, y1, x2, y2 = obs["box"].astype(int).tolist()
        label = f"{obs['class_name']} {obs['score']:.2f}"
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 0), 2)
        cv2.putText(
            frame,
            label,
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 220, 0),
            2,
            cv2.LINE_AA,
        )

    command_color = (0, 255, 0) if command == "STRAIGHT" else (0, 180, 255)
    cv2.putText(
        frame,
        f"NEXT TURN: {command}",
        (20, 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        command_color,
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"FPS: {fps:.1f} | Infer: {infer_ms:.1f} ms | Decision window: {decision_period:.2f} s",
        (20, 66),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"Lane risk L/C/R: {lane_risks[0]:.4f} / {lane_risks[1]:.4f} / {lane_risks[2]:.4f}",
        (20, 92),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )


def main():
    args = parse_args()
    if not args.model_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {args.model_path}")
    if args.decision_min_seconds <= 0 or args.decision_max_seconds <= 0:
        raise ValueError("Decision min/max seconds must be > 0.")
    if args.decision_min_seconds > args.decision_max_seconds:
        raise ValueError("decision-min-seconds cannot be greater than decision-max-seconds.")
    if args.obstacle_hold_seconds < 0:
        raise ValueError("obstacle-hold-seconds must be >= 0.")

    cap, _, early_exit = pick_camera(args)
    if early_exit:
        return

    cfg = build_runtime_cfg(args)
    model = SqueezeDet(cfg)
    model = load_model(model, cfg.load_model)
    detector = Detector(model.to(cfg.device), cfg)

    obstacle_name_set = {name.strip() for name in args.obstacle_classes.split(",") if name.strip()}
    if not obstacle_name_set:
        obstacle_name_set = set(KITTI_CLASS_NAMES)
    class_score_thresholds = parse_class_thresholds(
        class_names=cfg.class_names,
        default_threshold=args.score_thresh,
        thresholds_text=args.class_score_thresholds,
    )

    if args.frame_width > 0:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.frame_width)
    if args.frame_height > 0:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.frame_height)

    for _ in range(max(0, args.warmup_frames)):
        cap.read()

    frame_timestamps = deque(maxlen=40)
    risk_window = []
    current_command = "STRAIGHT"
    current_lane_risks = np.zeros(3, dtype=np.float32)
    frame_id = 0
    start_time = time.time()
    last_decision_time = time.time()
    last_obstacles = []
    last_obstacles_time = 0.0

    try:
        while True:
            if args.runtime_seconds > 0 and time.time() - start_time >= args.runtime_seconds:
                break

            ok, frame = cap.read()
            if not ok:
                print("Webcam read failed; stopping.")
                break

            now = time.time()
            batch = preprocess_frame(frame, cfg, frame_id, stretch_input=args.stretch_input)
            infer_start = time.time()
            det_result = detector.detect(batch)[0]
            infer_ms = (time.time() - infer_start) * 1000.0

            obstacles = extract_obstacles(
                det_result,
                cfg.class_names,
                obstacle_name_set,
                class_score_thresholds=class_score_thresholds,
            )
            if obstacles:
                last_obstacles = [
                    {"class_name": obs["class_name"], "score": obs["score"], "box": obs["box"].copy()}
                    for obs in obstacles
                ]
                last_obstacles_time = now
            elif args.obstacle_hold_seconds > 0 and last_obstacles and (now - last_obstacles_time) <= args.obstacle_hold_seconds:
                age = now - last_obstacles_time
                decay = max(0.35, 1.0 - age / args.obstacle_hold_seconds)
                obstacles = [
                    {"class_name": obs["class_name"], "score": obs["score"] * decay, "box": obs["box"].copy()}
                    for obs in last_obstacles
                ]

            frame_lane_risks = compute_lane_risks(
                obstacles,
                frame.shape,
                args.min_box_area_ratio,
                center_danger_boost=args.center_danger_boost,
                nearby_y2_threshold=args.nearby_y2_threshold,
                nearby_danger_boost=args.nearby_danger_boost,
            )
            risk_window.append(frame_lane_risks)

            frame_timestamps.append(now)
            fps = estimate_fps(frame_timestamps)
            decision_period = compute_decision_period(
                fps=fps,
                target_frames=args.decision_target_frames,
                min_seconds=args.decision_min_seconds,
                max_seconds=args.decision_max_seconds,
            )

            if now - last_decision_time >= decision_period and risk_window:
                current_lane_risks = np.mean(np.stack(risk_window), axis=0)
                current_command = choose_turn(
                    current_lane_risks,
                    center_block_threshold=args.center_block_threshold,
                    emergency_center_threshold=args.emergency_center_threshold,
                    side_margin=args.side_margin,
                    previous_turn=current_command,
                )
                print(
                    f"[{time.strftime('%H:%M:%S')}] NEXT TURN={current_command} | "
                    f"L/C/R={current_lane_risks[0]:.4f}/{current_lane_risks[1]:.4f}/{current_lane_risks[2]:.4f} | "
                    f"window={decision_period:.2f}s | fps={fps:.1f}"
                )
                risk_window.clear()
                last_decision_time = now

            if not args.no_display:
                draw_visuals(
                    frame,
                    obstacles,
                    current_lane_risks,
                    current_command,
                    fps,
                    infer_ms,
                    decision_period,
                )
                cv2.imshow("Real-Time Obstacle Avoidance (Q/ESC to quit)", frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break

            frame_id += 1
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
