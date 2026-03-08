import argparse
from datetime import datetime
from pathlib import Path

import cv2


def parse_args():
    parser = argparse.ArgumentParser(
        description="Capture a single image from a connected webcam."
    )
    parser.add_argument(
        "--camera-index",
        type=int,
        default=0,
        help="Webcam device index (default: 0).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output image path. If omitted, file is saved in ./captured_images.",
    )
    parser.add_argument(
        "--warmup-frames",
        type=int,
        default=10,
        help="Number of frames to read before capture (default: 10).",
    )
    parser.add_argument(
        "--show-preview",
        action="store_true",
        help="Show preview window and capture when SPACE is pressed.",
    )
    return parser.parse_args()


def default_output_path() -> Path:
    output_dir = Path("captured_images")
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return output_dir / f"webcam_{timestamp}.jpg"


def capture_with_preview(cap: cv2.VideoCapture):
    window_name = "Webcam Preview (SPACE = capture, ESC = exit)"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    while True:
        ok, frame = cap.read()
        if not ok:
            return False, None
        cv2.imshow(window_name, frame)
        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC
            return False, None
        if key == 32:  # SPACE
            return True, frame


def capture_without_preview(cap: cv2.VideoCapture, warmup_frames: int):
    for _ in range(max(0, warmup_frames)):
        cap.read()
    return cap.read()


def main():
    args = parse_args()
    output_path = Path(args.output) if args.output else default_output_path()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(args.camera_index)
    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open webcam at index {args.camera_index}. "
            "Try a different --camera-index (e.g., 1 or 2)."
        )

    try:
        if args.show_preview:
            ok, frame = capture_with_preview(cap)
        else:
            ok, frame = capture_without_preview(cap, args.warmup_frames)

        if not ok or frame is None:
            raise RuntimeError("Failed to capture image from webcam.")

        written = cv2.imwrite(str(output_path), frame)
        if not written:
            raise RuntimeError(f"Failed to save image to {output_path}.")

        print(f"Image captured successfully: {output_path.resolve()}")
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
