import re
import shutil
import subprocess
import sys
import argparse
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


GT_PATTERN = re.compile(r"^GT_images_(\d+)_(\d+)_gt\.(png|jpg|jpeg)$", re.IGNORECASE)
PD_PATTERNS = [
    re.compile(r"^PD_images_(\d+)_(\d+)_pd\.(png|jpg|jpeg)$", re.IGNORECASE),
    re.compile(r"^PD_imagess(\d+)_(\d+)_pd\.(png|jpg|jpeg)$", re.IGNORECASE),
]
FONT_FAMILY = "Times New Roman"


def resolve_font_path(font_family: str = FONT_FAMILY) -> str | None:
    fc_match = shutil.which("fc-match")
    if not fc_match:
        return None

    try:
        result = subprocess.run(
            [fc_match, "-f", "%{file}", font_family],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None

    font_path = result.stdout.strip()
    if font_path and Path(font_path).is_file():
        return font_path
    return None


FONT_PATH = resolve_font_path()


def resolve_input_dir(input_value: str, repo_root: Path) -> Path:
    input_path = Path(input_value)
    if input_path.is_dir():
        return input_path.resolve()

    candidate = repo_root / "results" / "test_rendered" / input_value
    if candidate.is_dir():
        return candidate.resolve()

    raise FileNotFoundError(
        f"Cannot find input folder: {input_value}\n"
        f"Tried: {input_path.resolve()} and {candidate.resolve()}"
    )


def collect_frames(input_dir: Path, mode: str):
    gt_map = {}
    pd_map = {}

    for file_path in input_dir.iterdir():
        if not file_path.is_file():
            continue

        gt_match = GT_PATTERN.match(file_path.name)
        if gt_match:
            epoch, frame_idx = map(int, gt_match.groups()[:2])
            gt_map[(epoch, frame_idx)] = file_path
            continue

        pd_match = None
        for pattern in PD_PATTERNS:
            pd_match = pattern.match(file_path.name)
            if pd_match:
                break
        if pd_match:
            epoch, frame_idx = map(int, pd_match.groups()[:2])
            pd_map[(epoch, frame_idx)] = file_path

    if mode == "pred":
        pred_keys = sorted(pd_map)
        if not pred_keys:
            raise RuntimeError(f"No predicted frames found in {input_dir}")
        return [(None, pd_map[key], key[0], key[1]) for key in pred_keys]

    shared_keys = sorted(set(gt_map) & set(pd_map))
    if not shared_keys:
        raise RuntimeError(f"No matched GT/PD frame pairs found in {input_dir}")

    return [(gt_map[key], pd_map[key], key[0], key[1]) for key in shared_keys]


def infer_scene_name(input_dir: Path) -> str:
    return input_dir.name.split("_", 1)[0]


def build_output_path(repo_root: Path, scene_name: str, suffix: str) -> Path:
    now_str = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    output_dir = repo_root / "results" / "demo_rendered"
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir / f"{scene_name}_{suffix}_{now_str}.mp4"


def load_label_font(font_size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if FONT_PATH:
        return ImageFont.truetype(FONT_PATH, font_size)
    return ImageFont.load_default()


def draw_label(image: np.ndarray, text: str):
    height, width = image.shape[:2]
    short_side = max(1, min(height, width))

    font_size = max(8, round(short_side * 0.035))
    pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_image)

    while True:
        padding_x = max(4, round(font_size * 0.45))
        padding_y = max(3, round(font_size * 0.35))
        margin = max(4, round(font_size * 0.65))
        border_width = max(1, round(font_size * 0.08))
        font = load_label_font(font_size)

        text_bbox = draw.textbbox((0, 0), text, font=font)
        text_w = text_bbox[2] - text_bbox[0]
        text_h = text_bbox[3] - text_bbox[1]
        label_w = text_w + padding_x * 2 + margin * 2
        label_h = text_h + padding_y * 2 + margin * 2
        if (label_w <= width and label_h <= height) or font_size <= 6:
            break
        font_size -= 1

    box_x1 = margin
    box_y1 = margin
    box_x2 = min(width - 1, box_x1 + text_w + padding_x * 2)
    box_y2 = min(height - 1, box_y1 + text_h + padding_y * 2)

    draw.rectangle(
        (box_x1, box_y1, box_x2, box_y2),
        fill=(0, 0, 0),
        outline=(255, 255, 255),
        width=border_width,
    )
    text_x = box_x1 + padding_x - text_bbox[0]
    text_y = box_y1 + padding_y - text_bbox[1]
    draw.text((text_x, text_y), text, fill=(255, 255, 255), font=font)

    image[:] = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)


def compose_frame(gt_path: Path, pd_path: Path):
    pd_img = cv2.imread(str(pd_path), cv2.IMREAD_COLOR)
    if pd_img is None:
        raise RuntimeError(f"Failed to read PD image: {pd_path}")

    if gt_path is None:
        draw_label(pd_img, "Pred-Result")
        return pd_img

    gt_img = cv2.imread(str(gt_path), cv2.IMREAD_COLOR)
    if gt_img is None:
        raise RuntimeError(f"Failed to read GT image: {gt_path}")

    height, width = gt_img.shape[:2]
    if pd_img.shape[:2] != (height, width):
        pd_img = cv2.resize(pd_img, (width, height), interpolation=cv2.INTER_AREA)

    draw_label(gt_img, "Ground-Truth")
    draw_label(pd_img, "Pred-Result")

    divider = np.full((height, 8, 3), 255, dtype=np.uint8)
    return np.concatenate([gt_img, divider, pd_img], axis=1)


def ensure_even_dimensions(frame: np.ndarray) -> np.ndarray:
    height, width = frame.shape[:2]
    pad_bottom = height % 2
    pad_right = width % 2
    if pad_bottom == 0 and pad_right == 0:
        return frame

    return cv2.copyMakeBorder(
        frame,
        top=0,
        bottom=pad_bottom,
        left=0,
        right=pad_right,
        borderType=cv2.BORDER_CONSTANT,
        value=(0, 0, 0),
    )


def create_video_with_opencv(frame_pairs, output_path: Path, fps: int):
    first_frame = ensure_even_dimensions(compose_frame(frame_pairs[0][0], frame_pairs[0][1]))
    height, width = first_frame.shape[:2]

    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open video writer for {output_path}")

    try:
        writer.write(first_frame)
        for gt_path, pd_path, _, _ in frame_pairs[1:]:
            writer.write(ensure_even_dimensions(compose_frame(gt_path, pd_path)))
    finally:
        writer.release()


def create_video_with_ffmpeg(frame_pairs, output_path: Path, fps: int, ffmpeg_bin: str):
    first_frame = ensure_even_dimensions(compose_frame(frame_pairs[0][0], frame_pairs[0][1]))
    height, width = first_frame.shape[:2]

    command = [
        ffmpeg_bin,
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output_path),
    ]

    process = subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )

    try:
        assert process.stdin is not None
        process.stdin.write(np.ascontiguousarray(first_frame).tobytes())
        for gt_path, pd_path, _, _ in frame_pairs[1:]:
            frame = ensure_even_dimensions(compose_frame(gt_path, pd_path))
            process.stdin.write(np.ascontiguousarray(frame).tobytes())
        process.stdin.close()
        stderr_output = process.stderr.read().decode("utf-8", errors="replace") if process.stderr else ""
        return_code = process.wait()
    except Exception:
        if process.stdin is not None and not process.stdin.closed:
            process.stdin.close()
        process.kill()
        process.wait()
        raise

    if return_code != 0:
        raise RuntimeError(
            "ffmpeg failed to encode H.264 video.\n"
            f"Command: {' '.join(command)}\n"
            f"stderr: {stderr_output.strip() or '<empty>'}"
        )


def create_video(frame_pairs, output_path: Path, fps: int):
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        create_video_with_ffmpeg(frame_pairs, output_path, fps, ffmpeg_bin)
        return "ffmpeg/libx264"

    create_video_with_opencv(frame_pairs, output_path, fps)
    return "opencv/mp4v"


def main(input_folder: str, fps: int, mode: str, suffix: str | None = None):
    repo_root = Path(__file__).resolve().parents[1]
    input_dir = resolve_input_dir(input_folder, repo_root)
    frame_pairs = collect_frames(input_dir, mode)
    scene_name = infer_scene_name(input_dir)
    output_path = build_output_path(repo_root, scene_name, suffix or mode)

    encoder_used = create_video(frame_pairs, output_path, fps)

    print(f"Input folder: {input_dir}")
    print(f"Matched frames: {len(frame_pairs)}")
    print(f"Encoder: {encoder_used}")
    print(f"Output video: {output_path}")

if __name__ == "__main__":
    try:
        parser = argparse.ArgumentParser()
        parser.add_argument("input_folder", nargs="?", default="ship_2026-05-09-21-38-22")
        # parser.add_argument("input_folder", nargs="?", default="treehill_2026-05-14-20-40-26/orbit")
        parser.add_argument("--fps", type=int, default=30)
        parser.add_argument("--mode", choices=["compare", "pred"], default="compare")
        parser.add_argument("--suffix", default=None)
        args = parser.parse_args()
        main(input_folder=args.input_folder, fps=args.fps, mode=args.mode, suffix=args.suffix)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
