"""
preprocess.py
Robust preprocessing for image steganalysis.

Key improvement for steganalysis:
- resize_mode="pad_noscale" keeps original pixels intact (no interpolation).
  This is critical for detecting LSB stego artifacts.

Modes:
- "stretch"      : resize directly (can destroy stego noise; not recommended here)
- "pad"          : scale + pad (can destroy stego noise; not recommended for LSB)
- "crop"         : scale + crop (can destroy stego noise)
- "pad_noscale"  : NO scaling. Only pad or center-crop (recommended for LSB).

Outputs:
- grayscale or RGB
- float32
- normalized: "0_1" / "-1_1" / "zscore" / "none"
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Any, Iterable, List, Optional, Tuple, Union
import hashlib
import numpy as np
from PIL import Image, ImageOps
from concurrent.futures import ThreadPoolExecutor, as_completed


@dataclass(frozen=True)
class PreprocessConfig:
    target_size: Tuple[int, int] = (256, 256)
    grayscale: bool = True
    resize_mode: str = "pad_noscale"  # "stretch" | "pad" | "crop" | "pad_noscale"
    pad_value: int = 0
    interpolation: int = Image.BICUBIC
    normalize: str = "0_1"  # "0_1" | "-1_1" | "zscore" | "none"
    clip: bool = True
    return_uint8_preview: bool = False


def _sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _ensure_mode(img: Image.Image, grayscale: bool) -> Image.Image:
    return img.convert("L") if grayscale else img.convert("RGB")


def _resize_stretch(img: Image.Image, target_w: int, target_h: int, interp: int) -> Image.Image:
    return img.resize((target_w, target_h), resample=interp)


def _resize_pad(img: Image.Image, target_w: int, target_h: int, interp: int, pad_value: int) -> Image.Image:
    # Keep aspect ratio, then pad to target (USES scaling)
    w, h = img.size
    if w == 0 or h == 0:
        raise ValueError("Invalid image with zero dimension.")

    scale = min(target_w / w, target_h / h)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))

    img_resized = img.resize((new_w, new_h), resample=interp)

    if img_resized.mode == "L":
        canvas = Image.new("L", (target_w, target_h), color=int(pad_value))
    else:
        canvas = Image.new("RGB", (target_w, target_h), color=(int(pad_value),) * 3)

    left = (target_w - new_w) // 2
    top = (target_h - new_h) // 2
    canvas.paste(img_resized, (left, top))
    return canvas


def _resize_crop(img: Image.Image, target_w: int, target_h: int, interp: int) -> Image.Image:
    # Keep aspect ratio, scale to cover, then center crop (USES scaling)
    w, h = img.size
    if w == 0 or h == 0:
        raise ValueError("Invalid image with zero dimension.")

    scale = max(target_w / w, target_h / h)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))

    img_resized = img.resize((new_w, new_h), resample=interp)

    left = (new_w - target_w) // 2
    top = (new_h - target_h) // 2
    right = left + target_w
    bottom = top + target_h
    return img_resized.crop((left, top, right, bottom))


def _pad_noscale(img: Image.Image, target_w: int, target_h: int, pad_value: int) -> Image.Image:
    """
    NO scaling.
    If image is bigger than target -> center crop.
    If image is smaller than target -> center pad.
    """
    w, h = img.size
    if w == 0 or h == 0:
        raise ValueError("Invalid image with zero dimension.")

    # Center crop if needed
    if w > target_w or h > target_h:
        left = max(0, (w - target_w) // 2)
        top = max(0, (h - target_h) // 2)
        right = left + min(target_w, w)
        bottom = top + min(target_h, h)
        img = img.crop((left, top, right, bottom))
        w, h = img.size

    # Pad if needed
    if img.mode == "L":
        canvas = Image.new("L", (target_w, target_h), color=int(pad_value))
    else:
        canvas = Image.new("RGB", (target_w, target_h), color=(int(pad_value),) * 3)

    left = (target_w - w) // 2
    top = (target_h - h) // 2
    canvas.paste(img, (left, top))
    return canvas


def _normalize(arr: np.ndarray, method: str, clip: bool) -> np.ndarray:
    if method == "none":
        out = arr
    elif method == "0_1":
        out = arr / 255.0
    elif method == "-1_1":
        out = (arr / 127.5) - 1.0
    elif method == "zscore":
        mu = float(arr.mean())
        sigma = float(arr.std())
        sigma = sigma if sigma > 1e-6 else 1.0
        out = (arr - mu) / sigma
    else:
        raise ValueError(f"Unknown normalize method: {method}")

    if clip and method in ("0_1", "-1_1"):
        if method == "0_1":
            out = np.clip(out, 0.0, 1.0)
        else:
            out = np.clip(out, -1.0, 1.0)

    return out.astype(np.float32, copy=False)


def preprocess_image(img: Image.Image, cfg: PreprocessConfig = PreprocessConfig()) -> Dict[str, Any]:
    img = ImageOps.exif_transpose(img)

    original_mode = img.mode
    original_size = img.size

    img = _ensure_mode(img, cfg.grayscale)

    target_w, target_h = cfg.target_size

    if cfg.resize_mode == "stretch":
        img = _resize_stretch(img, target_w, target_h, cfg.interpolation)
    elif cfg.resize_mode == "pad":
        img = _resize_pad(img, target_w, target_h, cfg.interpolation, cfg.pad_value)
    elif cfg.resize_mode == "crop":
        img = _resize_crop(img, target_w, target_h, cfg.interpolation)
    elif cfg.resize_mode == "pad_noscale":
        img = _pad_noscale(img, target_w, target_h, cfg.pad_value)
    else:
        raise ValueError(f"Unknown resize_mode: {cfg.resize_mode}")

    arr_u8 = np.array(img, dtype=np.uint8)
    arr_f = _normalize(arr_u8.astype(np.float32), cfg.normalize, cfg.clip)

    meta = {
        "original_mode": original_mode,
        "original_size": original_size,
        "final_mode": img.mode,
        "final_size": img.size,
        "grayscale": cfg.grayscale,
        "resize_mode": cfg.resize_mode,
        "normalize": cfg.normalize,
    }

    out: Dict[str, Any] = {"x": arr_f, "meta": meta}
    if cfg.return_uint8_preview:
        out["preview"] = arr_u8
    return out


def preprocess_path(image_path: Union[str, Path], cfg: PreprocessConfig = PreprocessConfig(), compute_hash: bool = False) -> Dict[str, Any]:
    p = Path(image_path)
    if not p.exists():
        raise FileNotFoundError(str(p))

    with Image.open(p) as im:
        data = preprocess_image(im, cfg)

    data["path"] = str(p)
    if compute_hash:
        data["file_hash"] = _sha256_file(p)
    return data


def preprocess_many(paths: Iterable[Union[str, Path]], cfg: PreprocessConfig = PreprocessConfig(), num_workers: int = 8, compute_hash: bool = False):
    paths_list = [str(Path(p)) for p in paths]
    successes: List[Dict[str, Any]] = []
    failures: List[Dict[str, Any]] = []

    with ThreadPoolExecutor(max_workers=max(1, int(num_workers))) as ex:
        fut_to_path = {ex.submit(preprocess_path, p, cfg, compute_hash): p for p in paths_list}
        for fut in as_completed(fut_to_path):
            p = fut_to_path[fut]
            try:
                successes.append(fut.result())
            except Exception as e:
                failures.append({"path": p, "error": str(e)})

    return successes, failures
