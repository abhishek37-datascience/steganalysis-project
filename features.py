"""
features.py (V3) - Steganalysis features (Residual + GLCM + DCT), LSB-sensitive.

Core families (as locked):
1) Noise residual features:
   - median-filter residual stats + hist + entropy
   - enhanced LSB-plane statistics (for LSB stego): co-occurrences, transitions, entropy, chi-square pairs, block-chi2 stats
2) Texture features (GLCM):
   - on luminance
   - on luminance residual (more sensitive)
3) Frequency features (DCT):
   - DCT stats on image per RGB channel
   - DCT stats on residual per RGB channel

Important:
- Uses preprocess preview (uint8) so LSB analysis is exact (no float rounding artifacts).
- Uses ROI-only (removes padding created by pad_noscale).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Any, List, Tuple, Union
from pathlib import Path
import numpy as np

from src.preprocess import PreprocessConfig, preprocess_path

try:
    from scipy.ndimage import median_filter
    from scipy.fftpack import dct
except Exception as e:
    raise ImportError("scipy required (median_filter + DCT). Install: pip install scipy") from e


@dataclass(frozen=True)
class FeatureConfig:
    # residual
    residual_median_ksize: int = 3
    residual_hist_bins: int = 16
    residual_hist_range: Tuple[float, float] = (-0.25, 0.25)

    # GLCM
    glcm_levels: int = 32
    glcm_distance: int = 1
    glcm_angles: Tuple[Tuple[int, int], ...] = (
        (0, 1), (-1, 1), (-1, 0), (-1, -1)
    )

    # DCT bands
    dct_low: int = 8
    dct_mid: int = 32
    dct_high: int = 96

    # LSB block chi2
    chi2_block: int = 25  # 150x150 -> 25 gives 6x6 blocks + remainder handled by cropping


def _safe_stats(x: np.ndarray, eps: float = 1e-8) -> Dict[str, float]:
    x = x.astype(np.float32, copy=False)
    mu = float(x.mean())
    std = float(x.std())
    var = float(x.var())
    if std < eps:
        skew = 0.0
        kurt = -3.0
    else:
        z = (x - mu) / (std + eps)
        skew = float((z ** 3).mean())
        kurt = float((z ** 4).mean() - 3.0)
    energy = float((x * x).mean())
    abs_mean = float(np.abs(x).mean())
    return {"mean": mu, "std": std, "var": var, "skew": skew, "kurt": kurt, "energy": energy, "abs_mean": abs_mean}


def _entropy_from_hist(hist: np.ndarray, eps: float = 1e-12) -> float:
    p = hist.astype(np.float64, copy=False)
    p = p / (p.sum() + eps)
    return float(-(p * np.log2(p + eps)).sum())


def _dct2(x: np.ndarray) -> np.ndarray:
    # x float32
    return dct(dct(x, axis=0, norm="ortho"), axis=1, norm="ortho")


def _glcm_matrix(q: np.ndarray, levels: int, dr: int, dc: int) -> np.ndarray:
    H, W = q.shape

    if dr >= 0:
        r0 = slice(0, H - dr)
        r1 = slice(dr, H)
    else:
        r0 = slice(-dr, H)
        r1 = slice(0, H + dr)

    if dc >= 0:
        c0 = slice(0, W - dc)
        c1 = slice(dc, W)
    else:
        c0 = slice(-dc, W)
        c1 = slice(0, W + dc)

    a = q[r0, c0].ravel()
    b = q[r1, c1].ravel()

    idx = a.astype(np.int32) * levels + b.astype(np.int32)
    mat = np.bincount(idx, minlength=levels * levels).reshape(levels, levels).astype(np.float64)
    mat = mat + mat.T
    return mat


def _glcm_props(P: np.ndarray, eps: float = 1e-12) -> Dict[str, float]:
    levels = P.shape[0]
    i = np.arange(levels).reshape(-1, 1)
    j = np.arange(levels).reshape(1, -1)

    contrast = float(((i - j) ** 2 * P).sum())
    homogeneity = float((P / (1.0 + np.abs(i - j))).sum())
    energy = float((P * P).sum())

    Pi = P.sum(axis=1, keepdims=True)
    Pj = P.sum(axis=0, keepdims=True)
    mui = float((i * Pi).sum())
    muj = float((j * Pj).sum())
    si = float(np.sqrt(((i - mui) ** 2 * Pi).sum()))
    sj = float(np.sqrt(((j - muj) ** 2 * Pj).sum()))
    denom = (si * sj) + eps
    corr = float((((i - mui) * (j - muj) * P).sum()) / denom)

    return {"contrast": contrast, "homogeneity": homogeneity, "energy": energy, "correlation": corr}


def residual_features(img01: np.ndarray, cfg: FeatureConfig) -> Tuple[np.ndarray, List[str]]:
    den = median_filter(img01, size=cfg.residual_median_ksize)
    res = img01 - den

    stats = _safe_stats(res)
    lo, hi = cfg.residual_hist_range
    res_clip = np.clip(res, lo, hi)
    hist, _ = np.histogram(res_clip, bins=cfg.residual_hist_bins, range=(lo, hi), density=True)
    ent = _entropy_from_hist(hist)

    feats = [
        stats["mean"], stats["std"], stats["var"], stats["skew"], stats["kurt"],
        stats["energy"], stats["abs_mean"], ent
    ]
    names = [
        "res_mean","res_std","res_var","res_skew","res_kurt",
        "res_energy","res_abs_mean","res_entropy"
    ]

    for i in range(cfg.residual_hist_bins):
        feats.append(float(hist[i]))
        names.append(f"res_hist_{i:02d}")

    return np.array(feats, dtype=np.float32), names


def _chi2_pairs_uint8(x: np.ndarray) -> float:
    # chi-square between counts of (2k) and (2k+1)
    counts = np.bincount(x.ravel(), minlength=256).astype(np.float64)
    even = counts[0::2]
    odd = counts[1::2]
    chi2 = float(np.sum((even - odd) ** 2 / (even + odd + 1e-12)))
    return chi2


def lsb_enhanced_features(img_u8: np.ndarray, cfg: FeatureConfig) -> Tuple[np.ndarray, List[str]]:
    """
    Enhanced LSB-plane features for LSB replacement detection.
    img_u8: uint8 (H,W)
    """
    lsb = (img_u8 & 1).astype(np.uint8)

    ones = float(lsb.mean())

    # neighbor sameness + transitions
    same_h = float((lsb[:, 1:] == lsb[:, :-1]).mean())
    same_v = float((lsb[1:, :] == lsb[:-1, :]).mean())
    trans_h = float((lsb[:, 1:] != lsb[:, :-1]).mean())
    trans_v = float((lsb[1:, :] != lsb[:-1, :]).mean())

    # co-occurrence counts for bit pairs (00,01,10,11) horizontally and vertically
    def cooc_pairs(a, b):
        # a,b uint8 same shape
        code = (a.astype(np.uint8) << 1) | b.astype(np.uint8)  # 0..3
        c = np.bincount(code.ravel(), minlength=4).astype(np.float64)
        c = c / (c.sum() + 1e-12)
        return c  # 4

    h_cooc = cooc_pairs(lsb[:, :-1], lsb[:, 1:])
    v_cooc = cooc_pairs(lsb[:-1, :], lsb[1:, :])

    lsb_hist = np.bincount(lsb.ravel(), minlength=2).astype(np.float64)
    lsb_ent = _entropy_from_hist(lsb_hist)

    chi2_global = _chi2_pairs_uint8(img_u8)

    # block-wise chi2 stats (captures local embedding distribution)
    bs = int(cfg.chi2_block)
    H, W = img_u8.shape
    Hc = (H // bs) * bs
    Wc = (W // bs) * bs
    crop = img_u8[:Hc, :Wc]
    chi2_blocks = []
    for r in range(0, Hc, bs):
        for c in range(0, Wc, bs):
            block = crop[r:r+bs, c:c+bs]
            chi2_blocks.append(_chi2_pairs_uint8(block))
    chi2_blocks = np.array(chi2_blocks, dtype=np.float64)
    chi2_mean = float(chi2_blocks.mean())
    chi2_std = float(chi2_blocks.std())
    chi2_p90 = float(np.percentile(chi2_blocks, 90))
    chi2_max = float(chi2_blocks.max())

    feats = [
        ones, lsb_ent,
        same_h, same_v, trans_h, trans_v,
        float(h_cooc[0]), float(h_cooc[1]), float(h_cooc[2]), float(h_cooc[3]),
        float(v_cooc[0]), float(v_cooc[1]), float(v_cooc[2]), float(v_cooc[3]),
        chi2_global,
        chi2_mean, chi2_std, chi2_p90, chi2_max
    ]
    names = [
        "lsb_ones_ratio","lsb_entropy",
        "lsb_same_h","lsb_same_v","lsb_trans_h","lsb_trans_v",
        "lsb_h00","lsb_h01","lsb_h10","lsb_h11",
        "lsb_v00","lsb_v01","lsb_v10","lsb_v11",
        "lsb_chi2_pairs",
        "lsb_chi2_blk_mean","lsb_chi2_blk_std","lsb_chi2_blk_p90","lsb_chi2_blk_max"
    ]
    return np.array(feats, dtype=np.float32), names


def dct_features(img01: np.ndarray, cfg: FeatureConfig, prefix: str) -> Tuple[np.ndarray, List[str]]:
    C = _dct2(img01.astype(np.float32, copy=False))
    A = np.abs(C)

    lo = cfg.dct_low
    mid = cfg.dct_mid
    hi = cfg.dct_high

    low = A[:lo, :lo]
    midb = A[lo:mid, lo:mid]
    high = A[mid:hi, mid:hi]

    def band_stats(b, nm):
        s = _safe_stats(b)
        p90 = float(np.percentile(b, 90))
        feats = [s["mean"], s["std"], s["energy"], p90]
        names = [f"{prefix}_dct_{nm}_mean", f"{prefix}_dct_{nm}_std", f"{prefix}_dct_{nm}_energy", f"{prefix}_dct_{nm}_p90"]
        return feats, names

    feats, names = [], []
    for b, nm in [(low,"low"), (midb,"mid"), (high,"high")]:
        f, n = band_stats(b, nm)
        feats += f; names += n

    A2 = A.copy()
    A2[0,0] = 0.0
    g = _safe_stats(A2)
    feats += [g["mean"], g["std"], g["energy"], g["abs_mean"]]
    names += [f"{prefix}_dct_global_mean", f"{prefix}_dct_global_std", f"{prefix}_dct_global_energy", f"{prefix}_dct_global_abs_mean"]

    return np.array(feats, dtype=np.float32), names


def glcm_features(img01: np.ndarray, cfg: FeatureConfig, prefix: str) -> Tuple[np.ndarray, List[str]]:
    img_u8 = (img01 * 255.0).clip(0, 255).astype(np.uint8)
    L = cfg.glcm_levels
    q = (img_u8.astype(np.float32) * (L - 1) / 255.0).round().astype(np.uint8)

    props_list = []
    for (dr, dc) in cfg.glcm_angles:
        mat = _glcm_matrix(q, L, dr * cfg.glcm_distance, dc * cfg.glcm_distance)
        P = mat / (mat.sum() + 1e-12)
        props_list.append(_glcm_props(P))

    keys = ["contrast", "correlation", "energy", "homogeneity"]
    feats, names = [], []
    for k in keys:
        vals = np.array([p[k] for p in props_list], dtype=np.float64)
        feats.append(float(vals.mean()))
        feats.append(float(vals.std()))
        names.append(f"{prefix}_glcm_{k}_mean")
        names.append(f"{prefix}_glcm_{k}_std")

    return np.array(feats, dtype=np.float32), names


def extract_features_from_path(
    image_path: Union[str, Path],
    pp_cfg: PreprocessConfig = PreprocessConfig(
        target_size=(256, 256),
        grayscale=False,
        resize_mode="pad_noscale",
        normalize="0_1",
        return_uint8_preview=True
    ),
    feat_cfg: FeatureConfig = FeatureConfig(),
    use_roi_only: bool = True
) -> Tuple[np.ndarray, List[str], Dict[str, Any]]:

    out = preprocess_path(image_path, cfg=pp_cfg, compute_hash=False)
    meta = out["meta"]

    x01 = out["x"]             # float32 (H,W,3) in [0,1]
    x_u8 = out["preview"]      # uint8   (H,W,3)

    if x01.ndim != 3 or x01.shape[2] != 3:
        raise ValueError(f"Expected RGB (H,W,3), got {x01.shape}")

    # ROI removal (remove padding)
    if use_roi_only:
        ow, oh = meta["original_size"]
        tw, th = meta["final_size"]
        left = (tw - ow) // 2
        top = (th - oh) // 2
        x01 = x01[top:top+oh, left:left+ow, :]
        x_u8 = x_u8[top:top+oh, left:left+ow, :]

    feats_all: List[np.ndarray] = []
    names_all: List[str] = []

    # per-channel: residual + enhanced LSB + DCT(image) + DCT(residual)
    for ch, ch_name in enumerate(["R","G","B"]):
        ch01 = x01[:, :, ch]
        chu8 = x_u8[:, :, ch]

        # residual on channel
        f_res, n_res = residual_features(ch01, feat_cfg)
        # LSB enhanced on channel (uint8 exact)
        f_lsb, n_lsb = lsb_enhanced_features(chu8, feat_cfg)
        # DCT on channel
        f_dct, n_dct = dct_features(ch01, feat_cfg, prefix=f"{ch_name}")
        # DCT on residual
        den = median_filter(ch01, size=feat_cfg.residual_median_ksize)
        res = (ch01 - den).astype(np.float32)
        f_rdct, n_rdct = dct_features(res, feat_cfg, prefix=f"{ch_name}_res")

        feats_all.append(np.concatenate([f_res, f_lsb, f_dct, f_rdct], axis=0))
        names_all += [f"{ch_name}_{n}" for n in (n_res + n_lsb)] + n_dct + n_rdct

    # luminance + luminance residual GLCM
    lum = (0.299 * x01[:, :, 0] + 0.587 * x01[:, :, 1] + 0.114 * x01[:, :, 2]).astype(np.float32)
    f_glcm, n_glcm = glcm_features(lum, feat_cfg, prefix="L")
    feats_all.append(f_glcm); names_all += n_glcm

    denL = median_filter(lum, size=feat_cfg.residual_median_ksize)
    resL = (lum - denL).astype(np.float32)
    f_glcm_r, n_glcm_r = glcm_features(resL, feat_cfg, prefix="L_res")
    feats_all.append(f_glcm_r); names_all += n_glcm_r

    feats = np.concatenate(feats_all, axis=0).astype(np.float32)
    return feats, names_all, meta
