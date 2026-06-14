#!/usr/bin/env python3
"""
BhuMe Take-Home: Per-plot placement-error detection and correction.

Key improvement over baseline: Inverse Distance Weighting (IDW) shift prior.
Instead of one global median shift for all plots, each plot gets a spatially-
interpolated prior from the example truths — plots near truth X get X's shift,
plots far from all truths get the weighted average. This handles far-away plots
and plots in regions of the village with a different local offset.

Run:
    python3 updated.py
"""

from __future__ import annotations

import statistics
import sys
import warnings
from pathlib import Path
from typing import Optional

import geopandas as gpd
import numpy as np
import rasterio
import scipy.ndimage
from pyproj import Transformer
from rasterio.features import rasterize as rio_rasterize
from rasterio.transform import from_bounds as affine_from_bounds
from rasterio.windows import from_bounds as win_from_bounds
from scipy.ndimage import zoom as ndimage_zoom
from scipy.signal import fftconvolve
from shapely.affinity import translate as shp_translate
from shapely.geometry import mapping
from shapely.ops import transform as shp_transform

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).parent / "bhume-starter-kit"))
from bhume import load, patch_for_plot, score, write_predictions
from bhume.geo import geom_to_imagery_crs, open_imagery

# ── Tunable constants ─────────────────────────────────────────────────────────

VILLAGE_DIR = ( Path(__file__).parent / "bhume-starter-kit" / "data" / "vadnerbhairav" )   # adjust if data lives elsewhere
print("VILLAGE_DIR =", VILLAGE_DIR) 
print("EXISTS =", VILLAGE_DIR.exists()) 
print( "INPUT EXISTS=", (VILLAGE_DIR / "input.geojson").exists() )
print("VILLAGE_DIR =", VILLAGE_DIR)
print("Exists =", VILLAGE_DIR.exists())
print("input =", (VILLAGE_DIR/"input.geojson").exists())
print("imagery =", (VILLAGE_DIR/"imagery.tif").exists())
print("boundaries =", (VILLAGE_DIR/"boundaries.tif").exists())
print("truths =", (VILLAGE_DIR/"example_truths.geojson").exists())

PAD_M           = 60
SEARCH_RADIUS_M = 28    # metres half-width around local IDW prior

AREA_RATIO_MIN  = 0.65
AREA_RATIO_MAX  = 1.55

CONF_THRESHOLD  = 0.25
SNR_SCALE       = 3.0

W_SNR   = 0.35
W_AREA  = 0.25
W_SHIFT = 0.25
W_EDGE  = 0.15

# IDW power: higher → nearer truths dominate more strongly
IDW_POWER = 2.0
# Minimum distance (m) to avoid division by zero and over-weighting exact matches
IDW_EPSILON_M = 50.0


# ── UTM helpers ───────────────────────────────────────────────────────────────

def _utm_epsg(lon: float) -> str:
    return f"EPSG:{32600 + int((lon + 180) // 6) + 1}"


# ── IDW shift prior ───────────────────────────────────────────────────────────

def build_idw_table(village, utm: str) -> tuple[list, list]:
    """
    Pre-compute per-truth centroid positions and their shifts in UTM.
    Returns (truth_centroids_utm, truth_shifts_utm) for use in idw_shift_for_plot.

    truth_centroids_utm : list of (x, y) in UTM metres
    truth_shifts_utm    : list of (dx, dy) in UTM metres (official → truth)
    """
    off_u = village.plots.to_crs(utm)
    tru_u = village.example_truths.to_crs(utm)
    centroids = []
    shifts = []
    for pn in village.example_truths.index:
        if pn in off_u.index:
            o = off_u.loc[pn, "geometry"].centroid
            t = tru_u.loc[pn, "geometry"].centroid
            # Use the TRUTH centroid as anchor (already in correct position)
            centroids.append((t.x, t.y))
            shifts.append((t.x - o.x, t.y - o.y))
    return centroids, shifts


def idw_shift_for_plot(
    plot_geom,
    plots_utm,
    plot_id: str,
    truth_centroids_utm: list,
    truth_shifts_utm: list,
) -> tuple[float, float]:
    """
    Inverse Distance Weighted shift estimate for one plot.

    Each truth contributes its measured shift weighted by 1/dist^IDW_POWER,
    where dist is the distance from the current plot's centroid to the truth's
    (corrected) centroid. This smoothly interpolates across the village:

        - Plot next to truth_i  →  gets truth_i's shift almost exactly
        - Plot midway between truths  →  gets a blend of both shifts
        - Plot far from all truths  →  gets approximately the global average

    This is far better than the global median for plots in different parts of
    the village where the local digitisation error differs.
    """
    c = plots_utm.loc[plot_id, "geometry"].centroid
    weights = []
    for (tx, ty) in truth_centroids_utm:
        dist = np.hypot(c.x - tx, c.y - ty)
        weights.append(1.0 / (dist ** IDW_POWER + IDW_EPSILON_M ** IDW_POWER))
    total = sum(weights)
    dx = sum(w * s[0] for w, s in zip(weights, truth_shifts_utm)) / total
    dy = sum(w * s[1] for w, s in zip(weights, truth_shifts_utm)) / total
    return float(dx), float(dy)


# ── Edge / correlation helpers ─────────────────────────────────────────────────

def edge_map(image_rgb: np.ndarray, sigma: float = 1.5) -> np.ndarray:
    gray = image_rgb.mean(axis=2).astype(np.float32)
    sm = scipy.ndimage.gaussian_filter(gray, sigma=sigma)
    ex = scipy.ndimage.sobel(sm, axis=1)
    ey = scipy.ndimage.sobel(sm, axis=0)
    edges = np.hypot(ex, ey)
    mx = edges.max()
    return edges / mx if mx > 0 else edges


def boundary_ring(geom_3857, patch_bounds, shape) -> tuple[np.ndarray, float, float]:
    H, W = shape
    left, bottom, right, top = patch_bounds
    tf = affine_from_bounds(left, bottom, right, top, W, H)
    filled = rio_rasterize(
        [(mapping(geom_3857), 1)],
        out_shape=(H, W),
        transform=tf,
        fill=0,
        dtype="uint8",
    )
    filled_bool = filled.astype(bool)
    ring = (scipy.ndimage.binary_dilation(filled_bool) ^ filled_bool).astype(np.float32)
    pw = (right - left) / W
    ph = (top - bottom) / H
    return ring, pw, ph


def read_boundaries_patch(src_b, patch_bounds: tuple, target_shape: tuple) -> np.ndarray | None:
    if src_b is None:
        return None
    left, bottom, right, top = patch_bounds
    dl, db, dr, dt = src_b.bounds
    l_c = max(left, dl); b_c = max(bottom, db)
    r_c = min(right, dr); t_c = min(top, dt)
    if r_c <= l_c or t_c <= b_c:
        return None
    try:
        window = win_from_bounds(l_c, b_c, r_c, t_c, src_b.transform)
        bdata = src_b.read(1, window=window)
    except Exception:
        return None
    if bdata.shape[0] < 2 or bdata.shape[1] < 2:
        return None
    bdata_f = bdata.astype(np.float32) / 255.0
    H, W = target_shape
    H_b, W_b = bdata_f.shape
    if (H_b, W_b) != (H, W):
        bdata_f = ndimage_zoom(bdata_f, (H / H_b, W / W_b), order=1)
    return bdata_f


def _norm01(arr: np.ndarray) -> np.ndarray:
    lo, hi = arr.min(), arr.max()
    return (arr - lo) / (hi - lo + 1e-8)


# ── Per-plot shift estimation ──────────────────────────────────────────────────

def estimate_shift(
    patch,
    geom_4326,
    src,
    local_dx_3857: float,
    local_dy_3857: float,
    src_b=None,
) -> tuple[float, float, dict]:
    """
    FFT cross-correlation constrained to ±SEARCH_RADIUS_M around local_dx/dy.
    local_dx/dy comes from IDW interpolation, so far-away plots use a
    region-appropriate prior rather than the global village median.
    """
    H, W = patch.image.shape[:2]

    edges = edge_map(patch.image)
    geom_3857 = geom_to_imagery_crs(src, geom_4326)
    ring, pw, ph = boundary_ring(geom_3857, patch.bounds, (H, W))

    fallback = (local_dx_3857, local_dy_3857, {
        "snr": 0.0,
        "shift_diff_m": 0.0,
        "edge_mean": float(edges.mean()),
        "reason": "tiny_boundary",
    })

    if ring.sum() < 4:
        return fallback

    # Signal 1: Sobel imagery edges
    corr_img = fftconvolve(edges, ring[::-1, ::-1], mode="same")

    # Signal 2: boundaries.tif (independent detector, different failure modes)
    bdata = read_boundaries_patch(src_b, patch.bounds, (H, W))
    if bdata is not None and bdata.max() > 0:
        corr_bnd = fftconvolve(bdata, ring[::-1, ::-1], mode="same")
        corr = 0.6 * _norm01(corr_img) + 0.4 * _norm01(corr_bnd)
    else:
        corr = corr_img

    # Search window centred on IDW local prior
    cx_search = int(W // 2 + round(local_dx_3857 / pw))
    cy_search = int(H // 2 - round(local_dy_3857 / ph))
    sx = max(1, round(SEARCH_RADIUS_M / pw))
    sy = max(1, round(SEARCH_RADIUS_M / ph))

    r0 = max(0, cy_search - sy)
    r1 = min(H, cy_search + sy + 1)
    c0 = max(0, cx_search - sx)
    c1 = min(W, cx_search + sx + 1)

    search_region = corr[r0:r1, c0:c1]
    if search_region.size == 0:
        return fallback

    local_peak = np.unravel_index(search_region.argmax(), search_region.shape)
    r_peak = r0 + local_peak[0]
    c_peak = c0 + local_peak[1]
    peak_val = float(corr[r_peak, c_peak])

    mean_s = float(search_region.mean())
    std_s  = float(search_region.std())
    snr = (peak_val - mean_s) / (std_s + 1e-6)

    # Wall-hugging guard: peak at the window edge means the real peak is
    # outside the window — fall back to the IDW prior rather than using
    # a wall-clipped spurious peak.
    WALL_MARGIN = 2
    if (r_peak <= r0 + WALL_MARGIN or r_peak >= r1 - 1 - WALL_MARGIN or
            c_peak <= c0 + WALL_MARGIN or c_peak >= c1 - 1 - WALL_MARGIN):
        return local_dx_3857, local_dy_3857, {
            "snr": snr * 0.5,
            "shift_diff_m": 0.0,
            "edge_mean": float(edges.mean()),
        }

    dc = c_peak - W // 2
    dr = r_peak - H // 2
    dx_found = dc * pw
    dy_found = -dr * ph

    shift_diff = float(np.hypot(dx_found - local_dx_3857, dy_found - local_dy_3857))

    return dx_found, dy_found, {
        "snr": snr,
        "shift_diff_m": shift_diff,
        "edge_mean": float(edges.mean()),
    }


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    village = load(VILLAGE_DIR)
    print(f"Loaded {village.slug}: {len(village.plots)} plots, "
          f"{len(village.example_truths)} example truths")

    # ── UTM & 3857 setup ──────────────────────────────────────────────────────
    lon0 = village.example_truths.geometry.iloc[0].centroid.x
    lat0 = village.example_truths.geometry.iloc[0].centroid.y
    utm_crs = _utm_epsg(lon0)
    scale_3857 = 1.0 / np.cos(np.radians(lat0))   # UTM m → 3857 m conversion

    # Global median (used only for reporting; IDW is used per-plot)
    off_u = village.plots.to_crs(utm_crs)
    tru_u = village.example_truths.to_crs(utm_crs)
    dxs, dys = [], []
    for pn in village.example_truths.index:
        if pn in off_u.index:
            o = off_u.loc[pn, "geometry"].centroid
            t = tru_u.loc[pn, "geometry"].centroid
            dxs.append(t.x - o.x); dys.append(t.y - o.y)
    gdx_global = statistics.median(dxs) * scale_3857
    gdy_global = statistics.median(dys) * scale_3857
    print(f"Global median (UTM): dx={statistics.median(dxs):+.1f} m  dy={statistics.median(dys):+.1f} m")
    print(f"Shift std:            dx_std={np.std(dxs):.1f} m  dy_std={np.std(dys):.1f} m")
    print("(IDW will use per-plot spatial interpolation instead of global median)")

    # ── Pre-compute IDW table ─────────────────────────────────────────────────
    truth_centroids_utm, truth_shifts_utm = build_idw_table(village, utm_crs)

    # ── Reprojection helpers ──────────────────────────────────────────────────
    to_3857 = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
    to_4326 = Transformer.from_crs("EPSG:3857", "EPSG:4326", always_xy=True)

    def geom_to_3857(g):
        return shp_transform(lambda xs, ys, z=None: to_3857.transform(xs, ys), g)

    def geom_to_4326(g):
        return shp_transform(lambda xs, ys, z=None: to_4326.transform(xs, ys), g)

    # ── Per-plot loop ─────────────────────────────────────────────────────────
    rows = []
    total = len(village.plots)
    plots_utm = village.plots.to_crs(utm_crs)

    src_b = rasterio.open(village.boundaries_path) if village.boundaries_path else None
    try:
        with open_imagery(village.imagery_path) as src:
            for i, (pn, row_data) in enumerate(village.plots.iterrows()):
                if i % 250 == 0:
                    print(f"  [{i:4d}/{total}] processing ...")

                geom: object = row_data.geometry
                map_area = float(row_data.get("map_area_sqm") or 0.0)
                rec_area = float(row_data.get("recorded_area_sqm") or 0.0)

                # a) Area ratio check — drawn/recorded far from 1.0 → shape problem,
                #    not a placement error; cross-correlation cannot fix it.
                ratio: Optional[float] = None
                if rec_area > 0 and map_area > 0:
                    ratio = map_area / rec_area

                if ratio is not None and not (AREA_RATIO_MIN <= ratio <= AREA_RATIO_MAX):
                    rows.append({
                        "plot_number": pn,
                        "status": "flagged",
                        "geometry": geom,
                        "method_note": f"area_ratio={ratio:.2f} → area_error",
                    })
                    continue

                # b) IDW local prior for this plot — accounts for spatial variation
                #    in the digitisation error across the village.
                try:
                    dx_idw_utm, dy_idw_utm = idw_shift_for_plot(
                        geom, plots_utm, pn, truth_centroids_utm, truth_shifts_utm
                    )
                    local_dx = dx_idw_utm * scale_3857
                    local_dy = dy_idw_utm * scale_3857
                except Exception:
                    local_dx, local_dy = gdx_global, gdy_global

                # c–f) Cross-correlation alignment around local IDW prior
                try:
                    patch = patch_for_plot(src, geom, pad_m=PAD_M)
                    dx_found, dy_found, dbg = estimate_shift(
                        patch, geom, src, local_dx, local_dy, src_b=src_b
                    )

                    # Confidence: four independent signals
                    snr_score   = float(np.clip(dbg["snr"] / SNR_SCALE, 0.0, 1.0))
                    area_score  = float(max(0.0, 1.0 - abs((ratio or 1.0) - 1.0) * 3.0))
                    # Quadratic penalty: found shift far from local prior → low confidence
                    _sdiff_norm = dbg["shift_diff_m"] / SEARCH_RADIUS_M
                    shift_score = float(max(0.0, 1.0 - _sdiff_norm ** 2))
                    edge_score  = float(np.clip(dbg["edge_mean"] * 5.0, 0.0, 1.0))

                    confidence = (
                        W_SNR   * snr_score
                        + W_AREA  * area_score
                        + W_SHIFT * shift_score
                        + W_EDGE  * edge_score
                    )

                    if confidence < CONF_THRESHOLD:
                        rows.append({
                            "plot_number": pn,
                            "status": "flagged",
                            "geometry": geom,
                            "method_note": (
                                f"conf={confidence:.2f} snr={dbg['snr']:.1f} "
                                f"shift_diff={dbg['shift_diff_m']:.1f}m"
                            ),
                        })
                    else:
                        geom_shifted = geom_to_4326(
                            shp_translate(geom_to_3857(geom), dx_found, dy_found)
                        )
                        rows.append({
                            "plot_number": pn,
                            "status": "corrected",
                            "confidence": round(confidence, 3),
                            "geometry": geom_shifted,
                            "method_note": (
                                f"xcorr dx={dx_found:.1f}m dy={dy_found:.1f}m "
                                f"snr={dbg['snr']:.1f} conf={confidence:.2f}"
                            ),
                        })

                except Exception as exc:
                    rows.append({
                        "plot_number": pn,
                        "status": "flagged",
                        "geometry": geom,
                        "method_note": f"error: {exc}",
                    })
    finally:
        if src_b is not None:
            src_b.close()

    # ── Write & score ─────────────────────────────────────────────────────────
    preds = gpd.GeoDataFrame(rows, crs="EPSG:4326")
    n_corr = int((preds["status"] == "corrected").sum())
    n_flag = int((preds["status"] == "flagged").sum())
    print(f"\nPredictions: {n_corr} corrected, {n_flag} flagged  (total={total})")

    out_path = write_predictions(VILLAGE_DIR / "predictions.geojson", preds)
    print(f"Saved → {out_path}")

    sc = score(preds, village)
    print(f"\n{sc}")


if __name__ == "__main__":
    main()
