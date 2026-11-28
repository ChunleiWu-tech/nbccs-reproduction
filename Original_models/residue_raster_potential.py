# -*- coding: utf-8 -*-
"""
NBCCS per-pixel CO2 potential (t CO2 / pixel) — Final (单位修正·严谨)
- 输入：各品类干基质量栅格（默认单位 t/像元）。支持“按品类缩放”，用于把“万吨/像元”等换算为 t/像元。
- 自动对齐（最近邻，保总量）、nodata 安全、负值微小裁剪；可选密度→质量（t/ha、t/km²）。
- 输出：mean_co2_*.tif、mean_co2_TOTAL.tif、(MC) p05/p50/p95_*、CSV/XLSX 总量表。

重要：
1) 本版已将 other 设为乘以 10000（万吨→吨）。
2) 若某层是密度（t/ha 或 t/km²），在 DENSITY_FLAGS 中声明，代码将先按像元面积转换为 t/像元，再应用 SCALE_FACTORS。
"""

import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling
from pathlib import Path
from math import erf

# ========= 用户配置 =========
TIF_PATHS = {
    "rice":   "mass_rice.tif",
    "wheat":  "mass_wheat.tif",
    "corn":   "mass_corn.tif",
    "other":  "mass_other.tif",     # 注意：此层原始单位为 “万吨/像元”
    "forest": "mass_forestry.tif",
}

# 1) 按品类缩放（把原始单位换算到 “t/像元”）
#    例如 “万吨/像元” → 乘以 10000；“kg/像元” → 乘以 0.001。
SCALE_FACTORS = {
    "other": 10000.0,   # 万吨/像元 → 吨/像元
    # 如需更多： "rice": 1.0, "wheat": 1.0, ...
}

# 2) 若某层不是质量/像元，而是密度（t/ha 或 t/km²），在此声明：
#    转换顺序：先密度→质量（按像元面积），再应用 SCALE_FACTORS。
DENSITY_FLAGS = {
    # 例：把某层当密度（t/ha）：
    # "other": ("t_per_ha", True)
}

# 3) 概率分布参数
CARBON_PARAMS = {  # (mean, sd, lo, hi)
    "straw":  (0.45, 0.015, 0.42, 0.48),
    "forest": (0.47, 0.015, 0.44, 0.50)
}
STORAGE_PARAMS = (0.95, 0.025, 0.90, 1.00)
CLIMATE_TRI_PARAMS = {
    "rice":   (0.91,  1.00, 1.056),
    "wheat":  (0.79,  1.00, 1.13 ),
    "corn":   (0.71,  1.00, 1.41 ),
    "other":  (0.85,  1.00, 1.15 ),
    "forest": (1.00,  1.11, 2.92 ),
}

CARBON_FACTOR = 3.66667
OUT_DIR = r"./out_mean_tifs_tri"

DO_MC_BANDS = True
MC_SAMPLES  = 10000
RNG_SEED    = 42
PREFER_TOTAL_MC_MEAN = True

# —— 重采样策略（保总量）——
RESAMPLING_DATA = Resampling.nearest
RESAMPLING_MASK = Resampling.nearest
OUTPUT_NODATA   = np.float32(-9999.0)
COMPRESS_CODEC  = "lzw"

# —— 负值容差（仅裁浮点噪声级别）——
NEG_TOL = 1e-6

# ========= 工具函数 =========
def truncated_normal_mean(mu, sigma, a, b):
    if sigma <= 0:
        return float(np.clip(mu, a, b))
    alpha = (a - mu) / sigma
    beta  = (b - mu) / sigma
    phi   = lambda x: np.exp(-0.5*x*x) / np.sqrt(2*np.pi)
    Phi   = lambda x: 0.5 * (1 + erf(x/np.sqrt(2)))
    Z = Phi(beta) - Phi(alpha)
    if Z <= 0:
        return float(np.clip(mu, a, b))
    return float(mu + (phi(alpha) - phi(beta)) * sigma / Z)

def tri_mean(a, m, b):
    return (a + m + b) / 3.0

def _is_projected_in_meters(crs):
    if crs is None:
        return False
    try:
        if hasattr(crs, "is_geographic") and crs.is_geographic:
            return False
        return True
    except Exception:
        return False

def _pixel_area_m2(transform):
    ax = abs(transform.a)
    ey = abs(transform.e)
    return float(ax * ey)

def _stats(arr, mask=None):
    if mask is not None:
        a = np.where(mask, np.nan, arr)
    else:
        a = arr
    valid = np.isfinite(a)
    v = a[valid]
    if v.size == 0:
        return dict(valid=0, summ=0.0, vmin=np.nan, vmax=np.nan, neg=0)
    return dict(valid=int(v.size), summ=float(np.nansum(v, dtype=np.float64)),
                vmin=float(np.nanmin(v)), vmax=float(np.nanmax(v)),
                neg=int(np.nansum(v < 0)))

def check_stack(paths_dict):
    print("=== 栅格预检 ===")
    ref = None
    for k, p in paths_dict.items():
        if not p:
            continue
        with rasterio.open(p) as src:
            meta = {
                "shape": (src.height, src.width),
                "crs": str(src.crs),
                "transform": tuple(np.round(list(src.transform)[:6], 9)),
                "nodata": src.nodata,
            }
            if ref is None:
                ref = meta
                print(f"[{k}] (参考) {meta}")
            else:
                same = (
                    meta["shape"] == ref["shape"] and
                    meta["crs"] == ref["crs"] and
                    meta["transform"] == ref["transform"]
                )
                print(f"[{k}] {meta}  {'OK' if same else 'MISMATCH'}")
    print("=== 预检结束 ===")

def load_stack(paths_dict):
    """
    读取并对齐栅格：与参考不一致则最近邻重投影/重采样（保总量）。
    Nodata 判定保守：优先使用 src.nodata；若未设置，仅屏蔽极端异常值（≤-1e19 或 ≥+1e19）。
    返回：
      arrays: dict[name] -> float32 ndarray（掩膜处已填 0）
      masks:  dict[name] -> bool ndarray（True=无效）
      profile: 参考输出 profile
      ref_crs, ref_transform
    """
    arrays, masks = {}, {}
    ref_profile = None
    ref_shape = None
    ref_transform = None
    ref_crs = None

    # 1) 参考
    for k, p in paths_dict.items():
        if not p:
            continue
        with rasterio.open(p) as src:
            ref_profile = src.profile.copy()
            ref_profile.update(dtype="float32", nodata=OUTPUT_NODATA, count=1, compress=COMPRESS_CODEC)
            ref_shape = (src.height, src.width)
            ref_transform = src.transform
            ref_crs = src.crs
            break
    if ref_profile is None:
        raise RuntimeError("TIF_PATHS 中没有可用的输入栅格。")

    # 2) 逐层加载/对齐 + 简要审计
    print("=== 对齐前审计（源尺度） ===")
    pre_audit = {}
    for k, p in paths_dict.items():
        if not p:
            continue
        with rasterio.open(p) as src:
            src_arr = src.read(1, masked=True)
            src_mask = src_arr.mask if np.ma.isMaskedArray(src_arr) else np.zeros((src.height, src.width), bool)
            src_data_raw = src_arr.filled(0.0).astype(np.float32)

            if src.nodata is not None:
                strong_mask = src_mask | np.isclose(src_data_raw, np.float32(src.nodata))
            else:
                strong_mask = src_mask | (src_data_raw <= -1e19) | (src_data_raw >= 1e19)

            s = _stats(src_data_raw, mask=strong_mask)
            pre_audit[k] = s
            print(f"[源层/{k}] valid={s['valid']:,} sum={s['summ']:.6f} "
                  f"min={s['vmin']:.6f} max={s['vmax']:.6f} neg={s['neg']}")

    # 3) 对齐
    for k, p in paths_dict.items():
        if not p:
            continue
        with rasterio.open(p) as src:
            src_arr = src.read(1, masked=True)
            src_mask = src_arr.mask if np.ma.isMaskedArray(src_arr) else np.zeros((src.height, src.width), bool)
            src_data_raw = src_arr.filled(0.0).astype(np.float32)

            if src.nodata is not None:
                strong_mask = src_mask | np.isclose(src_data_raw, np.float32(src.nodata))
                tmp_src_nodata = float(src.nodata)
            else:
                strong_mask = src_mask | (src_data_raw <= -1e19) | (src_data_raw >= 1e19)
                tmp_src_nodata = -9999.0

            src_data_for_reproj = src_data_raw.copy()
            src_data_for_reproj[strong_mask] = np.float32(tmp_src_nodata)

            needs_align = (
                (src.width  != ref_shape[1]) or
                (src.height != ref_shape[0]) or
                (src.transform != ref_transform) or
                (src.crs != ref_crs)
            )

            # ……前文保持不变……

            if needs_align:
                print(f"[align] '{k}' 网格不同，正在重投影到参考网格…")
                dst = np.empty(ref_shape, dtype=np.float32)
                dst.fill(OUTPUT_NODATA)
                reproject(
                    source=src_data_for_reproj,
                    destination=dst,
                    src_transform=src.transform,
                    src_crs=src.crs,
                    dst_transform=ref_transform,
                    dst_crs=ref_crs,
                    resampling=RESAMPLING_DATA,
                    src_nodata=tmp_src_nodata,
                    dst_nodata=float(OUTPUT_NODATA),
                    init_dest_nodata=True,
                )
                # 掩膜最近邻
                tmp_mask_u8 = strong_mask.astype(np.uint8)
                dst_mask_u8 = np.zeros(ref_shape, dtype=np.uint8)
                reproject(
                    source=tmp_mask_u8,
                    destination=dst_mask_u8,
                    src_transform=src.transform,
                    src_crs=src.crs,
                    dst_transform=ref_transform,
                    dst_crs=ref_crs,
                    resampling=RESAMPLING_MASK,
                    src_nodata=0,
                    dst_nodata=0,
                )
                arrays[k] = dst
                masks[k] = (dst_mask_u8.astype(bool) | np.isclose(dst, OUTPUT_NODATA))
            else:
                arrays[k] = src_data_raw
                masks[k] = strong_mask.copy()

            # —— 将负值按物理约束钳为 0，并记录审计 —— #
            neg_mask = arrays[k] < 0
            if neg_mask.any():
                cnt = int(neg_mask.sum())
                minv = float(arrays[k][neg_mask].min())
                print(f"[clip≥0] '{k}' 发现负值像元 {cnt} 个，最小值 {minv:.6f}，已全部钳为 0。")
                arrays[k][neg_mask] = 0.0
    # 4) 对齐后审计
    print("=== 对齐后审计（参考尺度，未做单位缩放/密度换算前）===")
    for k in arrays:
        s = _stats(arrays[k], mask=masks[k])
        print(f"[对齐后/{k}] valid={s['valid']:,} sum={s['summ']:.6f} "
              f"min={s['vmin']:.6f} max={s['vmax']:.6f} neg={s['neg']}")

    return arrays, masks, ref_profile, ref_crs, ref_transform

def apply_mask(data, mask, nodata):
    out = data.astype(np.float32).copy()
    if mask is not None:
        out[mask] = nodata
    return out

def write_tif(path, data, profile):
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(data.astype(np.float32), 1)

def _density_to_mass(arrays, masks, ref_crs, ref_transform):
    """
    若声明为密度（t/ha 或 t/km²），转换为质量/像元（t/pixel）。
    """
    if not DENSITY_FLAGS:
        return arrays
    any_density = any(v[1] for v in DENSITY_FLAGS.values())
    if not any_density:
        return arrays

    if not _is_projected_in_meters(ref_crs):
        raise ValueError("检测到密度→质量转换，但参考 CRS 不是投影坐标（米单位）。"
                         "请先重投影到米单位投影坐标系（等面积更佳）。")
    pix_area_m2 = _pixel_area_m2(ref_transform)
    if pix_area_m2 <= 0:
        raise ValueError("像元面积计算失败（非正值）。请检查 transform。")

    for k, (unit, is_density) in DENSITY_FLAGS.items():
        if (not is_density) or (k not in arrays):
            continue
        if unit == "t_per_ha":
            factor = pix_area_m2 / 10000.0
        elif unit == "t_per_km2":
            factor = pix_area_m2 / 1_000_000.0
        else:
            raise ValueError(f"不支持的密度单位：{unit}（仅 't_per_ha' 或 't_per_km2'）")
        arrays[k] = arrays[k] * np.float32(factor)
        print(f"[density→mass] '{k}': {unit} × 像元面积(m²) → t/pixel，系数={factor:.6f}")
    return arrays

def _apply_scale_factors(arrays):
    """
    按品类缩放（单位换算到 t/像元）。
    在密度→质量之后执行。
    """
    for k, scale in SCALE_FACTORS.items():
        if k in arrays and scale not in (None, 1, 1.0):
            arrays[k] = arrays[k] * np.float32(scale)
            print(f"[scale] '{k}': 乘以 {scale:g}（单位换算到 t/像元）")
    return arrays

# ========= 主流程 =========
def main():
    out = Path(OUT_DIR); out.mkdir(parents=True, exist_ok=True)

    # 如需先查一致性，解除下一行注释：
    # check_stack(TIF_PATHS)

    mass_maps, masks, profile, ref_crs, ref_transform = load_stack(TIF_PATHS)
    nodata_val = profile.get("nodata", OUTPUT_NODATA)

    # 先把密度→质量（若声明）
    mass_maps = _density_to_mass(mass_maps, masks, ref_crs, ref_transform)
    # 再做单位缩放（如 万吨→吨）
    mass_maps = _apply_scale_factors(mass_maps)

    # 缩放后审计
    print("=== 单位缩放后审计（t/像元）===")
    for k in mass_maps:
        s = _stats(mass_maps[k], mask=masks[k])
        print(f"[after-scale/{k}] valid={s['valid']:,} sum={s['summ']:.6f} "
              f"min={s['vmin']:.6f} max={s['vmax']:.6f} neg={s['neg']}")

    straw_cats = [c for c in ["rice", "wheat", "corn", "other"] if c in mass_maps]
    present_cats = straw_cats + (["forest"] if "forest" in mass_maps else [])

    # 闭式期望
    E_clim = {k: tri_mean(*CLIMATE_TRI_PARAMS[k]) for k in CLIMATE_TRI_PARAMS if k in present_cats}
    E_fC_straw  = truncated_normal_mean(*CARBON_PARAMS["straw"])
    E_fC_forest = truncated_normal_mean(*CARBON_PARAMS["forest"])
    mu_eta, sd_eta, lo_eta, hi_eta = STORAGE_PARAMS
    E_store     = truncated_normal_mean(mu_eta, sd_eta, lo_eta, hi_eta)

    print("=== 期望值（闭式） ===")
    print("E[k_clim]:", {k: round(E_clim[k], 6) for k in E_clim})
    print(f"E[fC_straw]={E_fC_straw:.6f}, E[fC_forest]={E_fC_forest:.6f}, E[storage]={E_store:.6f}")

    mean_maps = {}

    if not DO_MC_BANDS:
        # —— 闭式均值 —— #
        for cat in straw_cats:
            mean_maps[cat] = mass_maps[cat] * E_clim[cat] * E_fC_straw * E_store * CARBON_FACTOR
        if "forest" in mass_maps:
            mean_maps["forest"] = mass_maps["forest"] * E_clim["forest"] * E_fC_forest * E_store * CARBON_FACTOR

        total_mean = None
        for k, m in mean_maps.items():
            write_tif(out / f"mean_co2_{k}.tif", apply_mask(m, masks[k], nodata_val), profile)
            total_mean = m if total_mean is None else (total_mean + m)

        mask_all = None
        for k in present_cats:
            mask_all = masks[k] if mask_all is None else (mask_all & masks[k])
        write_tif(out / "mean_co2_TOTAL.tif", apply_mask(total_mean, mask_all, nodata_val), profile)

        total_q_maps, mean_total_mc = {}, None

    else:
        # —— Monte Carlo —— #
        try:
            from scipy.stats import truncnorm
        except Exception as e:
            raise RuntimeError("需要 SciPy 以运行 MC，请安装 scipy 后重试。") from e

        rng = np.random.default_rng(RNG_SEED)

        def tn_sampler(mu, sd, lo, hi, size):
            if sd <= 0:
                return np.full(size, np.clip(mu, lo, hi), dtype=float)
            a, b = (lo - mu)/sd, (hi - mu)/sd
            return truncnorm.rvs(a, b, loc=mu, scale=sd, size=size, random_state=rng)

        samples_per_cat = {k: [] for k in present_cats}

        for _ in range(MC_SAMPLES):
            k_clim = {k: rng.triangular(*CLIMATE_TRI_PARAMS[k]) for k in present_cats}
            fC_straw  = tn_sampler(*CARBON_PARAMS["straw"],  size=1).item()
            fC_forest = tn_sampler(*CARBON_PARAMS["forest"], size=1).item()
            eta_store = tn_sampler(*STORAGE_PARAMS, size=1).item()

            for cat in straw_cats:
                samples_per_cat[cat].append(
                    (mass_maps[cat] * k_clim[cat] * fC_straw * eta_store * CARBON_FACTOR).astype(np.float32)
                )
            if "forest" in mass_maps:
                samples_per_cat["forest"].append(
                    (mass_maps["forest"] * k_clim["forest"] * fC_forest * eta_store * CARBON_FACTOR).astype(np.float32)
                )

        q_levels = [5, 50, 95]
        q_maps = {}
        for cat, stack in samples_per_cat.items():
            arr_stack = np.stack(stack, axis=0)
            mean_maps[cat] = arr_stack.mean(axis=0).astype(np.float32)
            q_vals = np.percentile(arr_stack, q=q_levels, axis=0, method='linear')
            q_maps[cat] = {q: q_vals[i].astype(np.float32) for i, q in enumerate(q_levels)}
            del arr_stack

        # TOTAL：逐样本相加
        total_samples = []
        for r in range(MC_SAMPLES):
            s = None
            for cat in present_cats:
                s = samples_per_cat[cat][r] if s is None else s + samples_per_cat[cat][r]
            total_samples.append(s)
        total_stack = np.stack(total_samples, axis=0)
        mean_total_mc = total_stack.mean(axis=0).astype(np.float32)
        total_q_vals = np.percentile(total_stack, q=q_levels, axis=0, method='linear')
        total_q_maps = {q: total_q_vals[i].astype(np.float32) for i, q in enumerate(q_levels)}
        del total_stack, total_samples

        # 写出各品类均值与分位
        for k, m in mean_maps.items():
            write_tif(out / f"mean_co2_{k}.tif", apply_mask(m, masks[k], nodata_val), profile)
            for q, arr in q_maps[k].items():
                write_tif(out / f"p{q:02d}_co2_{k}.tif", apply_mask(arr, masks[k], nodata_val), profile)

        mask_all = None
        for k in present_cats:
            mask_all = masks[k] if mask_all is None else (mask_all & masks[k])

        if PREFER_TOTAL_MC_MEAN:
            write_tif(out / "mean_co2_TOTAL.tif", apply_mask(mean_total_mc, mask_all, nodata_val), profile)
        else:
            total_mean_from_parts = None
            for k in present_cats:
                total_mean_from_parts = mean_maps[k] if total_mean_from_parts is None else (total_mean_from_parts + mean_maps[k])
            write_tif(out / "mean_co2_TOTAL.tif", apply_mask(total_mean_from_parts, mask_all, nodata_val), profile)

        for q, arr in total_q_maps.items():
            write_tif(out / f"p{q:02d}_co2_TOTAL.tif", apply_mask(arr, mask_all, nodata_val), profile)

        write_tif(out / "mean_co2_TOTAL_MC.tif", apply_mask(mean_total_mc, mask_all, nodata_val), profile)

    # —— 标量合计（CSV + Excel） —— #
    import pandas as pd
    import csv

    def sum_array(a, mask=None):
        if mask is None:
            return float(np.nansum(a, dtype=np.float64))
        valid = ~mask
        return float(np.nansum(a[valid], dtype=np.float64))

    totals_rows = []
    for k in sorted(mean_maps.keys()):
        s = sum_array(mean_maps[k], masks[k])
        totals_rows.append([f"SUM_MEAN_{k.upper()}", "t CO2", s])

    if DO_MC_BANDS and PREFER_TOTAL_MC_MEAN and ('mean_total_mc' in locals()) and (mean_total_mc is not None):
        total_mean_used = mean_total_mc
        total_mask_used = None  # 已在写出时用全缺失掩膜，这里直接全域求和（nodata 不在数组内）
    else:
        total_mean_used = None
        for k in mean_maps:
            total_mean_used = mean_maps[k] if total_mean_used is None else (total_mean_used + mean_maps[k])
        total_mask_used = None
    total_mean_sum = sum_array(total_mean_used, total_mask_used)
    totals_rows.append(["SUM_MEAN_TOTAL", "t CO2", total_mean_sum])

    mc_rows = []
    if DO_MC_BANDS and 'total_q_maps' in locals() and total_q_maps:
        for q in [5, 50, 95]:
            v = sum_array(total_q_maps[q])
            mc_rows.append([f"SUM_TOTAL_P{q:02d}", "t CO2", v])
        if 'mean_total_mc' in locals() and (mean_total_mc is not None):
            v = sum_array(mean_total_mc)
            mc_rows.append(["SUM_TOTAL_MC_MEAN", "t CO2", v])

    csv_path = Path(out) / "totals_summary.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["metric", "unit", "value_tCO2"])
        for r in totals_rows:
            w.writerow(r)
        for r in mc_rows:
            w.writerow(r)

    rows_excel = []
    for r in totals_rows + mc_rows:
        value = r[2]
        rows_excel.append([r[0], value, value/1e6, value/1e9])
    df_totals = pd.DataFrame(rows_excel, columns=["Metric", "tCO2", "MtCO2", "GtCO2"])

    stat_rows = []
    for k in sorted(mean_maps.keys()):
        arr = mean_maps[k]
        valid = (~masks[k])
        cnt_valid = int(valid.sum())
        s = float(arr[valid].sum()) if cnt_valid > 0 else 0.0
        mean_per_valid = float(s / cnt_valid) if cnt_valid > 0 else 0.0
        stat_rows.append([k.upper(), cnt_valid, mean_per_valid])
    df_stats = pd.DataFrame(stat_rows, columns=["Category", "ValidPixels", "Mean_tCO2_per_valid_pixel"])

    xlsx_path = Path(out) / "NBCCS_CO2_Potential_Summary.xlsx"
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        df_totals.to_excel(writer, index=False, sheet_name="Totals")
        df_stats.to_excel(writer, index=False, sheet_name="PerCategoryStats")

    print("GeoTIFF 与汇总已写出：", Path(out).resolve())
    print(" - CSV:", csv_path)
    print(" - XLSX:", xlsx_path)

if __name__ == "__main__":
    main()
