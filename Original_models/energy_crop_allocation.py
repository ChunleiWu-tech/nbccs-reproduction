# -*- coding: utf-8 -*-
"""
Best-of-two energy crops — STRICT ALIGNMENT + MASS-PRESERVING + PROJECTED CRS ONLY

最终版（含“最优产量分布”与面积导出）：
- 两种：甜高粱（SS）与像草/芒草（MS）。
- 逐像元择优：比较干基产量密度（t/km²），大者入选；若 |SS−MS|≤EPS，则 SS 优先。
- 含碳率（干基）统一 0.45（SS=MS=0.45），封存效率 0.95。
- 坐标：严格要求投影坐标（单位米）。检测到经纬度直接报错。
- 对齐：dens(t/km²)×A_src(km²)→mass(t) ——[sum重采样]→ mass_dst(t) → dens_dst(t/km²)（质量守恒）。

输出（GeoTIFF）：
  1) BestCO2_Sequestered_t_per_km2.tif
  2) SS_CO2_Sequestered_t_per_km2_chosen.tif
  3) MS_CO2_Sequestered_t_per_km2_chosen.tif
  4) BestCrop_Class.tif（uint8；0=无效,1=SS,3=MS）
  5) BestYield_t_per_km2.tif
  6) SS_Yield_t_per_km2_chosen.tif
  7) MS_Yield_t_per_km2_chosen.tif

统计/审计输出：
  - summary.csv（新增 total_selected_area_km2）
  - audit.csv
  - summary.xlsx（CO₂与产量两张表，均含总面积、SS面积、MS面积 + 平均密度；另有 Params 表）

用法：
  python best_of_two_energy_crops_FINAL.py
  # 或显式
  python best_of_two_energy_crops_FINAL.py sweet.tif miscan.tif Outputs 0.0 1e-7
"""

import os, sys, json, csv
import numpy as np
import pandas as pd
import rasterio as rio
from rasterio.enums import Resampling
from rasterio.warp import reproject

# ========================= 默认配置 =========================
Y_SS = r"sweet_yield_km2.tif"      # 甜高粱（模板）
Y_MS = r"miscan_yield_km2.tif"     # 像草/芒草

OUTPUT_DIR = "Outputs"
MIN_YIELD_T_PER_KM2 = 0.0          # ≤该值视为无效
OUT_NODATA = -9999.0               # float NoData
EPS = 1e-7                         # 平局容忍
ENFORCE_SS_SUPERSET = True         # 是否强制 SS ⊇ MS
STRICT_PROJECTED_ONLY = True       # 仅接受投影坐标（米）

# 碳/CO2参数（仅用于计算“封存潜力”）
CARBON_FRACTION_SS = 0.45
CARBON_FRACTION_MS = 0.45
CO2_PER_C = 44.0/12.0
SEQUESTRATION_EFF = 0.95

# GeoTIFF 写出增强
GTIFF_PROFILE_EXTRA = dict(
    compress="LZW",
    tiled=True,
    blockxsize=256,
    blockysize=256,
    BIGTIFF="IF_SAFER",
)
# ===========================================================

# ---------- 工具 ----------
def _check_exists(path: str):
    if not os.path.exists(path):
        raise FileNotFoundError(f"找不到文件：{path}")

def _ensure_outdir(d: str):
    os.makedirs(d, exist_ok=True)

def _assert_projected(profile):
    crs = profile.get("crs", None)
    if crs is None:
        raise ValueError("输入栅格缺少 CRS 信息，无法判定是否为投影坐标系。")
    if getattr(crs, "is_geographic", False):
        if STRICT_PROJECTED_ONLY:
            raise ValueError("检测到地理坐标（经纬度）。请先重投影到米制投影坐标系后再运行。")

def _area_km2_grid_from_projected_profile(profile):
    """返回每像元面积(km²)，仅适用于投影坐标系（单位米）。"""
    _assert_projected(profile)
    transform = profile["transform"]
    res_x_m = float(abs(transform.a))
    res_y_m = float(abs(transform.e))
    km2 = (res_x_m * res_y_m) / 1e6
    return np.full((profile["height"], profile["width"]), km2, dtype=np.float32)

def _dens_read(path, force_nodata=None, treat_zero_as_valid=True):
    """读取密度栅格为 float32；NaN/Inf 视为无效。
    若 nodata==0 且 treat_zero_as_valid=True，则 0 不当作 nodata。
    返回 (arr, profile)。arr 中无效处为 NaN。
    """
    _check_exists(path)
    with rio.open(path) as src:
        arr = src.read(1, out_dtype="float32")
        prof = src.profile.copy()
        src_nodata = prof.get("nodata", None)

    nod = force_nodata if (force_nodata is not None) else src_nodata
    mask = ~np.isfinite(arr)
    if nod is not None:
        if not (nod == 0 and treat_zero_as_valid):
            mask |= (arr == nod)
    arr = np.where(mask, np.nan, arr).astype(np.float32)
    return arr, prof

def _write_raster(path, arr, tmpl_profile, dtype="float32", nodata=OUT_NODATA):
    prof = tmpl_profile.copy()
    prof.update(count=1, dtype=dtype, nodata=nodata)
    prof.update(GTIFF_PROFILE_EXTRA)
    with rio.open(path, "w", **prof) as ds:
        ds.write(arr.astype(dtype), 1)

def _reproject_density_mass_preserved(src_path, tmpl_profile):
    """dens(t/km²) → mass_src(t) ——[sum重采样]→ mass_dst(t) → dens_dst(t/km²)。
    返回 dens_dst 以及 mass_dst_total(t) 便于审计。
    """
    dens, src_prof = _dens_read(src_path, force_nodata=None, treat_zero_as_valid=True)

    # 源像元面积
    src_prof_hw = src_prof.copy(); src_prof_hw.update(height=dens.shape[0], width=dens.shape[1])
    src_area = _area_km2_grid_from_projected_profile(src_prof_hw)

    # 质量(t)：无效或≤阈值 → 0
    mass = np.where(np.isfinite(dens) & (dens > MIN_YIELD_T_PER_KM2), dens * src_area, 0.0).astype(np.float32)

    # sum 重采样到模板网格
    mass_dst = np.zeros((tmpl_profile["height"], tmpl_profile["width"]), dtype=np.float32)
    reproject(
        source=mass,
        destination=mass_dst,
        src_transform=src_prof["transform"], src_crs=src_prof["crs"],
        dst_transform=tmpl_profile["transform"], dst_crs=tmpl_profile["crs"],
        resampling=Resampling.sum,
    )

    # 回算密度（t/km²）
    dst_area = _area_km2_grid_from_projected_profile(tmpl_profile)
    with np.errstate(divide='ignore', invalid='ignore'):
        dens_dst = np.where(dst_area > 0, mass_dst / dst_area, np.nan).astype(np.float32)

    # 无效设为 -inf，便于后续 max 择优
    dens_dst[~np.isfinite(dens_dst)] = -np.inf

    return dens_dst, float(np.nansum(mass_dst))

# ---------- 主过程 ----------
def main():
    global Y_SS, Y_MS, OUTPUT_DIR, MIN_YIELD_T_PER_KM2, EPS

    # CLI： [ss, ms, out_dir, min_yield, eps]
    if len(sys.argv) >= 3:
        Y_SS = sys.argv[1]
        Y_MS = sys.argv[2]
    if len(sys.argv) >= 4:
        OUTPUT_DIR = sys.argv[3]
    if len(sys.argv) >= 5:
        MIN_YIELD_T_PER_KM2 = float(sys.argv[4])
    if len(sys.argv) >= 6:
        EPS = float(sys.argv[5])

    _ensure_outdir(OUTPUT_DIR)

    # 1) 以 SS 作为模板网格，并校验坐标系
    _, prof_ss = _dens_read(Y_SS, force_nodata=None, treat_zero_as_valid=True)
    _assert_projected(prof_ss)

    tmpl_prof = prof_ss.copy()
    tmpl_prof.update(count=1, dtype="float32", nodata=OUT_NODATA)
    tmpl_prof.update(GTIFF_PROFILE_EXTRA)

    # 2) 严格对齐（质量守恒 + sum 重采样）
    y_ss, mass_ss_total = _reproject_density_mass_preserved(Y_SS, tmpl_prof)
    y_ms, mass_ms_total = _reproject_density_mass_preserved(Y_MS, tmpl_prof)

    # 阈值裁剪
    y_ss[y_ss <= MIN_YIELD_T_PER_KM2] = -np.inf
    y_ms[y_ms <= MIN_YIELD_T_PER_KM2] = -np.inf

    # 3) 约束：SS ⊇ MS（可切换）
    if ENFORCE_SS_SUPERSET:
        ss_valid = np.isfinite(y_ss) & (y_ss > -np.inf)
        y_ms[~ss_valid] = -np.inf

    # 4) 二选一择优（SS 优先作为平局裁决）
    cand_max = np.maximum(y_ss, y_ms)
    best_idx = np.zeros(cand_max.shape, dtype=np.uint8)  # 0=无效, 1=SS, 3=MS

    m_ss = (np.isfinite(cand_max)) & ((y_ss + EPS) >= y_ms)
    best_idx[m_ss] = 1
    m_ms = (best_idx == 0) & (np.isfinite(cand_max)) & ((y_ms + EPS) >= y_ss)
    best_idx[m_ms] = 3
    no_valid = (~np.isfinite(cand_max)) | (cand_max == -np.inf)
    best_idx[no_valid] = 0

    # 5) CO2 封存潜力密度（tCO2/km²，已乘 0.95）
    sel_ss = (best_idx == 1)
    sel_ms = (best_idx == 3)

    ss_seq = np.full(cand_max.shape, OUT_NODATA, dtype=np.float32)
    ms_seq = np.full(cand_max.shape, OUT_NODATA, dtype=np.float32)
    ss_seq[sel_ss] = y_ss[sel_ss] * CARBON_FRACTION_SS * CO2_PER_C * SEQUESTRATION_EFF
    ms_seq[sel_ms] = y_ms[sel_ms] * CARBON_FRACTION_MS * CO2_PER_C * SEQUESTRATION_EFF

    best_seq = np.full(cand_max.shape, OUT_NODATA, dtype=np.float32)
    best_seq[sel_ss] = ss_seq[sel_ss]
    best_seq[sel_ms] = ms_seq[sel_ms]

    # 6) 最优“干基产量密度”（t/km²）与分作物被选产量密度（栅格写出）
    ss_yield = np.full(cand_max.shape, OUT_NODATA, dtype=np.float32)
    ms_yield = np.full(cand_max.shape, OUT_NODATA, dtype=np.float32)
    ss_yield[sel_ss] = y_ss[sel_ss]
    ms_yield[sel_ms] = y_ms[sel_ms]

    best_yield_out = np.full(cand_max.shape, OUT_NODATA, dtype=np.float32)
    best_yield_out[sel_ss] = y_ss[sel_ss]
    best_yield_out[sel_ms] = y_ms[sel_ms]

    # 7) 写出栅格
    _write_raster(os.path.join(OUTPUT_DIR, "BestCO2_Sequestered_t_per_km2.tif"), best_seq, tmpl_prof)
    _write_raster(os.path.join(OUTPUT_DIR, "SS_CO2_Sequestered_t_per_km2_chosen.tif"), ss_seq, tmpl_prof)
    _write_raster(os.path.join(OUTPUT_DIR, "MS_CO2_Sequestered_t_per_km2_chosen.tif"), ms_seq, tmpl_prof)
    _write_raster(os.path.join(OUTPUT_DIR, "BestCrop_Class.tif"), best_idx, tmpl_prof, dtype="uint8", nodata=0)

    _write_raster(os.path.join(OUTPUT_DIR, "BestYield_t_per_km2.tif"), best_yield_out, tmpl_prof)
    _write_raster(os.path.join(OUTPUT_DIR, "SS_Yield_t_per_km2_chosen.tif"), ss_yield, tmpl_prof)
    _write_raster(os.path.join(OUTPUT_DIR, "MS_Yield_t_per_km2_chosen.tif"), ms_yield, tmpl_prof)

    # 8) 汇总（封存 + 产量）与面积
    area_km2 = _area_km2_grid_from_projected_profile(tmpl_prof)

    def sum_density_times_area(dens, positive_only=False):
        valid = np.isfinite(dens) & (dens != OUT_NODATA)
        if positive_only:
            valid &= (dens > 0)
        return float(np.sum(dens[valid] * area_km2[valid]))

    def sum_area(mask_bool):
        return float(np.sum(area_km2[mask_bool]))

    # —— 面积（km²）
    ss_area_km2 = sum_area(sel_ss)
    ms_area_km2 = sum_area(sel_ms)
    total_sel_area_km2 = ss_area_km2 + ms_area_km2

    # —— CO2 封存侧（tCO2）
    total_best_seq = sum_density_times_area(best_seq, positive_only=True)
    total_ss_seq   = sum_density_times_area(ss_seq,   positive_only=True)
    total_ms_seq   = sum_density_times_area(ms_seq,   positive_only=True)
    mean_best_seq_density = (total_best_seq / total_sel_area_km2) if total_sel_area_km2 > 0 else np.nan
    mean_ss_seq_density   = (total_ss_seq / ss_area_km2) if ss_area_km2 > 0 else np.nan
    mean_ms_seq_density   = (total_ms_seq / ms_area_km2) if ms_area_km2 > 0 else np.nan

    # —— 干基产量侧（t）
    total_best_yield_mass = sum_density_times_area(best_yield_out, positive_only=True)
    ss_yield_mass         = sum_density_times_area(ss_yield,       positive_only=True)
    ms_yield_mass         = sum_density_times_area(ms_yield,       positive_only=True)
    mean_best_yield_density = (total_best_yield_mass / total_sel_area_km2) if total_sel_area_km2 > 0 else np.nan
    mean_ss_yield_density   = (ss_yield_mass / ss_area_km2) if ss_area_km2 > 0 else np.nan
    mean_ms_yield_density   = (ms_yield_mass / ms_area_km2) if ms_area_km2 > 0 else np.nan

    # —— 元信息
    meta = {
        "inputs": {"Y_SS": os.path.abspath(Y_SS), "Y_MS": os.path.abspath(Y_MS)},
        "params": {
            "MIN_YIELD_T_PER_KM2": MIN_YIELD_T_PER_KM2,
            "EPS": EPS,
            "OUT_NODATA": OUT_NODATA,
            "ENFORCE_SS_SUPERSET": ENFORCE_SS_SUPERSET,
            "STRICT_PROJECTED_ONLY": STRICT_PROJECTED_ONLY,
            "tie_break": "SS priority if |SS-MS| ≤ EPS",
            "carbon_fraction_SS": CARBON_FRACTION_SS,
            "carbon_fraction_MS": CARBON_FRACTION_MS,
            "CO2_per_C": CO2_PER_C,
            "sequestration_efficiency": SEQUESTRATION_EFF,
        }
    }

    # —— CSV（含总面积）
    with open(os.path.join(OUTPUT_DIR, "summary.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["item", "value", "unit", "note"])
        w.writerow(["total_selected_area_km2", f"{total_sel_area_km2:.3f}", "km^2", "最优产量下被选像元总面积"])
        w.writerow(["sweet_sorghum_chosen_area", f"{ss_area_km2:.3f}", "km^2", "SS 被选面积"])
        w.writerow(["miscanthus_chosen_area", f"{ms_area_km2:.3f}", "km^2", "MS 被选面积"])
        w.writerow(["best_option_total_CO2_sequestered", f"{total_best_seq:.3f}", "tCO2", "全国最优封存潜力总量（已乘0.95）"])
        w.writerow(["sweet_sorghum_total_CO2_sequestered", f"{total_ss_seq:.3f}", "tCO2", "SS 部分封存潜力总量"])
        w.writerow(["miscanthus_total_CO2_sequestered", f"{total_ms_seq:.3f}", "tCO2", "MS 部分封存潜力总量"])

    with open(os.path.join(OUTPUT_DIR, "audit.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["metric", "value", "note"])
        w.writerow(["EPS_tie_break_to_SS", EPS, "平局或微差归 SS"])
        w.writerow(["MIN_YIELD_threshold", MIN_YIELD_T_PER_KM2, "≤该值视为无效"])
        w.writerow(["ENFORCE_SS_SUPERSET", int(ENFORCE_SS_SUPERSET), "1=限制 MS 只在 SS 有效域内竞争"])
        w.writerow(["STRICT_PROJECTED_ONLY", int(STRICT_PROJECTED_ONLY), "1=仅接受投影坐标（米）"])

    # —— Excel（CO2 + 产量 + 参数），均含“总面积/SS面积/MS面积”
    xlsx_path = os.path.join(OUTPUT_DIR, "summary.xlsx")
    with pd.ExcelWriter(xlsx_path, engine="xlsxwriter") as writer:
        # CO2 封存侧
        df_co2 = pd.DataFrame([
            ["Area (selected, total)", total_sel_area_km2, "km^2", "最优产量下被选像元总面积"],
            ["SS - area selected", ss_area_km2, "km^2", ""],
            ["MS - area selected", ms_area_km2, "km^2", ""],
            ["Total (best option)", total_best_seq, "tCO2", "全国最优封存潜力总量（已乘0.95）"],
            ["Mean density (best)", mean_best_seq_density, "tCO2/km^2", "被选区域平均封存密度"],
            ["SS - total CO2 sequestered", total_ss_seq, "tCO2", ""],
            ["SS - mean density", mean_ss_seq_density, "tCO2/km^2", ""],
            ["MS - total CO2 sequestered", total_ms_seq, "tCO2", ""],
            ["MS - mean density", mean_ms_seq_density, "tCO2/km^2", ""],
        ], columns=["item", "value", "unit", "note"])
        df_co2.to_excel(writer, sheet_name="CO2_Sequestration", index=False)

        # 干基产量侧
        df_yield = pd.DataFrame([
            ["Area (selected, total)", total_sel_area_km2, "km^2", "最优产量下被选像元总面积"],
            ["SS - area selected", ss_area_km2, "km^2", ""],
            ["MS - area selected", ms_area_km2, "km^2", ""],
            ["Total best yield (selected)", total_best_yield_mass, "t", "全国最优干基产量总量（仅选中像元）"],
            ["Mean yield density (best)", mean_best_yield_density, "t/km^2", "被选区域平均产量密度"],
            ["SS - yield mass (selected)", ss_yield_mass, "t", ""],
            ["SS - mean yield density", mean_ss_yield_density, "t/km^2", ""],
            ["MS - yield mass (selected)", ms_yield_mass, "t", ""],
            ["MS - mean yield density", mean_ms_yield_density, "t/km^2", ""],
        ], columns=["item", "value", "unit", "note"])
        df_yield.to_excel(writer, sheet_name="Yield", index=False)

        # 参数
        flat_params = {
            "Y_SS": os.path.abspath(Y_SS),
            "Y_MS": os.path.abspath(Y_MS),
            **meta["params"],
        }
        df_params = pd.DataFrame([(k, v) for k, v in flat_params.items()], columns=["param", "value"])
        df_params.to_excel(writer, sheet_name="Params", index=False)

    # —— meta.json
    with open(os.path.join(OUTPUT_DIR, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print("✅ 完成。所有结果见：", os.path.abspath(OUTPUT_DIR))
    print("   ↳ Excel:", xlsx_path)

if __name__ == "__main__":
    main()
