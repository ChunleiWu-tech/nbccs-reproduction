# -*- coding: utf-8 -*-
"""
A_version_aligned_dynamic_depth.py
县级优化 · 自然干燥(对齐B) + 六面覆膜 ·【严格 2–5 km；线性等式满坑；镇可拆分】+【县级坑深自适应：超万分之一→5–10 m】
+【气候三角分布 × 5000 次采样取均值后缩放镇级干基量】

—— 本版关键对齐（与你上版一致）——
1) LP“满坑”等式仍用期望堆密（干基）：BULK_MEAN（秸秆 0.20、林业 0.24）。
2) 成本段体积/面积/工时抽样：使用“压实后的干基堆密 ρ_b（三角分布）”与“颗粒真密度 ρ_s（三角分布 Tri(1.45,1.50,1.55)）”，
   孔隙率 ε 由物理式 ε = 1 - ρ_b/ρ_s 推导，并夹到 materials[n]['por'] 给的上下界。
3) 动态坑深 5–10 m：当 (V/5m)/行政面积 超过阈值（万分之一）时，上调坑深不超过 10 m。
4) 其它逻辑与导出保持原有口径。

导出内容（与你此前保持一致，并新增坑深/占比字段）：
- County_Results/分品类平均距离.csv
- County_Results/坑位明细_2-5km.csv（镇—坑追溯，严格2–5km）
- County_Results/坑位坐标与面积.csv（每坑一行，含 V_pit_m3 与 pit_depth_m）
- County_Results/县级坑位面积汇总.csv（含 pit_area_share 与 pit_depth_m）
- county_inputs.xlsx（干基吨 + 分品类距离 + pit_depth_m，供成本模块）
- County_Results/县级横表.xlsx（单位成本、环节成本、全国整体单位成本、距离信息、坑位坐标与面积、县级坑位面积汇总）
"""

import os
import re
import warnings
import numpy as np
import pandas as pd
from math import radians, sin, cos, atan2, sqrt
from typing import Dict, Union, List, Tuple
from scipy.stats import truncnorm
from scipy.optimize import linprog

# ========= 基本配置 =========
TOWN_POINTS_FILE = "乡镇分类.xlsx"
COUNTY_DATA_FILE = "GDP.xlsx"
ADMIN_AREA_FILE  = "县级行政面积.xlsx"
OUTPUT_DIR       = "County_Results"
BASE_XLSX        = "county_inputs.xlsx"
AUDIT_EXPORT     = True
ROUND_N          = 6

# —— 物种清单（中文列名需与乡镇分类表一致）——
SPECIES  = ['稻谷', '小麦', '玉米', '其他秸秆', '林业生长']

# —— 气候三角分布参数 ——（使用三角分布期望，不改变原有口径）
CLIMATE_TRI_PARAMS = {
    "rice":   (0.91, 1.00, 1.056),  # -9% ~ +5.6%
    "wheat":  (0.79, 1.00, 1.13 ),  # -21% ~ +13%
    "corn":   (0.71, 1.00, 1.41 ),  # -29% ~ +41%
    "other":  (0.85, 1.00, 1.15 ),  # -15% ~ +15%
    "forest": (1.00, 1.11, 2.92 ),  # mode +11%, max +192%
}
CLIMATE_KEY_TO_CN = {
    "rice": "稻谷", "wheat": "小麦", "corn": "玉米", "other": "其他秸秆", "forest": "林业生长"
}
CLIMATE_MC_N = 5000
RNG_SEED_CLIMATE = 20250923

DETOUR_K = 1.25                  # 道路=球距×1.25
DEPTH_BASE = 5.0                 # 基准坑深
DEPTH_CAP  = 10.0                # 坑深上限
MU_TO_M2   = 666.7               # 1亩=666.7 m2
EXCHANGE_RATE = 7.1428
SMALL = 1e-9
TARGET_DIST_MIN_KM = 2.0
TARGET_DIST_MAX_KM = 5.0
AREA_SHARE_THRESHOLD = 2e-4      # 万分之一
ADMIN_AREA_COLS = ['admin_area_m2', 'admin_area_km2', 'admin_area_mu',
                   '行政面积_m2', '行政面积_km2', '行政面积_亩']

# 各品类（湿基）含水率：农业 20%，林业 25%
MOISTURE = {'稻谷':0.20, '小麦':0.20, '玉米':0.20, '其他秸秆':0.20, '林业生长':0.25}

# LP 块用：期望堆积密度（干基）——用于“满坑”等式体积计算
BULK_MEAN = {"稻谷":0.20, "小麦":0.20, "玉米":0.20, "其他秸秆":0.20, "林业生长":0.26}

# 成本段用：压实后的干基堆密（三角），与上一版保持一致（林业 0.24–0.28）
BULK_TRI = {
    "稻谷": (0.18, 0.20, 0.22),
    "小麦": (0.18, 0.20, 0.22),
    "玉米": (0.18, 0.20, 0.22),
    "其他秸秆": (0.18, 0.20, 0.22),
    "林业生长": (0.24, 0.26, 0.28),
}

# 颗粒真密度（细胞壁密度）——三角
RHO_SOLID_TRI = (1.45, 1.50, 1.55)  # t/m3

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ========= 新增：ID 规范化 + 强力数值清洗 =========
def normalize_id(series: pd.Series) -> pd.Series:
    """把可解析为数字的字符串转为整数再转字符串；其它去空格保持原样；空值→''。"""
    s = series.astype(str).str.strip()
    s_num = pd.to_numeric(s, errors='coerce')
    out = s.copy()
    mask = s_num.notna()
    out.loc[mask] = s_num.loc[mask].astype(np.int64).astype(str)  # 1998.0 → "1998"
    out = out.replace({'nan': ''})
    return out

def clean_numeric_series(s: pd.Series) -> pd.Series:
    """去千分位/单位/全角空格，仅保留数字/小数点/负号；返回 numeric。"""
    if s.dtype.kind in 'biufc':
        return s
    ss = s.astype(str).str.strip()
    ss = (ss
          .str.replace(',', '', regex=False)
          .str.replace('，', '', regex=False)
          .str.replace(' ',  '', regex=False)
          .str.replace('\u3000', '', regex=False)
          .str.replace('吨/年', '', regex=False)
          .str.replace('吨',   '', regex=False)
          .str.replace('t/yr','', regex=False)
          .str.replace('t',    '', regex=False)
         )
    ss = ss.apply(lambda x: re.sub(r'[^0-9\.\-]+', '', x))
    ss = ss.replace({'': None})
    return pd.to_numeric(ss, errors='coerce')

# ========= 地理工具 =========
def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    phi1, lam1, phi2, lam2 = map(radians, [lat1, lon1, lat2, lon2])
    dphi, dlam = phi2 - phi1, lam2 - lam1
    a = sin(dphi/2.0)**2 + cos(phi1)*cos(phi2)*sin(dlam/2.0)**2
    return 2.0 * R * atan2(sqrt(a), sqrt(1.0 - a))

def offset_point(lat, lon, distance_km, bearing_deg) -> Tuple[float, float]:
    R = 6371.0
    br = radians(bearing_deg)
    lat1 = radians(lat); lon1 = radians(lon)
    ang = distance_km / R
    lat2 = np.arcsin(np.sin(lat1)*np.cos(ang) + np.cos(lat1)*np.sin(ang)*np.cos(br))
    lon2 = lon1 + np.arctan2(np.sin(br)*np.sin(ang)*np.cos(lat1),
                             np.cos(ang)-np.sin(lat1)*np.sin(lat2))
    return (np.degrees(lat2), np.degrees(lon2))

# ========= I/O =========
def read_xlsx(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"未找到输入文件：{path}")
    df = pd.read_excel(path)
    df.columns = [str(c).strip() for c in df.columns]
    return df

# ========= 气候分布：5000 次模拟取均值因子（直接用期望） =========
def climate_mean_factors() -> Dict[str, float]:
    return {
        "稻谷":      (0.91 + 1.00 + 1.056) / 3.0,
        "小麦":      (0.79 + 1.00 + 1.13 ) / 3.0,
        "玉米":      (0.71 + 1.00 + 1.41 ) / 3.0,
        "其他秸秆":  (0.85 + 1.00 + 1.15 ) / 3.0,
        "林业生长":  (1.00 + 1.11 + 2.92 ) / 3.0,
    }

# ========= 严格 2–5 km 的 LP 分配（与原版一致） =========
def lp_assign_for_county(g: pd.DataFrame, cid: str, cname: str):
    towns = g[['town_id','lat','lon']].reset_index(drop=True).copy()
    latv = towns['lat'].to_numpy(float)
    lonv = towns['lon'].to_numpy(float)
    n = len(towns)

    # 候选坑：全部镇点 + 对无邻边镇添加 3.5km 虚拟坑（0°，必要时 90° 再补）
    pit_list = towns[['lat','lon']].to_numpy(float).tolist()
    pit_owner = ['town'] * len(pit_list)

    has_neighbor = np.zeros(n, dtype=bool)
    for i in range(n):
        for j in range(n):
            if i == j: continue
            d = haversine_km(latv[i], lonv[i], latv[j], lonv[j]) * DETOUR_K
            if (d >= TARGET_DIST_MIN_KM - 1e-9) and (d <= TARGET_DIST_MAX_KM + 1e-9):
                has_neighbor[i] = True; break
    isolated = [i for i in range(n) if not has_neighbor[i]]
    for i in isolated:
        latp, lonp = offset_point(latv[i], lonv[i], 0.5*(TARGET_DIST_MIN_KM+TARGET_DIST_MAX_KM), 0.0)
        pit_list.append([latp, lonp]); pit_owner.append('virtual')

    P = len(pit_list)
    pit_lat = np.array([p[0] for p in pit_list], float)
    pit_lon = np.array([p[1] for p in pit_list], float)

    # 距离与可行边
    road_ip = np.zeros((n, P), float)
    feasible = np.zeros((n, P), bool)
    for i in range(n):
        for p in range(P):
            d = haversine_km(latv[i], lonv[i], pit_lat[p], pit_lon[p]) * DETOUR_K
            road_ip[i, p] = d
            feasible[i, p] = (d >= TARGET_DIST_MIN_KM - 1e-9) and (d <= TARGET_DIST_MAX_KM + 1e-9)

    # 若仍有镇无可行边，再补 90° 虚拟坑
    updated = False
    for i in range(n):
        if not np.any(feasible[i]):
            latp, lonp = offset_point(latv[i], lonv[i], 0.5*(TARGET_DIST_MIN_KM+TARGET_DIST_MAX_KM), 90.0)
            pit_list.append([latp, lonp]); pit_owner.append('virtual'); updated = True
    if updated:
        P = len(pit_list)
        pit_lat = np.array([p[0] for p in pit_list], float)
        pit_lon = np.array([p[1] for p in pit_list], float)
        road_ip = np.zeros((n, P), float)
        feasible = np.zeros((n, P), bool)
        for i in range(n):
            for p in range(P):
                d = haversine_km(latv[i], lonv[i], pit_lat[p], pit_lon[p]) * DETOUR_K
                road_ip[i, p] = d
                feasible[i, p] = (d >= TARGET_DIST_MIN_KM - 1e-9) and (d <= TARGET_DIST_MAX_KM + 1e-9)

    # 变量索引
    species_idx = {s:k for k,s in enumerate(SPECIES)}
    x_pos = {}; idx = 0
    for i in range(n):
        for p in range(P):
            for s in SPECIES:
                if feasible[i, p]:
                    x_pos[(i,p,s)] = idx; idx += 1
    A_pos = {p: idx + p for p in range(P)}
    n_var = idx + P

    # 目标：Σ x[i,p,s] * (道路×湿吨系数)
    c = np.zeros(n_var, float)
    wet_factor = {s: 1.0 / max(1.0 - MOISTURE[s], 1e-9) for s in SPECIES}
    for (i,p,s), k in x_pos.items():
        c[k] = road_ip[i, p] * wet_factor[s]

    # 等式约束：镇-品类守恒 + 满坑(基准5m)
    A_eq_rows = []; b_eq = []
    M = np.zeros((n, len(SPECIES)), float)
    for s in SPECIES:
        M[:, species_idx[s]] = g[s].to_numpy(float)
    for i in range(n):
        for s in SPECIES:
            row = np.zeros(n_var, float)
            for p in range(P):
                key = (i,p,s)
                if key in x_pos: row[x_pos[key]] = 1.0
            A_eq_rows.append(row); b_eq.append(M[i, species_idx[s]])
    for p in range(P):
        row = np.zeros(n_var, float)
        for i in range(n):
            for s in SPECIES:
                key = (i,p,s)
                if key in x_pos: row[x_pos[key]] = 1.0 / BULK_MEAN[s]
        row[A_pos[p]] = -DEPTH_BASE
        A_eq_rows.append(row); b_eq.append(0.0)

    A_eq = np.vstack(A_eq_rows) if A_eq_rows else np.zeros((0, n_var))
    b_eq = np.array(b_eq, float)
    bounds = [(0.0, np.inf)] * n_var

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning)
        res = linprog(c, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if not res.success:
        raise RuntimeError(f"[{cid}] 线性规划不可行或未收敛：{res.message}")
    sol = res.x

    # flows_df
    rows = []
    for (i,p,s), k in x_pos.items():
        val = sol[k]
        if val > 1e-8:
            rows.append({
                'county_id': cid, 'county_name': cname,
                'town_id': g.iloc[i]['town_id'],
                'town_lat': float(g.iloc[i]['lat']), 'town_lon': float(g.iloc[i]['lon']),
                'pit_id': p+1,
                'pit_type': 'virtual' if (p < len(pit_owner) and pit_owner[p] == 'virtual') else 'cluster',
                'pit_lat': float(pit_lat[p]), 'pit_lon': float(pit_lon[p]),
                'species': s, 'dry_t': float(val),
                'wet_t': float(val * wet_factor[s]),
                'road_km_effective': float(road_ip[i, p]),
            })
    flows_df = pd.DataFrame(rows)

    # pits_df（体积 + 基准5m面积）
    pit_rows = []
    if not flows_df.empty:
        for p in range(len(pit_list)):
            sub = flows_df.loc[flows_df['pit_id'] == (p+1)]
            if sub.empty: continue
            dry_map = {s: float(sub.loc[sub['species']==s, 'dry_t'].sum()) for s in SPECIES}
            wet_map = {s: float(sub.loc[sub['species']==s, 'wet_t'].sum()) for s in SPECIES}
            vol_m3 = sum(dry_map[s] / BULK_MEAN[s] for s in SPECIES)
            A_top = vol_m3 / DEPTH_BASE
            pit_rows.append({
                'county_id': cid, 'county_name': cname, 'pit_id': p+1,
                'pit_type': 'virtual' if (p < len(pit_owner) and pit_owner[p] == 'virtual') else 'cluster',
                'pit_lat': float(pit_lat[p]), 'pit_lon': float(pit_lon[p]),
                'V_pit_m3': vol_m3, 'A_top_m2': A_top,
                'A_top_mu': A_top / MU_TO_M2, 'A_top_ha': A_top / 10000.0,
                **{f'dry_{s}_t': dry_map[s] for s in SPECIES},
                **{f'wet_{s}_t':  wet_map[s] for s in SPECIES},
                'dry_total_t': sum(dry_map.values()), 'wet_total_t': sum(wet_map.values())
            })
    pits_df = pd.DataFrame(pit_rows)
    return flows_df, pits_df
# ========= 距离/坑位导出 + 县级坑深自适应 + 气候缩放 =========
def compute_and_write_distances_and_base():
    """
    1) 读取乡镇与行政面积/GDP
    2) 气候因子（用三角分布期望）缩放镇级干基量
    3) 严格 2–5km + LP 满坑分配
    4) 按县级行政面积门槛自适应坑深 (5–10 m)
    5) 导出 county_inputs.xlsx 与三个 CSV + 两个调试 CSV
    """
    towns    = read_xlsx(TOWN_POINTS_FILE)
    counties = read_xlsx(COUNTY_DATA_FILE)
    admin_df = read_xlsx(ADMIN_AREA_FILE)

    # 列校验
    req_town = {'town_id','county_id','lon','lat', *SPECIES}
    miss_town = req_town - set(towns.columns)
    if miss_town:
        raise ValueError(f"{TOWN_POINTS_FILE} 缺少必须列: {sorted(miss_town)}")
    req_county = {'county_id','county_name','gdp'}
    miss_county = req_county - set(counties.columns)
    if miss_county:
        raise ValueError(f"{COUNTY_DATA_FILE} 缺少必须列: {sorted(miss_county)}")
    if 'county_id' not in admin_df.columns:
        raise ValueError(f"{ADMIN_AREA_FILE} 需要列 'county_id'")

    # —— ID 规范化 —— #
    towns['county_id'] = normalize_id(towns['county_id'])
    towns['town_id']   = normalize_id(towns['town_id'])
    counties['county_id']   = normalize_id(counties['county_id'])
    counties['county_name'] = counties['county_name'].astype(str).str.strip()
    admin_df['county_id']   = normalize_id(admin_df['county_id'])
    admin_df.columns = [str(c).strip() for c in admin_df.columns]

    # 去掉 county_id 为空的镇
    towns = towns[(towns['county_id']!='') & towns['county_id'].notna()].copy()

    # —— 强力数值清洗 —— #
    towns['lon'] = clean_numeric_series(towns['lon'])
    towns['lat'] = clean_numeric_series(towns['lat'])
    for s in SPECIES:
        towns[s] = clean_numeric_series(towns[s]).fillna(0).clip(lower=0)

    # 调试：过滤前后合计
    sum_before = {s: float(towns[s].sum(skipna=True)) for s in SPECIES}
    cnt_before = len(towns)

    # 坐标有效性 & 导出无效坐标
    ok = np.isfinite(towns['lon']) & np.isfinite(towns['lat'])
    bad_xy = towns.loc[~ok, ['county_id','town_id','lon','lat']]
    if not bad_xy.empty:
        bad_xy.to_csv(os.path.join(OUTPUT_DIR, 'DEBUG_无效坐标行.csv'),
                      index=False, encoding='utf-8-sig')
        print(f"[警告] 已导出 DEBUG_无效坐标行.csv：{len(bad_xy)} 行将被剔除")
    towns = towns.loc[ok].reset_index(drop=True)

    # 合并重复镇
    agg = {s:'sum' for s in SPECIES}; agg.update({'lon':'mean','lat':'mean'})
    towns = towns.groupby(['county_id','town_id'], as_index=False).agg(agg)

    sum_after = {s: float(towns[s].sum(skipna=True)) for s in SPECIES}
    cnt_after = len(towns)
    dbg_df = pd.DataFrame({
        '指标': ['过滤前总行数','过滤后总行数'] + [f'{sp}合计_过滤前' for sp in SPECIES] + [f'{sp}合计_过滤后' for sp in SPECIES],
        '值':   [cnt_before, cnt_after] + [sum_before[sp] for sp in SPECIES] + [sum_after[sp] for sp in SPECIES]
    })
    dbg_df.to_csv(os.path.join(OUTPUT_DIR, 'DEBUG_清洗前后_合计对比.csv'),
                  index=False, encoding='utf-8-sig')
    print("[提示] 已导出 DEBUG_清洗前后_合计对比.csv")

    # ===== 气候因子期望缩放 =====
    climate_means = climate_mean_factors()
    for s in SPECIES:
        towns[s] = towns[s] * climate_means[s]

    # 预备湿吨（用于加权距离）
    for s in SPECIES:
        towns[f'{s}_wet'] = towns[s] / np.maximum(1.0 - MOISTURE[s], 1e-9)
    towns['w_total_dry'] = towns[SPECIES].sum(axis=1)
    towns['w_total_wet'] = towns[[f'{s}_wet' for s in SPECIES]].sum(axis=1)

    # 行政面积 → m²（多口径兜底识别）
    def _row_to_m2(row):
        for c in ADMIN_AREA_COLS:
            if (c in admin_df.columns) and pd.notna(row.get(c, np.nan)):
                v = float(row[c])
                cn = c.lower()
                if ('km2' in cn) or ('公里' in c) or ('平方公里' in c):
                    return v * 1_000_000.0
                if ('mu' in cn) or ('亩' in c):
                    return v * MU_TO_M2
                return v
        return np.nan
    if 'admin_area_m2' not in admin_df.columns or admin_df['admin_area_m2'].isna().all():
        admin_df['admin_area_m2'] = admin_df.apply(_row_to_m2, axis=1)
    if admin_df['admin_area_m2'].isna().any():
        bad = admin_df.loc[admin_df['admin_area_m2'].isna(), ['county_id']]
        raise ValueError(f"{ADMIN_AREA_FILE} 未识别到这些县的行政面积：\n{bad.to_string(index=False)}")

    # ===== 分县运行 LP + 自适应坑深、统计导出 =====
    trace_rows, pit_summary_rows, county_area_rows, county_rows = [], [], [], []
    county_ids: List[str] = counties['county_id'].astype(str).tolist()

    for cid in county_ids:
        cname = counties.loc[counties['county_id']==cid, 'county_name'].values[0]
        g = towns.loc[towns['county_id']==cid].copy()

        if g.empty or float(g['w_total_dry'].sum()) <= 0:
            # 空县
            county_rows.append({'county_id':cid,'county_name':cname,'distance_overall':0.0,
                                'pit_lat':np.nan,'pit_lon':np.nan,
                                **{f'distance_{s}':0.0 for s in SPECIES},
                                **{f'distance_{s}_report':np.nan for s in SPECIES},
                                **{f'has_{s}':False for s in SPECIES},
                                **{f'mass_{s}':0.0 for s in SPECIES}})
            admin_m2 = float(admin_df.loc[admin_df['county_id']==cid,'admin_area_m2'].values[0]) \
                       if (admin_df['county_id']==cid).any() else np.nan
            county_area_rows.append({
                'county_id': cid, 'county_name': cname, 'admin_area_m2': admin_m2,
                'pit_depth_m': DEPTH_BASE, 'pit_count': 0,
                'pit_area_sum_m2': 0.0, 'pit_area_sum_mu': 0.0, 'pit_area_sum_ha': 0.0, 'pit_area_share': 0.0
            })
            continue

        flows_df, pits_df = lp_assign_for_county(g[['town_id','lat','lon']+SPECIES], cid, cname)

        # 镇—坑追溯聚合
        if not flows_df.empty:
            grp = flows_df.groupby(['county_id','county_name','town_id','town_lat','town_lon',
                                    'pit_id','pit_type','pit_lat','pit_lon','road_km_effective'], as_index=False)
            sum_df = grp.agg({'dry_t':'sum'}).rename(columns={'dry_t':'dry_total_t'})
            pivot = flows_df.pivot_table(index=['county_id','county_name','town_id','town_lat','town_lon',
                                                'pit_id','pit_type','pit_lat','pit_lon','road_km_effective'],
                                         columns='species', values='dry_t', aggfunc='sum', fill_value=0.0).reset_index()
            merged = pd.merge(sum_df, pivot, on=['county_id','county_name','town_id','town_lat','town_lon',
                                                 'pit_id','pit_type','pit_lat','pit_lon','road_km_effective'], how='left')
            merged = merged.sort_values(['county_id','town_id','pit_id'])
            trace_rows.append(merged)

        # 自适应坑深（5–10 m）
        V_total = float(pits_df['V_pit_m3'].sum()) if not pits_df.empty else 0.0
        row_admin = admin_df.loc[admin_df['county_id']==cid]
        if row_admin.empty:
            raise ValueError(f"行政面积表中缺少县 {cid}（{cname}）")
        admin_m2 = float(row_admin.iloc[0]['admin_area_m2'])
        if admin_m2 > 0 and V_total > 0:
            share_base = (V_total / DEPTH_BASE) / admin_m2
            if share_base > AREA_SHARE_THRESHOLD:
                depth_needed = V_total / (AREA_SHARE_THRESHOLD * admin_m2)
                pit_depth_county = min(max(DEPTH_BASE, depth_needed), DEPTH_CAP)
            else:
                pit_depth_county = DEPTH_BASE
        else:
            pit_depth_county = DEPTH_BASE

        if not pits_df.empty:
            pits_df = pits_df.copy()
            pits_df['A_top_m2'] = pits_df['V_pit_m3'] / pit_depth_county
            pits_df['A_top_mu'] = pits_df['A_top_m2'] / MU_TO_M2
            pits_df['A_top_ha'] = pits_df['A_top_m2'] / 10000.0
            pits_df['pit_depth_m'] = pit_depth_county
            pits_df = pits_df.sort_values(['pit_id'])
            for col in ['A_top_m2','A_top_mu','A_top_ha','V_pit_m3','pit_lat','pit_lon']:
                pits_df[col] = pits_df[col].astype(float).round(ROUND_N)
            pit_summary_rows.append(pits_df)

        A_sum = float(pits_df['A_top_m2'].sum()) if not pits_df.empty else 0.0
        pit_count = int(pits_df.shape[0]) if not pits_df.empty else 0
        area_share = (A_sum / admin_m2) if admin_m2 > 0 else 0.0
        county_area_rows.append({
            'county_id': cid, 'county_name': cname, 'admin_area_m2': admin_m2,
            'pit_depth_m': pit_depth_county, 'pit_count': pit_count,
            'pit_area_sum_m2': round(A_sum, ROUND_N), 'pit_area_sum_mu': round(A_sum / MU_TO_M2, ROUND_N),
            'pit_area_sum_ha': round(A_sum / 10000.0, ROUND_N), 'pit_area_share': round(area_share, ROUND_N)
        })

        # 县级距离（湿权）
        overall_num = overall_den = 0.0
        sp_num = {s:0.0 for s in SPECIES}; sp_den = {s:0.0 for s in SPECIES}
        for _, r in flows_df.iterrows():
            s = r['species']; wet = r['wet_t']; d = r['road_km_effective']
            overall_num += wet*d; overall_den += wet
            sp_num[s] += wet*d; sp_den[s] += wet

        county_row = {'county_id': cid, 'county_name': cname}
        county_row['distance_overall'] = round((overall_num/overall_den) if overall_den>0 else 0.0, ROUND_N)
        g_wet = g[[f'{s}_wet' for s in SPECIES]].sum(axis=1).to_numpy(float)
        w = np.maximum(g_wet, 0.0)
        if w.sum() > 0:
            latc = float(np.average(g['lat'].to_numpy(float), weights=w))
            lonc = float(np.average(g['lon'].to_numpy(float), weights=w))
        else:
            latc = float(g['lat'].mean()); lonc = float(g['lon'].mean())
        county_row['pit_lat'] = round(latc, ROUND_N)
        county_row['pit_lon'] = round(lonc, ROUND_N)
        for s in SPECIES:
            county_row[f'has_{s}'] = (float(g[s].sum()) > 0)
            county_row[f'mass_{s}'] = round(float(g[s].sum()), ROUND_N)
            if sp_den[s] > 0:
                dmean = sp_num[s] / sp_den[s]
                county_row[f'distance_{s}'] = round(dmean, ROUND_N)
                county_row[f'distance_{s}_report'] = round(dmean, ROUND_N)
            else:
                county_row[f'distance_{s}'] = 0.0
                county_row[f'distance_{s}_report'] = np.nan
        county_rows.append(county_row)

    # ===== 导出 =====
    pit_trace_df = pd.concat(trace_rows, ignore_index=True) if trace_rows else pd.DataFrame()
    pit_trace_cols = ['county_id','county_name','pit_id','pit_type','pit_lat','pit_lon',
                      'town_id','town_lat','town_lon','road_km_effective','dry_total_t'] + SPECIES
    keep = [c for c in pit_trace_cols if c in pit_trace_df.columns]
    pit_trace_df = pit_trace_df[keep]
    pit_trace_df.to_csv(os.path.join(OUTPUT_DIR,"坑位明细_2-5km.csv"), index=False, encoding='utf-8-sig')

    pit_summary_df = pd.concat(pit_summary_rows, ignore_index=True) if pit_summary_rows else pd.DataFrame()
    pit_summary_df.to_csv(os.path.join(OUTPUT_DIR,"坑位坐标与面积.csv"), index=False, encoding='utf-8-sig')

    county_area_df = pd.DataFrame(county_area_rows)
    county_area_df.to_csv(os.path.join(OUTPUT_DIR,"县级坑位面积汇总.csv"), index=False, encoding='utf-8-sig')

    dist_df = pd.DataFrame(county_rows)
    dist_df['county_id'] = dist_df['county_id'].astype(str).str.strip()
    gdp_df = counties[['county_id', 'gdp']].copy()
    gdp_df['county_id'] = gdp_df['county_id'].astype(str).str.strip()
    dist_df = dist_df.merge(gdp_df, on='county_id', how='left')

    if dist_df['gdp'].isna().any():
        bad = dist_df.loc[dist_df['gdp'].isna(), ['county_id','county_name']]
        raise ValueError(f"以下县 gdp 缺失，请在 {COUNTY_DATA_FILE} 补齐：\n{bad.to_string(index=False)}")

    cols_order = (
        ['county_id','county_name','gdp','pit_lat','pit_lon','distance_overall'] +
        [f'distance_{s}' for s in SPECIES] +
        [f'distance_{s}_report' for s in SPECIES] +
        [f'has_{s}' for s in SPECIES] +
        [f'mass_{s}' for s in SPECIES]
    )
    keep_cols = [c for c in cols_order if c in dist_df.columns]
    dist_df[keep_cols].to_csv(os.path.join(OUTPUT_DIR,"分品类平均距离.csv"), index=False, encoding='utf-8-sig')

    # county_inputs.xlsx（供成本）
    base = pd.DataFrame({
        'county_id': dist_df['county_id'],
        'county_name': dist_df['county_name'],
        'gdp': dist_df['gdp'],
        'pit_lat': dist_df['pit_lat'],
        'pit_lon': dist_df['pit_lon'],
        'distance_overall': dist_df['distance_overall'],
        'distance': dist_df['distance_overall'],
    })
    for s in SPECIES:
        base[f'distance_{s}'] = dist_df[f'distance_{s}']
        base[s] = dist_df[f'mass_{s}']
    base = base.merge(county_area_df[['county_id','pit_depth_m']], on='county_id', how='left')
    base.to_excel(BASE_XLSX, index=False)
    print(f"已覆盖写出：{BASE_XLSX}")

    # 统计提示
    pos_cnt = int((base[SPECIES].sum(axis=1) > 0).sum())
    print(f"[提示] county_inputs.xlsx 中干吨>0的县数：{pos_cnt} / {len(base)}")

    return dist_df, pit_summary_df, county_area_df
# ========= 成本模块 =========
import numpy as np
np.random.seed(42)
N = 5000
r, project_life = 0.08, 20
replacement_cycle = 10
hours_excavator, hours_injector, hours_compactor = 1800, 700, 700
ins_rate, maint_rate = 0.005, 0.04

SECTOR_NAMES = [
    '材料成本', '运输成本', '干燥成本', '挖掘设备', '膜内衬',
    '注氮设备', '压实设备', '监测成本', '土地租赁'
]

# —— 材料参数（干基）：价格/碳含量/初始含水 等 ——（por 只保留上下界用于夹限）
materials = {
    "稻谷": {"price_center": 250, "por": (0.758, 0.728, 0.788),
             "carbon": (0.45, 0.015, 0.42, 0.48), "mc0": 20.0},
    "小麦": {"price_center": 230, "por": (0.770, 0.740, 0.800),
             "carbon": (0.45, 0.015, 0.42, 0.48), "mc0": 20.0},
    "玉米": {"price_center": 240, "por": (0.749, 0.719, 0.779),
             "carbon": (0.45, 0.015, 0.42, 0.48), "mc0": 20.0},
    "其他秸秆": {"price_center": 240, "por": (0.767, 0.737, 0.797),
                 "carbon": (0.45, 0.015, 0.42, 0.48), "mc0": 20.0},
    "林业生长": {"price_center": 300, "por": (0.724, 0.694, 0.754),
                 "carbon": (0.47, 0.015, 0.44, 0.50), "mc0": 25.0},
}
names = list(materials.keys())

from scipy.stats import truncnorm
def sample_truncnorm(mu, sd, low, high, size=1):
    a, b = (low - mu)/sd, (high - mu)/sd
    return truncnorm.rvs(a, b, loc=mu, scale=sd, size=size).flatten()
def sample_triangular(low, mode, high, size=1):
    return np.random.triangular(low, mode, high, size=size).flatten()

# GDP 缩放
BETA_WAGE_SPEC = ('tn', 0.50, 0.10, 0.20, 0.80)
BETA_PUR_SPEC  = ('tn', 0.25, 0.10, 0.00, 0.60)
BETA_LAND_SPEC = ('tn', 0.30, 0.10, 0.10, 0.60)
GDP_REF_METHOD = 'median'
GDP_SCALE_CLIP = (0.70, 1.60)

def sample_beta(spec, size):
    if isinstance(spec, (int, float)): return np.full(size, float(spec))
    kind, *p = spec
    if kind == 'tri':
        low, mode, high = p; return sample_triangular(low, mode, high, size)
    elif kind == 'tn':
        mu, sd, low, high = p; return sample_truncnorm(mu, sd, low, high, size)
    else:
        raise ValueError("beta spec 仅支持 float/'tri'/'tn'")

def gdp_scale_vec(gdp_i_scalar, gdp_ref_scalar, beta_vec, clip=GDP_SCALE_CLIP):
    ratio = max(gdp_i_scalar, 1e-12) / max(gdp_ref_scalar, 1e-12)
    s = ratio ** beta_vec
    return np.clip(s, clip[0], clip[1])

def sample_aux_worker_rate_base(size=1): return sample_truncnorm(25, 5, 15, 35, size)
def sample_tech_worker_rate_base(size=1): return sample_truncnorm(40, 8, 30, 60, size)
def sample_salvage_rate(size=1): return sample_triangular(0.10, 0.15, 0.20, size)
def sample_fuel_price(size=1): return sample_truncnorm(7.0, (8.0-6.0)/6, 6.0, 8.0, size)
def sample_elec_price(size=1): return sample_truncnorm(0.6, (0.65-0.55)/6.0, 0.55, 0.65, size)

def annualized_capex_general(inv, replacement_cycle, project_life, r, salvage_rate):
    SV = salvage_rate * inv
    total_pv = inv.copy()
    n_replace = (project_life - 1) // replacement_cycle
    for k in range(1, n_replace + 1):
        t = k * replacement_cycle
        df = 1 / (1 + r) ** t
        total_pv = total_pv - SV * df + inv * df
    total_pv = total_pv - SV / (1 + r) ** project_life
    crf = r * (1 + r) ** project_life / ((1 + r) ** project_life - 1)
    return total_pv * crf

# 设备基线
baseline_excavation_fuel   = 25.0
baseline_injection_rate    = 750.0
baseline_injection_energy  = 0.225
baseline_compaction_rate   = 9000.0
baseline_compaction_fuel   = 22.0

def compute_film_area_from_top(A_top, depth, mode="six_faces", use_waste=False, size=None):
    if size is None: size = len(A_top)
    if mode == "top":
        film_area = A_top
    elif mode == "top_bottom":
        film_area = 2.0 * A_top
    else:
        film_area = 2.0 * A_top + 4.0 * np.sqrt(np.maximum(A_top, 0.0)) * depth
    if use_waste:
        waste = sample_truncnorm(1.08, (1.15 - 1.00) / 6.0, 1.00, 1.15, size=size)
        film_area = film_area * waste
    return film_area

def compute_membrane_OPEX_total(film_area_tot, wage_scale, size=None):
    if size is None: size = film_area_tot.shape[0]
    price = sample_truncnorm(3, 0.5, 2, 4, size=size)
    lay_rate_main = sample_truncnorm(0.008, 0.002, 0.005, 0.015, size=size)  # h/m²
    tech = sample_tech_worker_rate_base(size=size) * wage_scale
    aux  = sample_aux_worker_rate_base(size=size)  * wage_scale
    aux_rate = sample_triangular(0.1, 0.2, 0.3, size=size)
    material_cost = film_area_tot * price
    labour_cost   = film_area_tot * (lay_rate_main * tech + aux_rate * aux)
    return material_cost + labour_cost

def compute_monitor_TOTAL_and_rate(area_tot, elec_price, wage_scale, size=None):
    if size is None: size = area_tot.shape[0]
    MU_TO_M2 = 666.7
    cover_area = 50 * MU_TO_M2  # 50 亩/台
    n_dev_cont = area_tot / cover_area
    n_dev = np.ceil(n_dev_cont)
    unit_dev = sample_truncnorm(25000, 2500, 20000, 30000, size=size)
    cap = n_dev * unit_dev
    ins_rate, maint_rate = 0.005, 0.04
    ins_maint = cap * (ins_rate + maint_rate)
    energy = n_dev * 8760 * sample_truncnorm(0.6, 0.06, 0.5, 0.7, size=size) * elec_price
    samp = n_dev * sample_truncnorm(3000, 600, 1500, 4500, size=size)
    tech_h = sample_triangular(0.05, 0.1, 0.2, size=size) * 365
    aux_h  = sample_triangular(0.1, 0.2, 0.3, size=size) * 365
    tech = sample_tech_worker_rate_base(size=size) * wage_scale
    aux  = sample_aux_worker_rate_base(size=size)  * wage_scale
    labour = n_dev * (tech * tech_h + aux * aux_h)
    total = cap + ins_maint + energy + samp + labour
    rate_area = np.where(area_tot>1e-9, total/area_tot, 0.0)
    return total, rate_area

def compute_natural_drying_rates(yard_area_tot, wet_mass_tot, wage_scale, land_scale, size=None):
    if size is None: size = len(yard_area_tot)
    SMALL = 1e-9
    drying_days    = sample_triangular(50, 60, 70, size=size)
    hours_per_m2   = sample_truncnorm(0.02, 0.005, 0.01, 0.03, size=size)
    hours_per_ton  = sample_truncnorm(0.15, 0.03, 0.10, 0.20, size=size)
    labor_rate     = sample_truncnorm(25, 5, 15, 35, size=size) * wage_scale
    daily_land_rate = (sample_triangular(1.0, 1.5, 2.0, size=size) * land_scale) / 2.0 / 365.0
    land_total     = yard_area_tot * daily_land_rate * drying_days
    turnover_total = yard_area_tot * hours_per_m2  * labor_rate
    collect_total  = wet_mass_tot  * hours_per_ton * labor_rate
    total = land_total + turnover_total + collect_total
    rate_land_area      = np.where(yard_area_tot>SMALL, land_total     / yard_area_tot, 0.0)
    rate_turnover_area  = np.where(yard_area_tot>SMALL, turnover_total / yard_area_tot, 0.0)
    rate_collect_wetton = np.where(wet_mass_tot>SMALL, collect_total   / wet_mass_tot,  0.0)
    return total, rate_land_area, rate_turnover_area, rate_collect_wetton

def load_county_data(input_path: str):
    df = pd.read_excel(input_path)
    species_cols = names
    required = ['county_id', 'county_name', 'gdp', 'pit_depth_m'] + species_cols
    miss = [c for c in required if c not in df.columns]
    if miss:
        raise ValueError(f"{input_path} 缺少必要列: {miss}")

    has_unified_dist = 'distance' in df.columns
    has_species_dist = any((f'distance_{s}' in df.columns) for s in species_cols)
    if not has_unified_dist and not has_species_dist:
        raise ValueError(f"{input_path} 需要 'distance' 或 'distance_品类' 列")

    rows = []
    for _, r in df.iterrows():
        county_id = str(r['county_id'])
        county_name = str(r['county_name'])
        species_dry = {s: float(r.get(s, 0.0)) for s in species_cols}
        gdp_val = float(r['gdp'])
        pit_depth_m = float(r.get('pit_depth_m', 5.0))

        if has_species_dist:
            dist_map = {}
            default_val = float(r['distance']) if has_unified_dist and pd.notna(r['distance']) else 0.0
            if default_val != 0.0:
                dist_map['_default'] = default_val
            for s in species_cols:
                col = f'distance_{s}'
                if col in df.columns and pd.notna(r.get(col, np.nan)):
                    dist_map[s] = float(r[col])
            county_distance = dist_map if dist_map else (float(r['distance']) if has_unified_dist else 0.0)
        else:
            county_distance = float(r['distance'])

        rows.append({'county_id': county_id, 'county_name': county_name,
                     'species_dry': species_dry, 'county_distance': county_distance,
                     'gdp': gdp_val, 'pit_depth_m': pit_depth_m})

    gdp_series = pd.Series([x['gdp'] for x in rows])
    gdp_ref = gdp_series.median()
    return rows, gdp_ref

def analyze_county(county_id, county_name, species_dry_matter, county_distance,
                   county_gdp, gdp_ref, pit_depth_m,
                   beta_wage_spec=BETA_WAGE_SPEC, beta_pur_spec=BETA_PUR_SPEC, beta_land_spec=BETA_LAND_SPEC):
    print(f"分析 {county_name} ({county_id}) ...")
    EXCHANGE_RATE = 7.1428; SMALL = 1e-9

    species_dry_matter = {k: (0.0 if (v is None or not np.isfinite(float(v))) else float(v))
                          for k, v in species_dry_matter.items()}
    if sum(float(species_dry_matter.get(n, 0.0)) for n in names) <= 0:
        return {
            'county_id': county_id, 'county_name': county_name,
            'overall_unit_cost_mean_usd': np.nan,
            'county_total_co2_mean_t': np.nan,
            'county_total_cost_mean_usd': np.nan,
            'species_unit_cost_mean_usd': {sp: np.nan for sp in names},
            'sector_unit_cost_mean_usd': {sec: np.nan for sec in SECTOR_NAMES},
            'audit_table': pd.DataFrame()
        }

    # 县级共享抽样
    beta_wage_vec = sample_beta(beta_wage_spec, N)
    beta_pur_vec  = sample_beta(beta_pur_spec,  N)
    beta_land_vec = sample_beta(beta_land_spec, N)
    wage_scale = gdp_scale_vec(county_gdp, gdp_ref, beta_wage_vec, GDP_SCALE_CLIP)
    pur_scale  = gdp_scale_vec(county_gdp, gdp_ref, beta_pur_vec,  GDP_SCALE_CLIP)
    land_scale = gdp_scale_vec(county_gdp, gdp_ref, beta_land_vec, GDP_SCALE_CLIP)
    audit = pd.DataFrame({'beta_wage': beta_wage_vec, 'beta_pur': beta_pur_vec, 'beta_land': beta_land_vec,
                          'wage_scale': wage_scale, 'pur_scale': pur_scale, 'land_scale': land_scale})

    fuel_price   = sample_fuel_price(size=N)
    elec_price   = sample_elec_price(size=N)
    transport_rate = sample_triangular(0.8, 1.0, 1.2, size=N)

    # 设备参数
    exc_rate = sample_truncnorm(165.0, 5.0, 150.0, 180.0, size=N)
    exc_fuel_rate = sample_truncnorm(25.0, 25.0*0.05/1.96, 25.0*0.95, 25.0*1.05, size=N)
    exc_unit_price = sample_truncnorm(600000, 60000, 480000, 720000, size=N)

    cp_rate = sample_truncnorm(9000.0, 9000.0*0.05/1.96, 9000.0*0.95, 9000.0*1.05, size=N)
    cp_fuel_rate = sample_truncnorm(22.0, 22.0*0.05/1.96, 22.0*0.95, 22.0*1.05, size=N)
    cp_unit_price = sample_truncnorm(400000, 40000, 320000, 480000, size=N)

    inj_rate = sample_truncnorm(750.0, 750.0*0.05/1.96, 750.0*0.95, 750.0*1.05, size=N)
    inj_energy_cons = sample_truncnorm(0.225, 0.225*0.05/1.96, 0.225*0.95, 0.225*1.05, size=N)
    inj_unit_price = sample_truncnorm(1000000, 100000, 800000, 1200000, size=N)

    pit_depth = float(pit_depth_m) if np.isfinite(pit_depth_m) and pit_depth_m>0 else 5.0

    # 容器
    area_by = {n: np.zeros(N) for n in names}
    yard_area_by = {n: np.zeros(N) for n in names}
    wet_mass_by = {n: np.zeros(N) for n in names}
    exc_hrs_by = {n: np.zeros(N) for n in names}
    pore_hrs_by= {n: np.zeros(N) for n in names}
    cp_hrs_by  = {n: np.zeros(N) for n in names}
    price_by   = {n: np.zeros(N) for n in names}
    trans_by   = {n: np.zeros(N) for n in names}
    dry_opex_by= {n: np.zeros(N) for n in names}
    exc_opex_by= {n: np.zeros(N) for n in names}
    inj_opex_by= {n: np.zeros(N) for n in names}
    cp_opex_by = {n: np.zeros(N) for n in names}
    land_by    = {n: np.zeros(N) for n in names}
    species_co2_t = {n: np.zeros(N) for n in names}
    bulk_wet_init_by = {n: np.zeros(N) for n in names}

    # —— 与上版一致：用 ρ_b（三角）+ ρ_s（三角）推导 ε，并夹到 materials['por'] 上下界 —— #
    for n in names:
        M_dry = float(species_dry_matter.get(n, 0.0))
        if M_dry <= 0: continue

        # 价格/碳/初水分
        mu_c, sd_c, low_c, high_c    = materials[n]['carbon']
        carbon_frac = sample_truncnorm(mu_c, sd_c, low_c, high_c, size=N)
        eff         = sample_truncnorm(0.95, 0.025, 0.90, 1.00, size=N)
        price_center = materials[n]['price_center']
        price_u = sample_truncnorm(price_center, 50, price_center-50, price_center+50, size=N) * \
                  gdp_scale_vec(county_gdp, gdp_ref, sample_beta(BETA_PUR_SPEC, N), GDP_SCALE_CLIP)
        price_by[n] = price_u * M_dry
        mc_initial = materials[n]['mc0'] / 100.0

        # 距离
        if isinstance(county_distance, dict):
            dist_val = float(county_distance.get(n, county_distance.get('_default', 0.0)))
        else:
            dist_val = float(county_distance)
        dist = np.full(N, dist_val)

        # —— 关键：ρ_b & ρ_s —— #
        bulk_lo, bulk_md, bulk_hi = BULK_TRI[n]
        rho_b = sample_triangular(bulk_lo, bulk_md, bulk_hi, size=N)   # 压实后干基堆密 t/m3
        rho_s = sample_triangular(*RHO_SOLID_TRI, size=N)              # 颗粒真密度 t/m3

        # ε = 1 - ρ_b/ρ_s，并夹到原材料给的上下界
        _, por_lo, por_hi = materials[n]['por']
        eps_phys = 1.0 - (rho_b / np.maximum(rho_s, SMALL))
        por = np.clip(eps_phys, por_lo, por_hi)

        # 干->湿：运输/干燥用
        mass_wet   = M_dry / max(1.0 - mc_initial, 1e-9)
        wet_mass_by[n] = np.full(N, mass_wet)
        trans_by[n] = dist * transport_rate * mass_wet

        # 坑体体积/面积/孔隙体积（按 ρ_b）
        vol  = M_dry / np.maximum(rho_b, 1e-9)
        area = vol / pit_depth
        pore_vol = vol * por
        area_by[n] = area

        # 自然干燥堆场近似：以 ρ_b 折算到湿堆密（与上版同口径）
        bulk_wet_init = rho_b / np.maximum(1.0 - mc_initial, 1e-9)
        bulk_wet_init_by[n] = bulk_wet_init
        yard_area_by[n] = (mass_wet / np.maximum(bulk_wet_init, 1e-9)) / 0.6 * 1.5

        # 人工/能源价格与倍率
        wage_scale_vec = gdp_scale_vec(county_gdp, gdp_ref, sample_beta(BETA_WAGE_SPEC, N), GDP_SCALE_CLIP)
        land_scale_vec = gdp_scale_vec(county_gdp, gdp_ref, sample_beta(BETA_LAND_SPEC, N), GDP_SCALE_CLIP)
        tech_rate = sample_tech_worker_rate_base(size=N) * wage_scale_vec
        aux_rate  = sample_aux_worker_rate_base(size=N)  * wage_scale_vec
        af = sample_triangular(0.1, 0.2, 0.3, size=N)
        fuel_price_vec = sample_fuel_price(size=N)
        elec_price_vec = sample_elec_price(size=N)

        # 挖掘 OPEX
        exc_hrs = vol / np.maximum(exc_rate, 1e-9)
        exc_hrs_by[n] = exc_hrs
        exc_opex_by[n] = exc_hrs * (tech_rate + af * aux_rate) + exc_hrs * \
                         sample_truncnorm(25.0, 25.0*0.05/1.96, 25.0*0.95, 25.0*1.05, size=N) * fuel_price_vec

        # 注氮 OPEX（按孔隙体积）
        inj_hrs = pore_vol / np.maximum(inj_rate, 1e-9)
        pore_hrs_by[n] = inj_hrs
        inj_opex_by[n] = inj_hrs * (tech_rate + af * aux_rate) + pore_vol * \
                         sample_truncnorm(0.225, 0.225*0.05/1.96, 0.225*0.95, 0.225*1.05, size=N) * elec_price_vec

        # 压实 OPEX（按面积）
        cp_hrs = 5 * (area / np.maximum(cp_rate, 1e-9))
        cp_hrs_by[n] = cp_hrs
        cp_opex_by[n] = cp_hrs * (tech_rate + af * aux_rate) + cp_hrs * \
                        sample_truncnorm(22.0, 22.0*0.05/1.96, 22.0*0.95, 22.0*1.05, size=N) * fuel_price_vec

        # 土地租赁（坑体用地）
        land_rate = sample_triangular(1.0, 1.5, 2.0, size=N) * land_scale_vec
        land_by[n] = area * land_rate

        # CO₂
        Q_co2 = carbon_frac * (44.0/12.0) * M_dry * eff
        species_co2_t[n] = Q_co2

    # 形状自检
    def _chk(name, dct):
        for k, v in dct.items():
            arr = np.asarray(v)
            if arr.shape != (N,):
                raise RuntimeError(f"{name}[{k}] 形状异常：{arr.shape}，应为 {(N,)}")
    for name_, dct_ in [('area_by',area_by), ('wet_mass_by',wet_mass_by),
                        ('exc_hrs_by',exc_hrs_by), ('pore_hrs_by',pore_hrs_by), ('cp_hrs_by',cp_hrs_by)]:
        _chk(name_, dct_)

    # 县级合计
    exc_hrs_tot = np.sum([exc_hrs_by[n] for n in names], axis=0)
    inj_hrs_tot = np.sum([pore_hrs_by[n] for n in names], axis=0)
    cp_hrs_tot  = np.sum([cp_hrs_by[n]  for n in names], axis=0)
    area_tot    = np.sum([area_by[n]    for n in names], axis=0)
    wet_mass_tot= np.sum([wet_mass_by[n] for n in names], axis=0)

    salvage = sample_salvage_rate(size=N)

    # 年金化 CAPEX + 保维摊销到工时
    units_exc = np.ceil(exc_hrs_tot / hours_excavator)
    dep_exc   = annualized_capex_general(units_exc * sample_truncnorm(600000, 60000, 480000, 720000, size=N),
                                         replacement_cycle, project_life, r, salvage)
    cap_exc   = units_exc * sample_truncnorm(600000, 60000, 480000, 720000, size=N)
    ins_mt_exc= cap_exc * (ins_rate + maint_rate)
    rate_exc_cap = np.where(exc_hrs_tot>SMALL, (dep_exc + ins_mt_exc) / exc_hrs_tot, 0.0)

    units_inj = np.ceil(inj_hrs_tot / hours_injector)
    dep_inj   = annualized_capex_general(units_inj * sample_truncnorm(1000000, 100000, 800000, 1200000, size=N),
                                         replacement_cycle, project_life, r, salvage)
    cap_inj   = units_inj * sample_truncnorm(1000000, 100000, 800000, 1200000, size=N)
    ins_mt_inj= cap_inj * (ins_rate + maint_rate)
    rate_inj_cap = np.where(inj_hrs_tot>SMALL, (dep_inj + ins_mt_inj) / inj_hrs_tot, 0.0)

    units_cp  = np.ceil(cp_hrs_tot  / hours_compactor)
    dep_cp    = annualized_capex_general(units_cp * sample_truncnorm(400000, 40000, 320000, 480000, size=N),
                                         replacement_cycle, project_life, r, salvage)
    cap_cp    = units_cp * sample_truncnorm(400000, 40000, 320000, 480000, size=N)
    ins_mt_cp = cap_cp * (ins_rate + maint_rate)
    rate_cp_cap = np.where(cp_hrs_tot>SMALL, (dep_cp + ins_mt_cp) / cp_hrs_tot, 0.0)

    # 监测 & 覆膜
    mon_total_rmb, rate_mon = compute_monitor_TOTAL_and_rate(
        area_tot, sample_elec_price(size=N),
        gdp_scale_vec(county_gdp, gdp_ref, sample_beta(BETA_WAGE_SPEC, N), GDP_SCALE_CLIP), size=N
    )
    film_area_tot = compute_film_area_from_top(area_tot, pit_depth, "six_faces", False, size=N)
    mem_opex_total = compute_membrane_OPEX_total(
        film_area_tot, gdp_scale_vec(county_gdp, gdp_ref, sample_beta(BETA_WAGE_SPEC, N), GDP_SCALE_CLIP), size=N
    )
    rate_mem_area  = np.where(area_tot>SMALL, mem_opex_total / area_tot, 0.0)

    # 自然干燥
    stack_h = sample_triangular(0.4, 0.6, 0.8, size=N)
    yard_area_by2 = {n: (wet_mass_by[n]) / np.maximum(bulk_wet_init_by[n], 1e-9) / np.maximum(stack_h, 1e-9) * 1.5
                     for n in names}
    yard_area_tot = np.sum([yard_area_by2[n] for n in names], axis=0)
    natdry_total_rmb, rate_land_area, rate_turnover_area, rate_collect_wetton = compute_natural_drying_rates(
        yard_area_tot, wet_mass_tot,
        gdp_scale_vec(county_gdp, gdp_ref, sample_beta(BETA_WAGE_SPEC, N), GDP_SCALE_CLIP),
        gdp_scale_vec(county_gdp, gdp_ref, sample_beta(BETA_LAND_SPEC, N), GDP_SCALE_CLIP),
        size=N
    )
    for n in names:
        dry_opex_by[n] = (rate_land_area + rate_turnover_area) * yard_area_by2[n] + rate_collect_wetton * wet_mass_by[n]

    # 逐品类成本
    species_total_cost_rmb = {}
    for n in names:
        direct = (price_by[n] + trans_by[n] + dry_opex_by[n] +
                  exc_opex_by[n] + inj_opex_by[n] + cp_opex_by[n] +
                  land_by[n])
        alloc = (rate_exc_cap * exc_hrs_by[n] + rate_inj_cap * pore_hrs_by[n] +
                 rate_cp_cap  * cp_hrs_by[n]  + rate_mon * area_by[n] +
                 rate_mem_area* area_by[n])
        species_total_cost_rmb[n] = direct + alloc

    total_co2_sum = np.zeros(N)
    for n in names: total_co2_sum += species_co2_t[n]
    total_cost_rmb = np.sum([species_total_cost_rmb[n] for n in names], axis=0)
    total_cost_usd = total_cost_rmb / EXCHANGE_RATE

    overall_unit_cost = np.where(total_co2_sum > 0, total_cost_usd / total_co2_sum, np.nan)
    overall_unit_cost_mean_usd = float(np.nanmean(overall_unit_cost))
    county_total_co2_mean_t    = float(np.nanmean(total_co2_sum))
    county_total_cost_mean_usd = float(np.nanmean(total_cost_usd))

    species_unit_cost_mean_usd = {}
    for n in names:
        Q = species_co2_t[n]; C_usd = species_total_cost_rmb[n] / EXCHANGE_RATE
        uc = np.where(Q > 0, C_usd / Q, np.nan)
        species_unit_cost_mean_usd[n] = float(np.nanmean(uc))

    def _uc_mean(cost_rmb):
        return float(np.nanmean(np.where(total_co2_sum > 0, (cost_rmb / EXCHANGE_RATE) / total_co2_sum, np.nan)))
    exc_total_rmb = np.sum([exc_opex_by[n] for n in names], axis=0) + rate_exc_cap * exc_hrs_tot
    inj_total_rmb = np.sum([inj_opex_by[n] for n in names], axis=0) + rate_inj_cap * inj_hrs_tot
    cp_total_rmb  = np.sum([cp_opex_by[n]  for n in names], axis=0) + rate_cp_cap  * cp_hrs_tot
    trans_total_rmb = np.sum([trans_by[n] for n in names], axis=0)
    price_total_rmb = np.sum([price_by[n] for n in names], axis=0)
    mon_total_rmb   = rate_mon * area_tot
    mem_total_rmb   = rate_mem_area * area_tot
    dry_total_rmb   = natdry_total_rmb

    sector_map = {
        '材料成本': price_total_rmb,
        '运输成本': trans_total_rmb,
        '干燥成本': dry_total_rmb,
        '挖掘设备': exc_total_rmb,
        '膜内衬': mem_total_rmb,
        '注氮设备': inj_total_rmb,
        '压实设备': cp_total_rmb,
        '监测成本': mon_total_rmb,
        '土地租赁': np.sum([land_by[n] for n in names], axis=0),
    }
    sector_unit_cost_mean_usd = {sec: _uc_mean(val) for sec, val in sector_map.items()}

    return {
        'county_id': county_id, 'county_name': county_name,
        'overall_unit_cost_mean_usd': overall_unit_cost_mean_usd,
        'county_total_co2_mean_t':    county_total_co2_mean_t,
        'county_total_cost_mean_usd': county_total_cost_mean_usd,
        'species_unit_cost_mean_usd': species_unit_cost_mean_usd,
        'sector_unit_cost_mean_usd':  sector_unit_cost_mean_usd,
        'audit_table': audit
    }

# ========= 主程序 =========
if __name__ == "__main__":
    # 1) 距离预处理 + LP 分配 + 县级坑深自适应（产出3个CSV + county_inputs.xlsx）
    dist_df, pit_summary_df, county_area_df = compute_and_write_distances_and_base()

    # 2) 载入 county_inputs.xlsx 并运行成本模块
    rows, gdp_ref = load_county_data(BASE_XLSX)
    unit_cost_records, sector_cost_records = [], []

    for item in rows:
        res = analyze_county(
            county_id=item['county_id'],
            county_name=item['county_name'],
            species_dry_matter=item['species_dry'],
            county_distance=item['county_distance'],
            county_gdp=item['gdp'], gdp_ref=gdp_ref,
            pit_depth_m=item['pit_depth_m'],
        )
        if AUDIT_EXPORT and isinstance(res.get('audit_table'), pd.DataFrame) and not res['audit_table'].empty:
            safe_name = f"{item['county_name']}_{item['county_id']}".replace('/', '_')
            audit_path = f"{OUTPUT_DIR}/{safe_name}_GDP_scaling_audit.csv"
            res['audit_table'].to_csv(audit_path, index=False)

        rec = {
            'county_id': res['county_id'], 'county_name': res['county_name'],
            '整体单位成本_均值(USD/tCO₂)': round(res['overall_unit_cost_mean_usd'], ROUND_N),
            '县_总封存量_均值(tCO₂)':      round(res['county_total_co2_mean_t'], ROUND_N),
            '县_总成本_均值(USD)':          round(res['county_total_cost_mean_usd'], ROUND_N)
        }
        for sp in names:
            rec[f'{sp}_单位成本_均值(USD/tCO₂)'] = round(res['species_unit_cost_mean_usd'].get(sp, np.nan), ROUND_N)
        unit_cost_records.append(rec)

        rec2 = {'county_id': res['county_id'], 'county_name': res['county_name']}
        for sec in SECTOR_NAMES:
            rec2[f'{sec}_单位成本_均值(USD·tCO₂⁻¹)'] = round(res['sector_unit_cost_mean_usd'].get(sec, np.nan), ROUND_N)
        sector_cost_records.append(rec2)

    unit_cost_df   = pd.DataFrame(unit_cost_records)
    sector_cost_df = pd.DataFrame(sector_cost_records)

    # —— 全国整体单位成本口径 —— #
    overall_col  = '整体单位成本_均值(USD/tCO₂)'
    w_col        = '县_总封存量_均值(tCO₂)'
    cost_sum_col = '县_总成本_均值(USD)'

    v = unit_cost_df[overall_col].to_numpy(dtype=float)
    w = unit_cost_df[w_col].to_numpy(dtype=float)
    mask = np.isfinite(v) & np.isfinite(w) & (w > 0)
    national_weighted_mean = float(np.average(v[mask], weights=w[mask])) if mask.any() else np.nan
    num = float(unit_cost_df[cost_sum_col].sum(skipna=True))
    den = float(unit_cost_df[w_col].sum(skipna=True))
    national_ratio_of_sums = (num / den) if den > 0 else np.nan
    national_median = float(unit_cost_df[overall_col].median(skipna=True))

    national_stats_df = pd.DataFrame({
        '指标': [
            '全国单位成本（封存量加权均值）',
            '全国单位成本（Σ成本/Σ封存量）',
            '全国单位成本（未加权中位数·参考）'
        ],
        '整体单位成本(USD/tCO₂)': [
            round(national_weighted_mean, ROUND_N),
            round(national_ratio_of_sums, ROUND_N),
            round(national_median, ROUND_N)
        ]
    })

    # —— 导出到 Excel —— #
    out_xlsx = f'{OUTPUT_DIR}/县级横表.xlsx'
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    unit_cols = ['county_id','county_name',
                 '整体单位成本_均值(USD/tCO₂)',
                 '县_总封存量_均值(tCO₂)','县_总成本_均值(USD)'] + \
                [f'{sp}_单位成本_均值(USD/tCO₂)' for sp in names]
    unit_cols = [c for c in unit_cols if c in unit_cost_df.columns]
    unit_cost_df = unit_cost_df[unit_cols]

    sector_cols = ['county_id','county_name'] + \
                  [f'{sec}_单位成本_均值(USD·tCO₂⁻¹)' for sec in SECTOR_NAMES]
    sector_cols = [c for c in sector_cols if c in sector_cost_df.columns]
    sector_cost_df = sector_cost_df[sector_cols]

    with pd.ExcelWriter(out_xlsx) as writer:
        unit_cost_df.to_excel(writer, sheet_name='单位成本', index=False)
        sector_cost_df.to_excel(writer, sheet_name='环节成本(USD·tCO₂⁻¹)', index=False)
        national_stats_df.to_excel(writer, sheet_name='全国整体单位成本', index=False)
        if 'county_id' in dist_df.columns:
            cols = ['county_id','county_name','pit_lat','pit_lon','distance_overall'] + \
                   [f'distance_{s}' for s in names]
            keep_cols = [c for c in cols if c in dist_df.columns]
            (dist_df[keep_cols].round(ROUND_N)).to_excel(writer, sheet_name='距离信息(道路口径)', index=False)
        if 'county_id' in pit_summary_df.columns:
            pit_summary_df.to_excel(writer, sheet_name='坑位坐标与面积', index=False)
        if 'county_id' in county_area_df.columns:
            county_area_df.to_excel(writer, sheet_name='县级坑位面积汇总', index=False)

    print("完成：", out_xlsx)
    print("工作表：'单位成本'、'环节成本(USD·tCO₂⁻¹)'、'全国整体单位成本'、'距离信息(道路口径)'、'坑位坐标与面积'、'县级坑位面积汇总' 已就绪。")
