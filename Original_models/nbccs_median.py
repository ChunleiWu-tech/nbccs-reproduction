# -*- coding: utf-8 -*-
"""
NBCCS_DirectPurchase_WithDrying_WetTransport.py

对齐要点（与B一致）：
- 采购价分布：TruncNorm(center, sd=50, bounds=[center-50, center+50])
- 抽样顺序：climate → ρ_b → carbon → fuel → elec → eff → price_dry
- 采购口径：dry_matter_fixed = mass_wet_base * ((100 - mc_initial_fixed)/100) * climate_factor
           purchase_cost = price_dry * dry_matter_fixed
- ρ_solid 在循环外抽样；自然风干OPEX放在 price_dry 之后
"""

import numpy as np
import pandas as pd
from scipy.stats import truncnorm, gaussian_kde

# =============== 基础设置 ===============
np.random.seed(42)
N = 10000  # Monte Carlo 次数

# 财务与寿命
r = 0.08
project_life = 20
replacement_cycle = 10  # 更换周期（年）

# 设备年工时（份额法）
hours_excavator = 1800
hours_injector  = 700
hours_compactor = 700

# 结构/费率
pit_depth = 5.0  # m
ins_rate  = 0.005
maint_rate= 0.04
MU_TO_M2  = 666.7

# 汇率（人民币 -> 美元）
EXCHANGE_RATE = 7.1428

# 初始含水率（湿→干；用于 dry_matter_base）
MC_AGR_PCT = 20.0  # 农业 20%
MC_FOR_PCT = 25.0  # 林业 25%

# 距离与运价（运输按“湿吨·公里”）
DIST_TRI       = (2, 3.5, 5)          # km
PRICE_TKM_TRI  = (0.8, 1.0, 1.2)      # 元/(t·km)

# 覆膜参数
FILM_COVER_MODE = "six_faces"  # "top" | "top_bottom" | "six_faces"
USE_FILM_WASTE  = False

# —— 自然风干（仅OPEX，不改质量）参数 ——
STACK_H_TRI = (0.4, 0.6, 0.8)  # 堆高 m
YARD_SAFETY = 1.5              # 面积安全系数

# =============== 采样工具 ===============
def sample_truncnorm(mu, sd, low, high, size=1):
    a, b = (low-mu)/sd, (high-mu)/sd
    return np.asarray(truncnorm.rvs(a, b, loc=mu, scale=sd, size=size)).flatten()

def sample_triangular(low, mode, high, size=1):
    return np.random.triangular(low, mode, high, size=size).flatten()

def sample_aux_worker_rate(size=1):
    return sample_truncnorm(25, 5, 15, 35, size=size)  # 元/h

def sample_tech_worker_rate(size=1):
    return sample_truncnorm(40, 8, 30, 60, size=size)  # 元/h

def sample_salvage_rate(size=1):
    return sample_triangular(0.10, 0.15, 0.20, size=size)

def sample_fuel_price(size=1):
    return sample_truncnorm(7.0, (8.0-6.0)/6, 6.0, 8.0, size=size)  # 元/L

def sample_elec_price(size=1):
    mu, low, high = 0.6, 0.55, 0.65
    sd = (high-low)/6.0
    return sample_truncnorm(mu, sd, low, high, size=size)  # 元/kWh

def sample_transport_price_tkm(size=1):
    return sample_triangular(*PRICE_TKM_TRI, size=size)

def sample_purchase_price_B_style(center, size=1):
    """与B完全一致：TruncNorm(center, sd=50, bounds=[center-50, center+50])"""
    low, high, sd = center - 50.0, center + 50.0, 50.0
    return sample_truncnorm(center, sd, low, high, size=size)

# =============== 年金化 ===============
def annualized_capex_general(inv, replacement_cycle, project_life, r, salvage_rate):
    SV = salvage_rate * inv
    total_pv = inv.copy()
    n_replace = (project_life-1)//replacement_cycle
    for k in range(1, n_replace+1):
        t = k*replacement_cycle
        df = 1/(1+r)**t
        total_pv = total_pv - SV*df + inv*df
    total_pv = total_pv - SV/(1+r)**project_life
    crf = r*(1+r)**project_life / ((1+r)**project_life - 1)
    return total_pv * crf

# =============== 覆膜几何 ===============
def compute_film_area_square(A_top, depth, mode="top", size=1):
    A = np.asarray(A_top, dtype=float)
    A = np.where(A>0, A, np.nan)
    if mode == "top":
        base = A
    elif mode == "top_bottom":
        base = 2.0*A
    elif mode == "six_faces":
        base = 2.0*A + 4.0*np.sqrt(A)*depth
    else:
        base = A
    if USE_FILM_WASTE:
        waste = sample_truncnorm(1.08, (1.15-1.00)/6.0, 1.00, 1.15, size=size)
        return base * waste
    return base

# =============== 自然风干 OPEX（不改质量） ===============
def compute_natural_drying_rates(yard_area_tot, wet_mass_tot, wage_scale=1.0, land_scale=1.0, size=None):
    if size is None:
        size = yard_area_tot.shape[0] if isinstance(yard_area_tot, np.ndarray) else 1
    drying_days   = sample_triangular(50, 60, 70, size=size)
    hours_per_m2  = sample_truncnorm(0.02, 0.005, 0.01, 0.03, size=size)   # h/m2
    hours_per_ton = sample_truncnorm(0.15, 0.03, 0.10, 0.20, size=size)   # h/湿吨
    labor_rate    = sample_truncnorm(25, 5, 15, 35, size=size)*wage_scale # 元/h
    daily_land_rate = (sample_triangular(1.0, 1.5, 2.0, size=size)*land_scale)/2.0/365.0  # 元/m2/日
    turnover_cost   = yard_area_tot * hours_per_m2 * labor_rate
    collection_cost = wet_mass_tot   * hours_per_ton * labor_rate
    land_cost       = yard_area_tot * daily_land_rate * drying_days
    opex_total = turnover_cost + collection_cost + land_cost
    return {
        "opex_total": opex_total,
        "turnover_cost": turnover_cost,
        "collection_cost": collection_cost,
        "land_cost": land_cost,
        "drying_days": drying_days
    }

# =============== 设备（挖掘/注氮/压实） ===============
baseline_excavation_fuel = 25.0    # L/h
baseline_injection_rate  = 750.0   # m3/h
baseline_injection_energy= 0.225   # kWh/m3
baseline_compaction_rate = 9000.0  # m2/h
baseline_compaction_fuel = 22.0    # L/h

def sample_excavation(total_vol, fuel_price, size=None):
    if size is None: size = total_vol.shape[0]
    rate = sample_truncnorm(165.0, 5.0, 150.0, 180.0, size=size)  # m3/h
    hrs  = total_vol/np.maximum(rate, 1e-9)
    unit_price = sample_truncnorm(600000, 60000, 480000, 720000, size=size)
    cap  = hrs/hours_excavator * unit_price
    tech = sample_tech_worker_rate(size=size)
    opex = hrs*tech
    fuel_rate = sample_truncnorm(baseline_excavation_fuel, (baseline_excavation_fuel*0.05)/1.96,
                                 baseline_excavation_fuel*0.95, baseline_excavation_fuel*1.05, size=size)
    opex += hrs*fuel_rate*fuel_price
    aux_frac = sample_triangular(0.1, 0.2, 0.3, size=size)
    opex += hrs*aux_frac*sample_aux_worker_rate(size=size)
    return cap, opex, hrs

def sample_nitrogen_injection(pore_vol, elec_price, size=None):
    if size is None: size = pore_vol.shape[0]
    rate = sample_truncnorm(baseline_injection_rate, (baseline_injection_rate*0.05)/1.96,
                            baseline_injection_rate*0.95, baseline_injection_rate*1.05, size=size)
    hrs  = pore_vol/np.maximum(rate, 1e-9)
    unit_price = sample_truncnorm(1000000, 100000, 800000, 1200000, size=size)
    cap  = hrs/hours_injector * unit_price
    tech = sample_tech_worker_rate(size=size)
    opex = hrs*tech
    aux_frac = sample_triangular(0.1, 0.2, 0.3, size=size)
    opex += hrs*aux_frac*sample_aux_worker_rate(size=size)
    energy = sample_truncnorm(baseline_injection_energy, (baseline_injection_energy*0.05)/1.96,
                              baseline_injection_energy*0.95, baseline_injection_energy*1.05, size=size)
    opex += pore_vol * energy * elec_price
    return cap, opex, hrs

def sample_compaction(area, fuel_price, size=None):
    if size is None: size = area.shape[0]
    rate = sample_truncnorm(baseline_compaction_rate, (baseline_compaction_rate*0.05)/1.96,
                            baseline_compaction_rate*0.95, baseline_compaction_rate*1.05, size=size)
    hrs  = 5*(area/np.maximum(rate, 1e-9))  # 5遍
    unit_price = sample_truncnorm(400000, 40000, 320000, 480000, size=size)
    cap  = hrs/hours_compactor * unit_price
    tech = sample_tech_worker_rate(size=size)
    opex = hrs*tech
    fuel_rate = sample_truncnorm(baseline_compaction_fuel, (baseline_compaction_fuel*0.05)/1.96,
                                 baseline_compaction_fuel*0.95, baseline_compaction_fuel*1.05, size=size)
    opex += hrs*fuel_rate*fuel_price
    aux_frac = sample_triangular(0.1, 0.2, 0.3, size=size)
    opex += hrs*aux_frac*sample_aux_worker_rate(size=size)
    return cap, opex, hrs

def compute_film_OPEX(film_area, size=None):
    if size is None: size = film_area.shape[0]
    price = sample_truncnorm(3, 0.5, 2, 4, size=size)   # 元/m2（材料）
    tech  = sample_truncnorm(40, 8, 30, 60, size=size)  # 元/h（技术工）
    lay_rate_main = sample_truncnorm(0.008, 0.002, 0.005, 0.015, size=size)  # h/m2
    aux   = sample_aux_worker_rate(size=size)
    aux_rate = sample_triangular(0.1, 0.2, 0.3, size=size)
    material_cost = film_area*price
    labour_cost   = film_area*(lay_rate_main*tech + aux_rate*aux)
    return material_cost + labour_cost

def compute_monitor_OPEX(mass_dry, bulk_dry, por, elec_price, size=None):
    if size is None: size = bulk_dry.shape[0]
    total_vol = mass_dry/np.maximum(bulk_dry, 1e-9)
    area      = total_vol/pit_depth
    cover_area = 50*MU_TO_M2
    n_dev     = area/cover_area  # 不取整
    unit_dev  = sample_truncnorm(25000, 2500, 20000, 30000, size=size)
    purchase  = n_dev*unit_dev
    ins_maint = purchase*(ins_rate+maint_rate)
    energy    = n_dev*8760*sample_truncnorm(0.6, 0.06, 0.5, 0.7, size=size)*elec_price
    samp      = n_dev*sample_truncnorm(3000, 600, 1500, 4500, size=size)
    tech_h    = sample_triangular(0.05, 0.1, 0.2, size=size)*365
    aux_h     = sample_triangular(0.1, 0.2, 0.3, size=size)*365
    tech      = sample_tech_worker_rate(size=size)
    aux       = sample_aux_worker_rate(size=size)
    labour    = n_dev*(tech*tech_h + aux*aux_h)
    return purchase + ins_maint + energy + samp + labour

def compute_bio_co2(mass_dry_t, carbon_frac, eff):
    return carbon_frac*(44.0/12.0)*mass_dry_t*eff

# =============== 物性/价格与资源参数 ===============
RHO_B_TRI = {
    "agri": (0.18, 0.20, 0.22),
    "fore": (0.24, 0.26, 0.28),
}

INIT_BULK_TRI = {
    "稻谷":      (0.12, 0.15, 0.18),
    "小麦":      (0.10, 0.13, 0.16),
    "玉米":      (0.14, 0.17, 0.20),
    "其他秸秆":  (0.11, 0.14, 0.17),
    "林业生长":  (0.19, 0.22, 0.25),
}

materials = {
    "稻谷":   {"group":"agri","price_center":250,"carbon":(0.45,0.015,0.42,0.48)},
    "小麦":   {"group":"agri","price_center":230,"carbon":(0.45,0.015,0.42,0.48)},
    "玉米":   {"group":"agri","price_center":240,"carbon":(0.45,0.015,0.42,0.48)},
    "其他秸秆":{"group":"agri","price_center":240,"carbon":(0.45,0.015,0.42,0.48)},
    "林业生长":{"group":"fore","price_center":300,"carbon":(0.47,0.015,0.44,0.50)},
}

CLIMATE_TRI_PARAMS = {
    "稻谷":   (0.91, 1.00, 1.056),
    "小麦":   (0.79, 1.00, 1.13 ),
    "玉米":   (0.71, 1.00, 1.41 ),
    "其他秸秆": (0.85, 1.00, 1.15 ),
    "林业生长": (1.00, 1.11, 2.92 ),
}

# 可用资源基数（湿基吨；随后×气候因子 → 再按含水率得到干吨）
resource_wet_base = {
    "稻谷":   0.7483e8,
    "小麦":   0.6434e8,
    "玉米":   1.4373e8,
    "其他秸秆": 0.7122e8,
    "林业生长": 1.1723e8,
}

names = list(materials.keys())
num_species = len(names)

# ===== RNG 顺序对齐B：ρ_solid 在循环外抽样 =====
rho_solid = sample_truncnorm(1.50, (1.55-1.45)/6.0, 1.45, 1.55, size=N)  # t/m3

# 环节列
sector_names = [
    '干基采购',               # 0
    '干燥成本',               # 1 —— 自然风干OPEX
    '运输成本（湿吨·公里）',  # 2
    '挖掘设备',               # 3
    '注氮设备',               # 4
    '压实设备',               # 5
    '覆膜成本',               # 6
    '监测成本',               # 7
    '土地租赁'                # 8
]
num_sectors = len(sector_names)

# 容器
cost_breakdown = np.zeros((num_species, num_sectors, N))
unit_costs   = np.zeros((num_species, N))
bio_co2s     = np.zeros((num_species, N))
total_costs  = np.zeros((num_species, N))

# =============== Monte Carlo 主流程（严格对齐采购项） ===============
for i, name in enumerate(names):
    # 0) species 固定参数
    if materials[name]["group"] == "fore":
        mc_initial_fixed = MC_FOR_PCT
    else:
        mc_initial_fixed = MC_AGR_PCT

    mass_wet_base = resource_wet_base[name]                                   # 湿基基数
    dry_matter_base = mass_wet_base * ((100.0 - mc_initial_fixed) / 100.0)    # 干基基数

    # 1) climate
    c_low, c_mode, c_high = CLIMATE_TRI_PARAMS[name]
    climate_factor = sample_triangular(c_low, c_mode, c_high, size=N)

    mass_wet = mass_wet_base * climate_factor           # 湿基（用于运输与风干面积）
    dry_matter_fixed = dry_matter_base * climate_factor # 干基（用于采购与几何/CO2）

    # 2) ρ_b（三角）→ por
    if materials[name]["group"] == "fore":
        bulk_dry = sample_triangular(*RHO_B_TRI["fore"], size=N)
    else:
        bulk_dry = sample_triangular(*RHO_B_TRI["agri"], size=N)
    por = 1.0 - (bulk_dry/np.maximum(rho_solid, 1e-9))
    por = np.clip(por, 0.0, 0.95)

    # 3) carbon
    mu_c, sd_c, low_c, high_c = materials[name]['carbon']
    carbon_frac = sample_truncnorm(mu_c, sd_c, low_c, high_c, size=N)

    # 4) fuel
    fuel_price = sample_fuel_price(size=N)

    # 5) elec
    elec_price = sample_elec_price(size=N)

    # 6) eff
    eff = sample_truncnorm(0.95, 0.025, 0.90, 1.00, size=N)

    # 7) price_dry（严格同B）
    price_center = materials[name]['price_center']
    price_dry    = sample_purchase_price_B_style(price_center, size=N)  # 元/干吨

    # —— 自然风干OPEX（放到 price_dry 之后，避免扰动其随机序列） ——
    low_b, mode_b, high_b = INIT_BULK_TRI[name]
    init_bulk_dry  = sample_triangular(low_b, mode_b, high_b, size=N)  # 干基·未压实堆密
    bulk_wet_init  = init_bulk_dry / (1.0 - mc_initial_fixed/100.0)    # 湿态·未压实堆密
    stack_h        = sample_triangular(*STACK_H_TRI, size=N)
    yard_area      = mass_wet/np.maximum(bulk_wet_init,1e-9)/np.maximum(stack_h,1e-9) * YARD_SAFETY
    _dry           = compute_natural_drying_rates(yard_area, mass_wet, wage_scale=1.0, land_scale=1.0, size=N)
    drying_cost    = _dry['opex_total']

    # —— 几何/注氮等（以 dry_matter_fixed 驱动，等同B） ——
    mass_dry = dry_matter_fixed
    total_vol = mass_dry/np.maximum(bulk_dry, 1e-9)  # m3
    area      = total_vol/pit_depth                  # m2
    pore_vol  = total_vol*por                        # m3

    cap_exc, opex_exc, _ = sample_excavation(total_vol, fuel_price, size=N)
    cap_inj, opex_inj, _ = sample_nitrogen_injection(pore_vol, elec_price, size=N)
    cap_cp,  opex_cp,  _ = sample_compaction(area, fuel_price, size=N)

    salvage_exc = sample_salvage_rate(size=N)
    salvage_inj = sample_salvage_rate(size=N)
    salvage_cp  = sample_salvage_rate(size=N)

    annual_dep_exc = annualized_capex_general(cap_exc, replacement_cycle, project_life, r, salvage_exc) if np.any(cap_exc) else 0.0
    annual_dep_inj = annualized_capex_general(cap_inj, replacement_cycle, project_life, r, salvage_inj) if np.any(cap_inj) else 0.0
    annual_dep_cp  = annualized_capex_general(cap_cp,  replacement_cycle, project_life, r, salvage_cp)  if np.any(cap_cp)  else 0.0

    cost_ins_exc, cost_maint_exc = cap_exc*ins_rate, cap_exc*maint_rate
    cost_ins_inj, cost_maint_inj = cap_inj*ins_rate, cap_inj*maint_rate
    cost_ins_cp,  cost_maint_cp  = cap_cp *ins_rate, cap_cp *maint_rate

    excav_cost     = annual_dep_exc + opex_exc + cost_ins_exc + cost_maint_exc
    injection_cost = annual_dep_inj + opex_inj + cost_ins_inj + cost_maint_inj
    comp_cost      = annual_dep_cp  + opex_cp  + cost_ins_cp  + cost_maint_cp

    # 覆膜、监测、地租
    film_area   = compute_film_area_square(area, pit_depth, mode=FILM_COVER_MODE, size=N)
    cost_film   = compute_film_OPEX(film_area, size=N)
    cost_monitor= compute_monitor_OPEX(mass_dry, bulk_dry, por, elec_price, size=N)
    cost_lease  = area * sample_triangular(1.0, 1.5, 2.0, size=N)

    # 运输（湿吨·公里）
    dist_km   = sample_triangular(*DIST_TRI, size=N)
    price_tkm = sample_transport_price_tkm(size=N)
    cost_trans= dist_km * price_tkm * mass_wet

    # 产出与合计
    purchase_cost = price_dry * mass_dry
    bio_co2 = compute_bio_co2(mass_dry, carbon_frac, eff)

    total_cost = (purchase_cost + drying_cost + cost_trans
                  + excav_cost + injection_cost + comp_cost
                  + cost_film + cost_monitor + cost_lease)

    # 有效性
    valid = (bio_co2 > 0) & (total_cost > 0)
    total_cost = np.where(valid, total_cost, np.nan)
    bio_co2    = np.where(valid, bio_co2,    np.nan)

    # 记录
    unit_costs[i, :]  = total_cost / bio_co2
    bio_co2s[i, :]    = bio_co2
    total_costs[i, :] = total_cost

    # 分环节
    cost_breakdown[i, 0, :] = purchase_cost
    cost_breakdown[i, 1, :] = drying_cost
    cost_breakdown[i, 2, :] = cost_trans
    cost_breakdown[i, 3, :] = excav_cost
    cost_breakdown[i, 4, :] = injection_cost
    cost_breakdown[i, 5, :] = comp_cost
    cost_breakdown[i, 6, :] = cost_film
    cost_breakdown[i, 7, :] = cost_monitor
    cost_breakdown[i, 8, :] = cost_lease

# =============== 聚合与输出 ===============
sum_costs = np.nansum(total_costs, axis=0)
sum_co2   = np.nansum(bio_co2s,    axis=0)
weighted_unit_cost = sum_costs / sum_co2

# 人民币→美元
unit_costs_usd         = unit_costs / EXCHANGE_RATE
weighted_unit_cost_usd = weighted_unit_cost / EXCHANGE_RATE
sum_costs_usd          = sum_costs / EXCHANGE_RATE

# 全国各环节（美元/tCO2）
national_sector_costs          = np.nansum(cost_breakdown, axis=0)          # (num_sectors, N)
national_sector_unit_costs     = national_sector_costs / sum_co2
national_sector_unit_costs_usd = national_sector_unit_costs / EXCHANGE_RATE

# 直方图与KDE
valid_mask = np.isfinite(weighted_unit_cost_usd)
vals = weighted_unit_cost_usd[valid_mask]
if np.sum(valid_mask) > 2:
    hist_values, bin_edges = np.histogram(vals, bins=50, density=False)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    kde = gaussian_kde(vals)
    kde_values = kde(bin_centers)
else:
    hist_values = np.array([np.sum(valid_mask)])
    bin_edges   = np.array([np.nan, np.nan])
    bin_centers = np.array([np.nan])
    kde_values  = np.array([np.nan])

hist_data = pd.DataFrame({
    'Bin_Start':  bin_edges[:-1] if np.all(np.isfinite(bin_edges)) else [],
    'Bin_End':    bin_edges[1:]  if np.all(np.isfinite(bin_edges)) else [],
    'Bin_Center': bin_centers    if np.all(np.isfinite(bin_centers)) else [],
    'Frequency':  hist_values    if np.all(np.isfinite(hist_values)) else []
})
if np.all(np.isfinite(kde_values)):
    hist_data['KDE'] = kde_values

mean_val = np.nanmean(weighted_unit_cost_usd)
ci_5  = np.nanpercentile(weighted_unit_cost_usd, 5)
ci_50 = np.nanpercentile(weighted_unit_cost_usd, 50)
ci_95 = np.nanpercentile(weighted_unit_cost_usd, 95)

stats_data = pd.DataFrame({
    '统计量': ['均值', '5%分位数', '50%分位数', '95%分位数'],
    '值(美元/tCO2)': [mean_val, ci_5, ci_50, ci_95]
})

# 各生物质×各环节（美元/tCO2）
species_sector_costs_usd = np.zeros((num_species, num_sectors))
for i in range(num_species):
    for j in range(num_sectors):
        species_sector_costs_usd[i, j] = np.nanmean((cost_breakdown[i, j, :] / EXCHANGE_RATE) / bio_co2s[i, :])

species_sector_df = pd.DataFrame(
    species_sector_costs_usd,
    index=names,
    columns=[f"{s}（美元/tCO2）" for s in sector_names]
)

# 全国各环节统计（美元/tCO2）
national_sector_stats = []
for j, sector in enumerate(sector_names):
    sector_costs = national_sector_unit_costs_usd[j, :]
    national_sector_stats.append({
        '环节': sector,
        '均值(美元/tCO2)': np.nanmean(sector_costs),
        '标准差': np.nanstd(sector_costs),
        '5%分位': np.nanpercentile(sector_costs, 5),
        '50%分位': np.nanpercentile(sector_costs, 50),
        '95%分位': np.nanpercentile(sector_costs, 95)
    })
national_sector_df = pd.DataFrame(national_sector_stats)

# 全国加权成本模拟结果
weighted_cost_results = pd.DataFrame({
    '模拟序号': np.arange(1, N + 1),
    '全国加权单位成本(美元/tCO2)': weighted_unit_cost_usd
})

# 各原料平均单位成本（美元/tCO2）
species_df = pd.DataFrame({
    '原料平均单位成本(美元/tCO2)': np.nanmean(unit_costs_usd, axis=1),
}, index=names)

# 全国加权单位成本统计（美元/tCO2）
national_df = pd.DataFrame({
    '全国加权单位成本均值(美元/tCO2)': [np.nanmean(weighted_unit_cost_usd)],
    '标准差': [np.nanstd(weighted_unit_cost_usd)],
    '5%分位': [np.nanpercentile(weighted_unit_cost_usd, 5)],
    '50%分位': [np.nanpercentile(weighted_unit_cost_usd, 50)],
    '95%分位': [np.nanpercentile(weighted_unit_cost_usd, 95)],
})

# 全国年度总成本（美元）
national_total_df = pd.DataFrame({
    '全国年度总成本均值(美元)': [np.nanmean(sum_costs_usd)],
    '标准差': [np.nanstd(sum_costs_usd)],
    '5%分位': [np.nanpercentile(sum_costs_usd, 5)],
    '50%分位': [np.nanpercentile(sum_costs_usd, 50)],
    '95%分位': [np.nanpercentile(sum_costs_usd, 95)],
})

# 变更说明
change_log = pd.DataFrame({
    '变更项': ['采购分布','抽样顺序','采购公式','风干位置'],
    '说明': [
        'TruncNorm(center, sd=50, bounds=±50)，与B一致',
        'climate→ρ_b→carbon→fuel→elec→eff→price_dry（与B一致）',
        '使用 dry_matter_fixed（基数×气候）推进采购与几何/CO₂（与B一致）',
        '自然风干OPEX放在采购价之后，避免扰动其随机序列'
    ]
})

# =============== 保存 Excel ===============
with pd.ExcelWriter('NBCCS_DirectPurchase_WithDrying_WetTransport.xlsx') as w:
    change_log.to_excel(w, sheet_name='变更说明', index=False)
    hist_data.to_excel(w, sheet_name='直方图与KDE数据', index=False)
    stats_data.to_excel(w, sheet_name='均值和置信区间', index=False)
    species_sector_df.to_excel(w, sheet_name='各生物质环节成本')
    national_sector_df.to_excel(w, sheet_name='全国各环节成本', index=False)
    weighted_cost_results.to_excel(w, sheet_name='全国加权成本模拟', index=False)
    species_df.to_excel(w, sheet_name='各原料平均单位成本')
    national_df.to_excel(w, sheet_name='全国加权单位成本', index=False)
    national_total_df.to_excel(w, sheet_name='全国年度总成本', index=False)

print('✅ 完成：采购项分布、抽样顺序与公式已严格对齐B。')
print('✅ Excel 已保存：NBCCS_DirectPurchase_WithDrying_WetTransport.xlsx')
