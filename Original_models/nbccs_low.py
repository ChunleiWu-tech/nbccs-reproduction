# -*- coding: utf-8 -*-
"""
NBCCS_Natural_Drying_Rigorous_Modified.py

一段运输 → 坑边自然风干（仅OPEX、不改质量） → 坑内（压实后·干基）推进几何；
生物质获取口径：
- 给农户：按干吨
- 打包/收集：按初始湿吨（能力 t_wet/h → 工时；含 CAPEX 年金化、残值、保险、维护、燃油、人工）
- 运输：按初始湿吨 · 公里

设备（挖掘/注氮/压实/打包机）均采用“份额法 + 年金化（考虑更换与期末残值）+ 保费 + 维护 + OPEX”。

输出：Excel —— 全国加权单位成本（10000次）、统计、分物种、分环节。
"""

import numpy as np
import pandas as pd
from scipy.stats import truncnorm, gaussian_kde

# ================== 基础设置 ==================
np.random.seed(42)
N = 10000  # Monte Carlo 次数

# 折现与年金化参数
r: float = 0.08
project_life: int = 20
replacement_cycle: int = 10  # 通用设备更换周期（挖掘/注氮/压实）

# 设备年工作小时（用于按使用份额分摊 CAPEX）
hours_excavator: float = 1800
hours_injector: float = 700
hours_compactor: float = 700

# —— 新增：打包机参数（寿命/年工时/能力/油耗/价格分布） ——
T_BALER: int = 10           # 打包机更换周期（寿命, 年）
hours_baler: float = 240    # 打包机年可用小时（t_d*N_day 等价）
Q_MA_B: float = 2.9         # 打包能力 (t_wet/h)
BALE_FUEL: float = 2.8      # 打包油耗 (L/h)
BALER_UNIT_PRICE_MU: float = 100000  # 打包机裸价中心（元/台）

# 场地/结构
pit_depth: float = 5.0  # m
ins_rate: float = 0.005
maint_rate: float = 0.04
MU_TO_M2: float = 666.7

# 汇率（人民币 -> 美元）
EXCHANGE_RATE: float = 7.1428

# 含水率（湿基百分比）
MC_AGR: float = 0.20  # 农业 20%
MC_FOR: float = 0.25  # 林业 25%

# 运输距离与运价（与B一致）
DIST_TRI = (2, 3.5, 5)     # km
PRICE_TKM_TRI = (0.8, 1.0, 1.2)  # 元/(t·km)

# 覆膜几何与施工口径（方形顶底 + 直壁）
FILM_COVER_MODE = "six_faces"  # "top" | "top_bottom" | "six_faces"
USE_FILM_WASTE = False

# 自然风干堆场：堆高分布与安全系数
STACK_H_TRI = (0.4, 0.6, 0.8)  # m
YARD_SAFETY = 1.5              # 面积安全系数

# ================ 随机采样工具 ================
def sample_truncnorm(mu: float, sd: float, low: float, high: float, size=1):
    a, b = (low - mu) / sd, (high - mu) / sd
    return truncnorm.rvs(a, b, loc=mu, scale=sd, size=size)

def sample_triangular(low: float, mode: float, high: float, size=1):
    return np.random.triangular(low, mode, high, size=size)

def sample_aux_worker_rate(size=1) -> np.ndarray:
    # 元/小时（辅助工）
    return sample_truncnorm(25, 5, 15, 35, size=size)

def sample_tech_worker_rate(size=1) -> np.ndarray:
    # 元/小时（技术工）
    return sample_truncnorm(40, 8, 30, 60, size=size)

def sample_salvage_rate(size=1) -> np.ndarray:
    return sample_triangular(0.10, 0.15, 0.20, size=size)

def sample_fuel_price(size=1) -> np.ndarray:
    # 柴油价格（元/L）
    return sample_truncnorm(7.0, (8.0 - 6.0) / 6, 6.0, 8.0, size=size)

def sample_elec_price(size=1) -> np.ndarray:
    # 电价（元/kWh）
    mu, low, high = 0.6, 0.55, 0.65
    sd = (high - low) / 6.0
    return sample_truncnorm(mu, sd, low, high, size=size)

# 与B对齐：运价（元/(吨·公里)）
def sample_transport_price_tkm(size=1) -> np.ndarray:
    return sample_triangular(*PRICE_TKM_TRI, size=size)

# ================ 年金化函数 ================
def annualized_capex_general(inv: np.ndarray, replacement_cycle: int, project_life: int,
                             r: float, salvage_rate: np.ndarray) -> np.ndarray:
    """考虑中途更换与残值现值的年金化；支持向量化。"""
    SV = salvage_rate * inv
    total_pv = inv.copy()
    n_replace = (project_life - 1) // replacement_cycle
    for k in range(1, n_replace + 1):
        t = k * replacement_cycle
        discount_factor = 1 / (1 + r) ** t
        total_pv = total_pv - SV * discount_factor + inv * discount_factor
    total_pv = total_pv - SV / (1 + r) ** project_life
    crf = r * (1 + r) ** project_life / ((1 + r) ** project_life - 1)
    return total_pv * crf

# ========== 覆膜几何（方形顶/底 + 直壁） ==========
def compute_film_area_square(A_top: np.ndarray, depth: float, mode: str = "top", size: int = 1) -> np.ndarray:
    """
    方坑覆膜面积：
      - top:        A
      - top_bottom: 2A
      - six_faces:  2A + 4 * depth * sqrt(A)
    """
    A = np.asarray(A_top, dtype=float)
    A = np.where(A > 0, A, np.nan)
    if mode == "top":
        base_area = A
    elif mode == "top_bottom":
        base_area = 2.0 * A
    elif mode == "six_faces":
        base_area = 2.0 * A + 4.0 * np.sqrt(A) * depth
    else:
        base_area = A
    if USE_FILM_WASTE:
        waste = sample_truncnorm(1.08, (1.15 - 1.00) / 6.0, 1.00, 1.15, size=size)
        return base_area * waste
    return base_area

# ========== 自然风干（仅 OPEX，不改质量；用“初始未压实堆密+堆高+安全系数”估面积） ==========
def compute_natural_drying_rates(
    yard_area_tot: np.ndarray,
    wet_mass_tot: np.ndarray,
    wage_scale: float,
    land_scale: float,
    size=None
) -> dict:
    """返回自然风干 OPEX 及分项。"""
    if size is None:
        size = yard_area_tot.shape[0] if isinstance(yard_area_tot, np.ndarray) else 1
    drying_days = sample_triangular(50, 60, 70, size=size)
    hours_per_m2 = sample_truncnorm(0.02, 0.005, 0.01, 0.03, size=size)   # h/m2
    hours_per_ton = sample_truncnorm(0.15, 0.03, 0.10, 0.20, size=size)   # h/湿吨
    labor_rate = sample_truncnorm(25, 5, 15, 35, size=size) * wage_scale  # 元/h
    daily_land_rate = (sample_triangular(1.0, 1.5, 2.0, size=size) * land_scale) / 2.0 / 365.0  # 元/m2/日
    turnover_cost   = yard_area_tot * hours_per_m2 * labor_rate
    collection_cost = wet_mass_tot   * hours_per_ton * labor_rate
    land_cost       = yard_area_tot * daily_land_rate * drying_days
    opex_total = turnover_cost + collection_cost + land_cost
    return {
        'opex_total': opex_total,
        'turnover_cost': turnover_cost,
        'collection_cost': collection_cost,
        'land_cost': land_cost,
        'drying_days': drying_days
    }

# ============== 设备 CAPEX & OPEX（挖掘/注氮/压实/打包机） ==============
baseline_excavation_fuel = 25.0    # L/h
baseline_injection_rate  = 750.0   # m3/h
baseline_injection_energy= 0.225   # kWh/m3
baseline_compaction_rate = 9000.0  # m2/h
baseline_compaction_fuel = 22.0    # L/h

def sample_excavation(total_vol: np.ndarray, fuel_price: np.ndarray, size=None):
    if size is None:
        size = total_vol.shape[0] if isinstance(total_vol, np.ndarray) else 1
    rate = sample_truncnorm(165.0, 5.0, 150.0, 180.0, size=size)  # m3/h
    hrs = total_vol / np.maximum(rate, 1e-9)
    unit_price = sample_truncnorm(600000, 60000, 480000, 720000, size=size)  # 元/台
    cap = hrs / hours_excavator * unit_price
    tech = sample_tech_worker_rate(size=size)
    opex = hrs * tech
    fuel_rate = sample_truncnorm(baseline_excavation_fuel, (baseline_excavation_fuel * 0.05) / 1.96,
                                 baseline_excavation_fuel * 0.95, baseline_excavation_fuel * 1.05, size=size)
    opex += hrs * fuel_rate * fuel_price
    aux_frac = sample_triangular(0.1, 0.2, 0.3, size=size)
    opex += hrs * aux_frac * sample_aux_worker_rate(size=size)
    return cap, opex, hrs

def sample_nitrogen_injection(pore_vol: np.ndarray, elec_price: np.ndarray, size=None):
    if size is None:
        size = pore_vol.shape[0] if isinstance(pore_vol, np.ndarray) else 1
    rate = sample_truncnorm(baseline_injection_rate, (baseline_injection_rate * 0.05) / 1.96,
                            baseline_injection_rate * 0.95, baseline_injection_rate * 1.05, size=size)
    hrs = pore_vol / np.maximum(rate, 1e-9)
    unit_price = sample_truncnorm(1000000, 100000, 800000, 1200000, size=size)
    cap = hrs / hours_injector * unit_price
    tech = sample_tech_worker_rate(size=size)
    opex = hrs * tech
    aux_frac = sample_triangular(0.1, 0.2, 0.3, size=size)
    opex += hrs * aux_frac * sample_aux_worker_rate(size=size)
    energy_consumption = sample_truncnorm(baseline_injection_energy, (baseline_injection_energy * 0.05) / 1.96,
                                          baseline_injection_energy * 0.95, baseline_injection_energy * 1.05, size=size)
    opex += pore_vol * energy_consumption * elec_price  # kWh/m3 × 元/kWh × m3
    return cap, opex, hrs

def sample_compaction(area: np.ndarray, fuel_price: np.ndarray, size=None):
    if size is None:
        size = area.shape[0] if isinstance(area, np.ndarray) else 1
    rate = sample_truncnorm(baseline_compaction_rate, (baseline_compaction_rate * 0.05) / 1.96,
                            baseline_compaction_rate * 0.95, baseline_compaction_rate * 1.05, size=size)
    hrs = 5 * (area / np.maximum(rate, 1e-9))  # 压实 5 遍
    unit_price = sample_truncnorm(400000, 40000, 320000, 480000, size=size)
    cap = hrs / hours_compactor * unit_price
    tech = sample_tech_worker_rate(size=size)
    opex = hrs * tech
    fuel_rate = sample_truncnorm(baseline_compaction_fuel, (baseline_compaction_fuel * 0.05) / 1.96,
                                 baseline_compaction_fuel * 0.95, baseline_compaction_fuel * 1.05, size=size)
    opex += hrs * fuel_rate * fuel_price
    aux_frac = sample_triangular(0.1, 0.2, 0.3, size=size)
    opex += hrs * aux_frac * sample_aux_worker_rate(size=size)
    return cap, opex, hrs

def sample_baler(mass_wet: np.ndarray, fuel_price: np.ndarray, size=None):
    """
    打包机（捆扎/收集）：
    - 工时：mass_wet / rate，rate ~ TruncNorm(Q_MA_B, ±5%)
    - CAPEX：份额法（按年工时 hours_baler 分摊到“等效整机”），再年金化用 T_BALER
    - OPEX：燃油(BALE_FUEL×油价) + 人工（2×技术工） +（保费/维护单独算）
    返回：cap（份额基数）、opex（燃油+人工）、hrs
    """
    if size is None:
        size = mass_wet.shape[0] if isinstance(mass_wet, np.ndarray) else 1
    # 设备单价（元/台）
    unit_price = sample_truncnorm(BALER_UNIT_PRICE_MU, 10000, 90000, 110000, size=size)
    # 生产率 t_wet/h
    rate = sample_truncnorm(Q_MA_B, (Q_MA_B * 0.05) / 1.96, Q_MA_B * 0.95, Q_MA_B * 1.05, size=size)
    hrs = mass_wet / np.maximum(rate, 1e-9)
    # 份额基数（投入额按使用小时占比）
    cap = hrs / hours_baler * unit_price
    # OPEX
    tech = sample_tech_worker_rate(size=size)
    fuel_rate = sample_truncnorm(BALE_FUEL, (BALE_FUEL * 0.05) / 1.96, BALE_FUEL * 0.95, BALE_FUEL * 1.05, size=size)
    opex = hrs * (2.0 * tech) + hrs * fuel_rate * fuel_price
    return cap, opex, hrs

def compute_film_OPEX(film_area: np.ndarray, size=None) -> np.ndarray:
    if size is None:
        size = film_area.shape[0] if isinstance(film_area, np.ndarray) else 1
    price = sample_truncnorm(3, 0.5, 2, 4, size=size)   # 元/m2（材料）
    tech  = sample_truncnorm(40, 8, 30, 60, size=size)  # 元/h（技术工）
    lay_rate_main = sample_truncnorm(0.008, 0.002, 0.005, 0.015, size=size)  # h/m2
    aux  = sample_aux_worker_rate(size=size)
    aux_rate = sample_triangular(0.1, 0.2, 0.3, size=size)  # 折算到h/m2
    material_cost = film_area * price
    labour_cost   = film_area * (lay_rate_main * tech + aux_rate * aux)
    return material_cost + labour_cost

# —— 监测：年购置 + 保维 + 电耗 + 人工（与B一致） ——
def compute_monitor_OPEX(mass_dry: np.ndarray, bulk_dry: np.ndarray, por: np.ndarray,
                         elec_price: np.ndarray, size=None) -> np.ndarray:
    if size is None:
        size = bulk_dry.shape[0] if isinstance(bulk_dry, np.ndarray) else 1
    total_vol = mass_dry / np.maximum(bulk_dry, 1e-9)
    area = total_vol / pit_depth
    cover_area = 50 * MU_TO_M2  # 每套监测装置覆盖面积
    n_dev = area / cover_area   # 不取整
    unit_dev = sample_truncnorm(25000, 2500, 20000, 30000, size=size)
    purchase = n_dev * unit_dev
    ins_maint = purchase * (ins_rate + maint_rate)
    energy = n_dev * 8760 * sample_truncnorm(0.6, 0.06, 0.5, 0.7, size=size) * elec_price
    samp   = n_dev * sample_truncnorm(3000, 600, 1500, 4500, size=size)
    tech_h = sample_triangular(0.05, 0.1, 0.2, size=size) * 365
    aux_h  = sample_triangular(0.1, 0.2, 0.3, size=size) * 365
    tech   = sample_tech_worker_rate(size=size)
    aux    = sample_aux_worker_rate(size=size)
    labour = n_dev * (tech * tech_h + aux * aux_h)
    return purchase + ins_maint + energy + samp + labour

def compute_bio_co2(mass_dry_t: np.ndarray, carbon_frac: np.ndarray, eff: np.ndarray) -> np.ndarray:
    # 干基含碳率 × (44/12) × 干物质量 × 保留效率
    return carbon_frac * (44.0 / 12.0) * mass_dry_t * eff

# ================== 材料与资源（干基/价格参数） ==================
# 初始未压实“干基堆密度”三角分布（用于自然风干堆场面积）
INIT_BULK_TRI = {
    "稻谷":      (0.12, 0.15, 0.18),
    "小麦":      (0.10, 0.13, 0.16),
    "玉米":      (0.14, 0.17, 0.20),
    "其他秸秆":  (0.11, 0.14, 0.17),
    "林业生长":  (0.19, 0.22, 0.25),
}

# 坑内“压实后·干基”ρ_b（三角）：秸秆 vs 林业（用于坑内几何/体积推进）
RHO_B_TRI = {
    "agri":  (0.18, 0.20, 0.22),
    "fore":  (0.24, 0.26, 0.28),
}

# 材料（干基含碳率）
materials = {
    "稻谷":   {"group": "agri", "carbon": (0.45, 0.015, 0.42, 0.48)},
    "小麦":   {"group": "agri", "carbon": (0.45, 0.015, 0.42, 0.48)},
    "玉米":   {"group": "agri", "carbon": (0.45, 0.015, 0.42, 0.48)},
    "其他秸秆": {"group": "agri", "carbon": (0.45, 0.015, 0.42, 0.48)},
    "林业生长": {"group": "fore", "carbon": (0.47, 0.015, 0.44, 0.50)},
}

# 气候三角分布（对湿基资源进行乘法缩放）
CLIMATE_TRI_PARAMS = {
    "稻谷":   (0.91, 1.00, 1.056),
    "小麦":   (0.79, 1.00, 1.13 ),
    "玉米":   (0.71, 1.00, 1.41 ),
    "其他秸秆": (0.85, 1.00, 1.15 ),
    "林业生长": (1.00, 1.11, 2.92 ),
}

# 可用资源基数（湿基吨；随后乘以气候因子）
resource_wet_base = {
    "稻谷":  0.7483e8,
    "小麦":  0.6434e8,
    "玉米":  1.4373e8,
    "其他秸秆": 0.7122e8,
    "林业生长": 1.1723e8,
}

names = list(materials.keys())
num_species = len(names)

# 成本分解环节
sector_names = [
    '农户支付（干吨）',   # 0
    '打包成本（湿吨）',   # 1  ——含打包机年金/保维/燃油/人工
    '运输成本（湿吨·公里）',# 2
    '干燥成本',          # 3
    '挖掘设备',          # 4
    '注氮设备',          # 5
    '压实设备',          # 6
    '覆膜成本',          # 7
    '监测成本',          # 8
    '土地租赁'           # 9
]
num_sectors = len(sector_names)

# 容器
cost_breakdown = np.zeros((num_species, num_sectors, N))
unit_costs   = np.zeros((num_species, N))
bio_co2s     = np.zeros((num_species, N))
total_costs  = np.zeros((num_species, N))

# ================== Monte Carlo 主流程 ==================
for i, name in enumerate(names):
    # —— 1) 气候三角：缩放湿基资源量 ——
    c_low, c_mode, c_high = CLIMATE_TRI_PARAMS[name]
    climate_factor = sample_triangular(c_low, c_mode, c_high, size=N)
    mass_wet = resource_wet_base[name] * climate_factor  # 湿基吨（数组）

    # —— 2) 物性采样：坑内“压实后·干基”与孔隙率 ——
    group = materials[name]['group']
    if group == "fore":
        bulk_dry = sample_triangular(*RHO_B_TRI["fore"], size=N)
        mc_init = np.full(N, MC_FOR)
    else:
        bulk_dry = sample_triangular(*RHO_B_TRI["agri"], size=N)
        mc_init = np.full(N, MC_AGR)

    rho_solid = sample_truncnorm(1.50, (1.55 - 1.45) / 6.0, 1.45, 1.55, size=N)
    por = 1.0 - (bulk_dry / np.maximum(rho_solid, 1e-9))
    por = np.clip(por, 0.0, 0.95)

    # 干基含碳率
    mu_c, sd_c, low_c, high_c = materials[name]['carbon']
    carbon_frac = sample_truncnorm(mu_c, sd_c, low_c, high_c, size=N)

    # —— 3) 价格与效率等 ——
    fuel_price = sample_fuel_price(size=N)
    elec_price = sample_elec_price(size=N)
    eff        = sample_truncnorm(0.95, 0.025, 0.90, 1.00, size=N)

    # —— 4) 运输：距离与运价 ——
    dist_km   = sample_triangular(*DIST_TRI, size=N)          # km
    price_tkm = sample_transport_price_tkm(size=N)            # 元/(t·km)

    # —— 5) 湿→干质量关系 ——
    mass_dry = mass_wet * (1.0 - mc_init)                     # 干物质量（吨）

    # —— 6) 自然风干（仅 OPEX，不改质量；用“初始未压实堆密度”估面积） ——
    low_b, mode_b, high_b = INIT_BULK_TRI[name]
    init_bulk_dry = sample_triangular(low_b, mode_b, high_b, size=N)  # 干基·未压实
    bulk_wet_init = init_bulk_dry / (1.0 - mc_init)                   # 湿态·未压实
    stack_h = sample_triangular(*STACK_H_TRI, size=N)                 # m
    yard_area = mass_wet / np.maximum(bulk_wet_init, 1e-9) / np.maximum(stack_h, 1e-9) * YARD_SAFETY
    wage_scale = 1.0
    land_scale = 1.0
    _dry = compute_natural_drying_rates(yard_area, mass_wet, wage_scale, land_scale, size=N)
    drying_cost = _dry['opex_total']

    # —— 7) 农户支付（按干吨） ——
    farm_rate = sample_triangular(15.0, 20.0, 25.0, size=N)  # 元/干吨（占位分布，可换区域价）
    farmer_payment = farm_rate * mass_dry

    # —— 8) 打包机（按初始湿吨）：CAPEX年金 + 保维 + 燃油 + 人工 ——
    cap_baler_base, opex_baler, _hrs_baler = sample_baler(mass_wet, fuel_price, size=N)
    salvage_baler = sample_salvage_rate(size=N)
    # 年金化（用 T_BALER 更换周期）
    annual_dep_baler = annualized_capex_general(cap_baler_base, T_BALER, project_life, r, salvage_baler)
    # 保费与维护
    cost_ins_baler   = cap_baler_base * ins_rate
    cost_maint_baler = cap_baler_base * maint_rate
    baler_cost_total = annual_dep_baler + opex_baler + cost_ins_baler + cost_maint_baler

    # —— 9) 运输成本（按湿吨计费） ——
    cost_trans = dist_km * price_tkm * mass_wet

    # —— 10) 体积/面积（干基一致性） ——
    total_vol = mass_dry / np.maximum(bulk_dry, 1e-9)  # m3
    area      = total_vol / pit_depth                  # m2
    pore_vol  = total_vol * por                        # m3（注氮体积）

    # —— 11) 设备成本（挖掘/注氮/压实） ——
    cap_exc, opex_exc = 0.0, 0.0
    cap_inj, opex_inj = 0.0, 0.0
    cap_cp,  opex_cp  = 0.0, 0.0

    # 挖掘
    cap_exc, opex_exc, _ = sample_excavation(total_vol, fuel_price, size=N)
    # 注氮（如需关闭，可在顶部 USE_INJECTION 开关，但本版默认开启）
    cap_inj, opex_inj, _ = sample_nitrogen_injection(pore_vol, elec_price, size=N)
    # 压实
    cap_cp,  opex_cp,  _ = sample_compaction(area, fuel_price, size=N)

    # —— 12) 年金化与保险维护（挖掘/注氮/压实） ——
    salvage_exc = sample_salvage_rate(size=N)
    salvage_inj = sample_salvage_rate(size=N)
    salvage_cp  = sample_salvage_rate(size=N)

    annual_dep_exc = annualized_capex_general(cap_exc, replacement_cycle, project_life, r, salvage_exc) if np.any(cap_exc) else 0.0
    annual_dep_inj = annualized_capex_general(cap_inj, replacement_cycle, project_life, r, salvage_inj) if np.any(cap_inj) else 0.0
    annual_dep_cp  = annualized_capex_general(cap_cp,  replacement_cycle, project_life, r, salvage_cp)  if np.any(cap_cp)  else 0.0

    cost_ins_exc, cost_maint_exc = cap_exc * ins_rate, cap_exc * maint_rate
    cost_ins_inj, cost_maint_inj = cap_inj * ins_rate, cap_inj * maint_rate
    cost_ins_cp,  cost_maint_cp  = cap_cp  * ins_rate, cap_cp  * maint_rate

    # —— 13) 覆膜与监测、地租 ——
    film_area = compute_film_area_square(area, pit_depth, mode=FILM_COVER_MODE, size=N)
    cost_film = compute_film_OPEX(film_area, size=N)
    cost_monitor = compute_monitor_OPEX(mass_dry, bulk_dry, por, elec_price, size=N)
    cost_lease = area * sample_triangular(1.0, 1.5, 2.0, size=N)

    # —— 14) 合计 —— 
    excav_cost     = annual_dep_exc + opex_exc + cost_ins_exc + cost_maint_exc
    injection_cost = annual_dep_inj + opex_inj + cost_ins_inj + cost_maint_inj
    comp_cost      = annual_dep_cp  + opex_cp  + cost_ins_cp  + cost_maint_cp

    bio_co2 = compute_bio_co2(mass_dry, carbon_frac, eff)

    total_cost = (farmer_payment + baler_cost_total + cost_trans + drying_cost
                  + excav_cost + injection_cost + comp_cost
                  + cost_film + cost_monitor + cost_lease)

    # 有效性检查
    valid = (bio_co2 > 0) & (total_cost > 0)
    total_cost = np.where(valid, total_cost, np.nan)
    bio_co2    = np.where(valid, bio_co2,    np.nan)

    # 存储结果
    unit_costs[i, :]  = total_cost / bio_co2
    bio_co2s[i, :]    = bio_co2
    total_costs[i, :] = total_cost

    # 分环节成本记录
    cost_breakdown[i, 0, :] = farmer_payment
    cost_breakdown[i, 1, :] = baler_cost_total
    cost_breakdown[i, 2, :] = cost_trans
    cost_breakdown[i, 3, :] = drying_cost
    cost_breakdown[i, 4, :] = excav_cost
    cost_breakdown[i, 5, :] = injection_cost
    cost_breakdown[i, 6, :] = comp_cost
    cost_breakdown[i, 7, :] = cost_film
    cost_breakdown[i, 8, :] = cost_monitor
    cost_breakdown[i, 9, :] = cost_lease

# ---------------- 全国加权与统计 ----------------
sum_costs = np.nansum(total_costs, axis=0)
sum_co2   = np.nansum(bio_co2s, axis=0)
weighted_unit_cost = sum_costs / sum_co2

# 转换美元
unit_costs_usd          = unit_costs / EXCHANGE_RATE
weighted_unit_cost_usd  = weighted_unit_cost / EXCHANGE_RATE
sum_costs_usd           = sum_costs / EXCHANGE_RATE

# 全国各环节成本（美元/tCO2）
national_sector_costs          = np.nansum(cost_breakdown, axis=0)              # (num_sectors, N)
national_sector_unit_costs     = national_sector_costs / sum_co2                # (num_sectors, N)
national_sector_unit_costs_usd = national_sector_unit_costs / EXCHANGE_RATE     # (num_sectors, N)

# 直方图与 KDE（保护：样本>2 才做 KDE）
valid_mask = np.isfinite(weighted_unit_cost_usd)
vals = weighted_unit_cost_usd[valid_mask]

if np.sum(valid_mask) > 2:
    hist_values, bin_edges = np.histogram(vals, bins=50, density=False)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    kde = gaussian_kde(vals)
    kde_values = kde(bin_centers)
else:
    hist_values = np.array([np.sum(valid_mask)])
    bin_edges = np.array([np.nan, np.nan])
    bin_centers = np.array([np.nan])
    kde_values = np.array([np.nan])

hist_data = pd.DataFrame({
    'Bin_Start': bin_edges[:-1] if np.all(np.isfinite(bin_edges)) else [],
    'Bin_End': bin_edges[1:] if np.all(np.isfinite(bin_edges)) else [],
    'Bin_Center': bin_centers if np.all(np.isfinite(bin_centers)) else [],
    'Frequency': hist_values if np.all(np.isfinite(hist_values)) else []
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

# 各生物质×各环节（美元/tCO2）——均值(比值)口径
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

# ================== 保存 Excel ==================
with pd.ExcelWriter('NBCCS_Natural_Drying_Rigorous_Modified.xlsx') as writer:
    hist_data.to_excel(writer, sheet_name='直方图与KDE数据', index=False)
    stats_data.to_excel(writer, sheet_name='均值和置信区间', index=False)
    species_sector_df.to_excel(writer, sheet_name='各生物质环节成本')
    national_sector_df.to_excel(writer, sheet_name='全国各环节成本', index=False)
    weighted_cost_results.to_excel(writer, sheet_name='全国加权成本模拟', index=False)
    species_df.to_excel(writer, sheet_name='各原料平均单位成本')
    national_df.to_excel(writer, sheet_name='全国加权单位成本', index=False)
    national_total_df.to_excel(writer, sheet_name='全国年度总成本', index=False)

print('✅ 完成：打包机 已纳入 年金化+残值+保险+维护+燃油+人工；农户(干吨)/打包(湿吨)/运输(湿吨·公里) 口径生效。')
print('✅ Excel 已保存：NBCCS_Natural_Drying_Rigorous_Modified.xlsx')
