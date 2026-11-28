# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd
from scipy.stats import truncnorm, gaussian_kde

# ================= 配置与说明 =================
np.random.seed(42)
N = 10000  # Monte Carlo 模拟次数

# 折现与年金化参数
r: float = 0.08
project_life: int = 20
replacement_cycle: int = 10

# 设备年度工作小时
hours_excavator: float = 1800
hours_injector: float = 700
hours_compactor: float = 700
hours_dryer: float = 700
hours_cement_mixer: float = 1000  # 搅拌机年工时 h

# 坑深 (m)
pit_depth: float = 5.0

# 保险和维护费率
ins_rate: float = 0.005
maint_rate: float = 0.04

# 单位与汇率
MU_TO_M2: float = 666.7
EXCHANGE_RATE: float = 7.1428
SMALL: float = 1e-12  # 防止除零

# 含水率参数（干燥目标）
mc_target = 14.0  # 目标含水率 (% 湿基)

# ===== 水泥内衬参数（六面） =====
cement_thickness = 0.05   # m
cement_density  = 2400    # kg/m3
baseline_cement_rate  = 15.0   # 搅拌效率 m3/h
baseline_laying_rate  = 100.0  # 铺设效率 m2/h
baseline_cement_fuel  = 10.0   # 搅拌机油耗 L/h

# ---------------- 随机采样函数 ----------------
def sample_truncnorm(mu: float, sd: float, low: float, high: float, size=1):
    a, b = (low - mu) / sd, (high - mu) / sd
    vals = truncnorm.rvs(a, b, loc=mu, scale=sd, size=size)
    return vals.flatten()

def sample_triangular(low: float, mode: float, high: float, size=1):
    return np.random.triangular(low, mode, high, size=size).flatten()

def sample_aux_worker_rate(size=1) -> np.ndarray:
    return sample_truncnorm(25, 5, 15, 35, size=size)

def sample_tech_worker_rate(size=1) -> np.ndarray:
    return sample_truncnorm(40, 8, 30, 60, size=size)

def sample_salvage_rate(size=1) -> np.ndarray:
    return sample_triangular(0.10, 0.15, 0.20, size=size)

def sample_fuel_price(size=1) -> np.ndarray:
    return sample_truncnorm(7.0, (8.0 - 6.0) / 6, 6.0, 8.0, size=size)

def sample_elec_price(size=1) -> np.ndarray:
    mu, low, high = 0.6, 0.55, 0.65
    sd = (high - low) / 6.0
    return sample_truncnorm(mu, sd, low, high, size=size)

def sample_uniform(low: float, high: float, size=1):
    return np.random.uniform(low, high, size=size).flatten()

# ---------------- 年金化函数 ----------------
def annualized_capex_general(inv: np.ndarray, replacement_cycle: int, project_life: int,
                             r: float, salvage_rate: np.ndarray) -> np.ndarray:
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

# ---------------- 电热干燥（向量化） ----------------
def sample_drying_cost_electric_vectorized(
        dry_matter: float,
        mc_initial: np.ndarray,
        mc_target: float,
        base_capacity_mean: float = 3.0,
        base_capacity_var: float = 0.3,
        base_price_mean: float = 350000,
        base_price_sd: float = 35000,
        hours_dryer: float = hours_dryer,
        replacement_cycle: int = replacement_cycle,
        project_life: int = project_life,
        r: float = r,
        size: int = N
):
    # 注意：此函数内部根据传入的 dry_matter 和 mc_initial 反推 mass_wet
    mass_wet = dry_matter / ((100 - mc_initial) / 100.0)
    final_mass_wet = dry_matter / ((100 - mc_target) / 100.0)
    water_removed = mass_wet - final_mass_wet

    temp_initial = sample_uniform(10, 30, size=size)
    temp_drying  = sample_uniform(80, 120, size=size)
    delta_T = np.maximum(temp_drying - temp_initial, 0.1)

    c_bio   = sample_truncnorm(1.6, 0.2, 1.3, 2.0, size=size)
    c_water = sample_truncnorm(4.18, 0.1, 4.0, 4.3, size=size)
    h_vap   = sample_truncnorm(2256, 50, 2200, 2300, size=size)

    energy_kJ_per_kg = h_vap + c_water * delta_T + c_bio * delta_T
    energy_kWh_th_per_kg = energy_kJ_per_kg / 3600.0

    elec_eff   = sample_truncnorm(0.95, 0.02, 0.90, 1.00, size=size)
    elec_price = sample_elec_price(size=size)

    elec_energy_kWh   = energy_kWh_th_per_kg * water_removed * 1000 / elec_eff
    opex_energy_total = elec_energy_kWh * elec_price

    base_capacity   = sample_truncnorm(base_capacity_mean, base_capacity_var,
                                       base_capacity_mean - base_capacity_var,
                                       base_capacity_mean + base_capacity_var, size=size)
    capacity_per_unit = base_capacity * hours_dryer
    units_needed      = mass_wet / capacity_per_unit
    unit_price        = sample_truncnorm(base_price_mean, base_price_sd,
                                         base_price_mean * 0.8, base_price_mean * 1.2, size=size)
    capex_total = units_needed * unit_price

    salvage_frac = sample_triangular(0.10, 0.15, 0.20, size=size)
    annualized_capex_val = annualized_capex_general(capex_total, replacement_cycle, project_life, r, salvage_frac)

    labor_hours_per_ton_dry = sample_triangular(0.05, 0.08, 0.12, size=size)
    tech_rate = sample_tech_worker_rate(size=size)
    aux_frac  = sample_triangular(0.1, 0.2, 0.3, size=size)
    aux_rate  = sample_aux_worker_rate(size=size)
    opex_labor_total = (labor_hours_per_ton_dry * tech_rate + labor_hours_per_ton_dry * aux_frac * aux_rate) * dry_matter

    ins_cost   = capex_total * ins_rate
    maint_cost = capex_total * maint_rate

    drying_cost = annualized_capex_val + opex_energy_total + opex_labor_total + ins_cost + maint_cost
    return {
        'drying_cost': drying_cost,
        'water_removed': water_removed,
        'final_mass_wet': final_mass_wet,
        'dry_matter': dry_matter
    }

# ---------------- CAPEX & OPEX 计算 ----------------
baseline_excavation_fuel = 25.0
baseline_injection_rate = 750.0
baseline_injection_energy = 0.225
baseline_compaction_rate = 9000.0
baseline_compaction_fuel = 22.0

def sample_excavation(total_vol: np.ndarray, fuel_price: np.ndarray, size=None):
    if size is None:
        size = total_vol.shape[0] if isinstance(total_vol, np.ndarray) else 1
    rate = sample_truncnorm(165.0, 5.0, 150.0, 180.0, size=size)  # m3/h
    hrs = total_vol / np.maximum(rate, SMALL)
    unit_price = sample_truncnorm(600000, 60000, 480000, 720000, size=size)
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
    hrs = pore_vol / np.maximum(rate, SMALL)
    unit_price = sample_truncnorm(1000000, 100000, 800000, 1200000, size=size)
    cap = hrs / hours_injector * unit_price
    tech = sample_tech_worker_rate(size=size)
    opex = hrs * tech
    aux_frac = sample_triangular(0.1, 0.2, 0.3, size=size)
    opex += hrs * aux_frac * sample_aux_worker_rate(size=size)
    energy_consumption = sample_truncnorm(baseline_injection_energy, (baseline_injection_energy * 0.05) / 1.96,
                                          baseline_injection_energy * 0.95, baseline_injection_energy * 1.05, size=size)
    opex += pore_vol * energy_consumption * elec_price
    return cap, opex, hrs

def sample_compaction(area: np.ndarray, fuel_price: np.ndarray, size=None):
    if size is None:
        size = area.shape[0] if isinstance(area, np.ndarray) else 1
    rate = sample_truncnorm(baseline_compaction_rate, (baseline_compaction_rate * 0.05) / 1.96,
                            baseline_compaction_rate * 0.95, baseline_compaction_rate * 1.05, size=size)
    hrs = 5.0 * (area / np.maximum(rate, SMALL))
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

# ---------------- 气候三角参数（中文→英文映射） ----------------
CLIMATE_TRI_PARAMS = {
    "rice":   (0.91, 1.00, 1.056),
    "wheat":  (0.79, 1.00, 1.13 ),
    "corn":   (0.71, 1.00, 1.41 ),
    "other":  (0.85, 1.00, 1.15 ),
    "forest": (1.00, 1.11, 2.92 ),
}
CN2EN = {"稻谷":"rice","小麦":"wheat","玉米":"corn","其他秸秆":"other","林业生长":"forest"}

# ---------------- 水泥内衬成本函数 ----------------
def sample_cement_work(area: np.ndarray, volume: np.ndarray, fuel_price: np.ndarray, size=None):
    if size is None:
        size = area.shape[0] if isinstance(area, np.ndarray) else 1
    side_len = np.sqrt(np.maximum(area, 0.0))     # 近似方形坑
    side_area = 4 * side_len * pit_depth
    total_cement_area = 2 * area + side_area

    cement_vol  = total_cement_area * cement_thickness           # m3
    cement_mass = cement_vol * cement_density / 1000.0           # 吨
    material_cost = cement_mass * sample_truncnorm(500, 50, 400, 600, size=size)  # 元/吨

    work_rate = sample_truncnorm(baseline_cement_rate, (baseline_cement_rate * 0.05)/1.96,
                                 baseline_cement_rate*0.95, baseline_cement_rate*1.05, size=size)  # m3/h
    mixing_hours = cement_vol / np.maximum(work_rate, SMALL)
    unit_price = sample_truncnorm(300000, 30000, 240000, 360000, size=size)  # 元/台
    cap = mixing_hours / hours_cement_mixer * unit_price

    laying_rate = sample_truncnorm(baseline_laying_rate, (baseline_laying_rate * 0.05)/1.96,
                                   baseline_laying_rate*0.95, baseline_laying_rate*1.05, size=size)  # m2/h
    laying_hours = total_cement_area / np.maximum(laying_rate, SMALL)
    tech = sample_tech_worker_rate(size=size)
    opex_labor = laying_hours * tech
    aux_frac = sample_triangular(0.1, 0.2, 0.3, size=size)
    opex_labor += laying_hours * aux_frac * sample_aux_worker_rate(size=size)
    opex_labor += mixing_hours * tech  # 搅拌机操作

    fuel_rate = sample_truncnorm(baseline_cement_fuel, (baseline_cement_fuel * 0.05)/1.96,
                                 baseline_cement_fuel*0.95, baseline_cement_fuel*1.05, size=size)
    fuel_cost = mixing_hours * fuel_rate * fuel_price

    opex = material_cost + opex_labor + fuel_cost
    return cap, opex, mixing_hours

def compute_film_OPEX(area: np.ndarray, size=None) -> np.ndarray:
    if size is None:
        size = area.shape[0] if isinstance(area, np.ndarray) else 1
    price = sample_truncnorm(3, 0.5, 2, 4, size=size)
    tech = sample_truncnorm(40, 8, 30, 60, size=size)
    cost = area * price + area * sample_truncnorm(0.008, 0.002, 0.005, 0.015, size=size) * tech
    aux = sample_triangular(0.1, 0.2, 0.3, size=size)
    cost += area * aux * sample_aux_worker_rate(size=size)
    return cost

def compute_monitor_OPEX(area: np.ndarray, elec_price: np.ndarray, size=None) -> np.ndarray:
    if size is None:
        size = area.shape[0] if isinstance(area, np.ndarray) else 1
    cover_area = 50 * MU_TO_M2
    n_dev = area / np.maximum(cover_area, SMALL)
    unit_dev = sample_truncnorm(25000, 2500, 20000, 30000, size=size)
    purchase = n_dev * unit_dev
    ins_maint = purchase * (ins_rate + maint_rate)
    energy = n_dev * 8760 * sample_truncnorm(0.6, 0.06, 0.5, 0.7, size=size) * elec_price
    samp = n_dev * sample_truncnorm(3000, 600, 1500, 4500, size=size)
    tech_h = sample_triangular(0.05, 0.1, 0.2, size=size) * 365
    aux_h = sample_triangular(0.1, 0.2, 0.3, size=size) * 365
    tech = sample_tech_worker_rate(size=size)
    aux = sample_aux_worker_rate(size=size)
    labour = n_dev * (tech * tech_h + aux * aux_h)
    return purchase + ins_maint + energy + samp + labour

def compute_bio_co2(dry_matter: np.ndarray, carbon_frac: np.ndarray, eff: np.ndarray) -> np.ndarray:
    return carbon_frac * (44.0 / 12.0) * dry_matter * eff

# ---------------- 材料与资源（新口径：去掉 bulk/por 常量分布） ----------------
materials = {
    "稻谷":   {"price_center": 250, "carbon": (0.45, 0.015, 0.42, 0.48)},
    "小麦":   {"price_center": 230, "carbon": (0.45, 0.015, 0.42, 0.48)},
    "玉米":   {"price_center": 240, "carbon": (0.45, 0.015, 0.42, 0.48)},
    "其他秸秆": {"price_center": 240, "carbon": (0.45, 0.015, 0.42, 0.48)},
    "林业生长": {"price_center": 300, "carbon": (0.47, 0.015, 0.44, 0.50)},
}

# 可用生物质资源（吨，湿基）——基准（全国总量按你的输入，后续会乘气候因子）
resource_frac = np.array([0.7483, 0.6434, 1.4373, 0.7122, 1.1723]) * 1e8
names = list(materials.keys())
num_species = len(names)

# 成本矩阵（扩展为10个环节，含水泥内衬）
sector_names = ['材料成本', '运输成本', '干燥成本', '挖掘设备', '水泥内衬', '注氮设备', '压实设备', '覆膜成本', '监测成本', '土地租赁']
cost_breakdown = np.zeros((num_species, len(sector_names), N))

# 结果容器
unit_costs = np.zeros((num_species, N))
bio_co2s = np.zeros((num_species, N))
total_costs = np.zeros((num_species, N))

# ------------- 关键物理抽样：ρ_solid + ρ_b → por -------------
rho_solid = sample_truncnorm(1.50, (1.55 - 1.45) / 6.0, 1.45, 1.55, size=N)  # t/m3

# ---------------- Monte Carlo 主流程 ----------------
for i, name in enumerate(names):
    # 初始含水率（基准）
    mc_initial_fixed = 25.0 if name == "林业生长" else 20.0

    # === 基准资源量（湿基/干基） ===
    mass_wet_base = resource_frac[i]  # 湿基
    dry_matter_base = mass_wet_base * (100.0 - mc_initial_fixed) / 100.0  # 干物质（干燥前）

    # === 气候三角因子：资源可得量口径（同时作用湿基与干基） ===
    en_key = CN2EN[name]
    clim_low, clim_mode, clim_high = CLIMATE_TRI_PARAMS[en_key]
    clim_factor = sample_triangular(clim_low, clim_mode, clim_high, size=N)

    # 把气候因子直接作用到供给量上（湿基与干基同时）
    mass_wet = mass_wet_base * clim_factor
    dry_matter_fixed = dry_matter_base * clim_factor

    # === 物性：压实后干基体积密度 ρ_b；孔隙率 por=1-ρ_b/ρ_solid（裁剪） ===
    if name == '林业生长':
        rho_b = sample_triangular(0.24, 0.26, 0.28, size=N)  # t/m3
    else:
        rho_b = sample_triangular(0.18, 0.20, 0.22, size=N)  # t/m3
    por = np.clip(1.0 - (rho_b / np.maximum(rho_solid, SMALL)), 0.0, 0.95)

    # === 价格与碳分数、能价、工资等 ===
    mu_c, sd_c, low_c, high_c = materials[name]['carbon']
    price_center = materials[name]['price_center']
    carbon_frac = sample_truncnorm(mu_c, sd_c, low_c, high_c, size=N)

    fuel_price = sample_fuel_price(size=N)
    elec_price = sample_elec_price(size=N)
    eff        = sample_truncnorm(0.95, 0.025, 0.90, 1.00, size=N)
    price_u    = sample_truncnorm(price_center, 50, price_center - 50, price_center + 50, size=N)
    dist       = sample_triangular(20, 30, 40, size=N)          # km
    price_tkm  = sample_triangular(0.8, 1.0, 1.2, size=N)       # 元/(t·km)

    # === 成本项（采购与运输随气候变化） ===
    # 采购（仍按干基结算，但已被气候放大/缩小）
    cost_price = price_u * dry_matter_fixed
    # 运输（湿基吨×距离×运价，已被气候放大/缩小）
    cost_trans = dist * price_tkm * mass_wet

    # === 干燥（能耗/设备/人工按干基处理量；传入的干基已含气候放大） ===
    mc_initial_arr = np.full(N, mc_initial_fixed)
    drying_results = sample_drying_cost_electric_vectorized(
        dry_matter=dry_matter_fixed,
        mc_initial=mc_initial_arr,
        mc_target=mc_target,
        hours_dryer=hours_dryer,
        replacement_cycle=replacement_cycle,
        project_life=project_life,
        r=r,
        size=N
    )
    drying_cost = drying_results['drying_cost']
    dry_matter  = drying_results['dry_matter']  # = dry_matter_fixed（已含气候）

    # === 几何量（由干基推进；干基已含气候） ===
    total_vol = dry_matter / np.maximum(rho_b, SMALL)  # m3
    area      = total_vol / np.maximum(pit_depth, SMALL)  # m2
    pore_vol  = total_vol * por                            # m3

    # === 设备 & 水泥内衬 ===
    cap_exc, opex_exc, _ = sample_excavation(total_vol, fuel_price, size=N)
    cap_cement, opex_cement, _ = sample_cement_work(area, total_vol, fuel_price, size=N)
    cap_inj, opex_inj, _ = sample_nitrogen_injection(pore_vol, elec_price, size=N)
    cap_cp,  opex_cp,  _ = sample_compaction(area, fuel_price, size=N)

    # === 年金化 + 保维 ===
    salvage_rate_arr = sample_salvage_rate(size=N)
    annual_dep_exc    = annualized_capex_general(cap_exc,    replacement_cycle, project_life, r, salvage_rate_arr)
    annual_dep_cement = annualized_capex_general(cap_cement, replacement_cycle, project_life, r, salvage_rate_arr)
    annual_dep_inj    = annualized_capex_general(cap_inj,    replacement_cycle, project_life, r, salvage_rate_arr)
    annual_dep_cp     = annualized_capex_general(cap_cp,     replacement_cycle, project_life, r, salvage_rate_arr)

    cost_ins_exc,    cost_maint_exc    = cap_exc    * ins_rate, cap_exc    * maint_rate
    cost_ins_cement, cost_maint_cement = cap_cement * ins_rate, cap_cement * maint_rate
    cost_ins_inj,    cost_maint_inj    = cap_inj    * ins_rate, cap_inj    * maint_rate
    cost_ins_cp,     cost_maint_cp     = cap_cp     * ins_rate, cap_cp     * maint_rate

    # === 其他环节 ===
    cost_film    = compute_film_OPEX(area, size=N)
    cost_monitor = compute_monitor_OPEX(area, elec_price, size=N)
    cost_lease   = area * sample_triangular(1.0, 1.5, 2.0, size=N)

    # === 汇总费用 ===
    excav_cost     = annual_dep_exc    + opex_exc    + cost_ins_exc    + cost_maint_exc
    cement_cost    = annual_dep_cement + opex_cement + cost_ins_cement + cost_maint_cement
    injection_cost = annual_dep_inj    + opex_inj    + cost_ins_inj    + cost_maint_inj
    comp_cost      = annual_dep_cp     + opex_cp     + cost_ins_cp     + cost_maint_cp

    # === 碳量（干基已含气候） ===
    bio_co2 = compute_bio_co2(dry_matter, carbon_frac, eff)

    total_cost = (cost_price + cost_trans + drying_cost +
                  excav_cost + cement_cost + injection_cost + comp_cost +
                  cost_film + cost_monitor + cost_lease)

    # === 有效性与存储 ===
    bio_co2    = np.asarray(bio_co2).flatten()
    total_cost = np.asarray(total_cost).flatten()
    valid_mask = (bio_co2 > 0) & (total_cost > 0)
    bio_co2    = np.where(valid_mask, bio_co2, np.nan)
    total_cost = np.where(valid_mask, total_cost, np.nan)

    unit_costs[i, :]  = total_cost / bio_co2
    bio_co2s[i, :]    = bio_co2
    total_costs[i, :] = total_cost

    # 分环节
    cost_breakdown[i, 0, :] = cost_price
    cost_breakdown[i, 1, :] = cost_trans
    cost_breakdown[i, 2, :] = drying_cost
    cost_breakdown[i, 3, :] = excav_cost
    cost_breakdown[i, 4, :] = cement_cost
    cost_breakdown[i, 5, :] = injection_cost
    cost_breakdown[i, 6, :] = comp_cost
    cost_breakdown[i, 7, :] = cost_film
    cost_breakdown[i, 8, :] = cost_monitor
    cost_breakdown[i, 9, :] = cost_lease

# ---------------- 全国加权与输出 ----------------
sum_costs = np.nansum(total_costs, axis=0)
sum_co2   = np.nansum(bio_co2s, axis=0)
weighted_unit_cost      = sum_costs / sum_co2                 # 元/tCO2
weighted_unit_cost_usd  = weighted_unit_cost / EXCHANGE_RATE  # 美元/tCO2
sum_costs_usd           = sum_costs / EXCHANGE_RATE

# 各环节（全国口径）
national_sector_costs          = np.nansum(cost_breakdown, axis=0)   # 元
national_sector_unit_costs     = national_sector_costs / sum_co2     # 元/tCO2
national_sector_unit_costs_usd = national_sector_unit_costs / EXCHANGE_RATE

# 直方图与KDE输入数据
hist_values, bin_edges = np.histogram(weighted_unit_cost_usd, bins=50, density=False)
bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
kde = gaussian_kde(weighted_unit_cost_usd[~np.isnan(weighted_unit_cost_usd)])
kde_values = kde(bin_centers)

hist_data = pd.DataFrame({
    'Bin_Start': bin_edges[:-1],
    'Bin_End': bin_edges[1:],
    'Bin_Center': bin_centers,
    'Frequency': hist_values,
    'KDE': kde_values
})

# 统计
mean_val = np.nanmean(weighted_unit_cost_usd)
ci_5  = np.nanpercentile(weighted_unit_cost_usd, 5)
ci_50 = np.nanpercentile(weighted_unit_cost_usd, 50)
ci_95 = np.nanpercentile(weighted_unit_cost_usd, 95)

stats_data = pd.DataFrame({
    '统计量': ['均值', '5%分位数', '50%分位数', '95%分位数'],
    '值(美元/tCO2)': [mean_val, ci_5, ci_50, ci_95]
})

# 各生物质×各环节（美元/tCO2）
num_sectors = len(sector_names)
species_sector_costs_usd = np.zeros((num_species, num_sectors))
for i in range(num_species):
    for j in range(num_sectors):
        species_sector_costs_usd[i, j] = np.nanmean((cost_breakdown[i, j, :] / EXCHANGE_RATE) / bio_co2s[i, :])

species_sector_df = pd.DataFrame(
    species_sector_costs_usd,
    index=names,
    columns=[f"{sector} (美元/tCO2)" for sector in sector_names]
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

# 10000次全国加权结果
weighted_cost_simulations = pd.DataFrame({
    '模拟序号': np.arange(1, N+1),
    '全国加权单位成本(元/tCO2)': weighted_unit_cost,
    '全国加权单位成本(美元/tCO2)': weighted_unit_cost_usd,
    '全国总成本(美元)': sum_costs_usd,
    '全国总封存量(tCO2)': sum_co2
})

# 汇总表
species_df = pd.DataFrame({
    '原料平均单位成本(美元/tCO2)': np.nanmean(unit_costs / EXCHANGE_RATE, axis=1),
}, index=names)

national_df = pd.DataFrame({
    '全国加权单位成本均值(美元/tCO2)': [np.nanmean(weighted_unit_cost_usd)],
    '标准差': [np.nanstd(weighted_unit_cost_usd)],
    '5%分位': [np.nanpercentile(weighted_unit_cost_usd, 5)],
    '50%分位': [np.nanpercentile(weighted_unit_cost_usd, 50)],
    '95%分位': [np.nanpercentile(weighted_unit_cost_usd, 95)],
})

national_total_df = pd.DataFrame({
    '全国年度总成本均值(美元)': [np.nanmean(sum_costs_usd)],
    '标准差': [np.nanstd(sum_costs_usd)],
    '5%分位': [np.nanpercentile(sum_costs_usd, 5)],
    '50%分位': [np.nanpercentile(sum_costs_usd, 50)],
    '95%分位': [np.nanpercentile(sum_costs_usd, 95)],
})

# 保存
with pd.ExcelWriter('Dry_Biomass_Cost_Analysis_Results.xlsx') as writer:
    hist_data.to_excel(writer, sheet_name='直方图与KDE数据', index=False)
    stats_data.to_excel(writer, sheet_name='均值和置信区间', index=False)
    species_sector_df.to_excel(writer, sheet_name='各生物质环节成本')
    national_sector_df.to_excel(writer, sheet_name='全国各环节成本', index=False)
    weighted_cost_simulations.to_excel(writer, sheet_name='10000次模拟结果', index=False)
    species_df.to_excel(writer, sheet_name='各原料平均单位成本')
    national_df.to_excel(writer, sheet_name='全国加权单位成本', index=False)
    national_total_df.to_excel(writer, sheet_name='全国年度总成本', index=False)

print("分析完成! 结果已保存到 Dry_Biomass_Cost_Analysis_Results.xlsx")
