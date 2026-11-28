# -*- coding: utf-8 -*-
"""
Biochar pathway — DRY-basis unified version (except transport tariff is wet t·km,
converted to DRY-basis cost).

All costs/benefits and sequestration are per tonne of dry biomass (t-dry).
National weighting uses dynamic DRY mass: wet_resource × climate × dry_fraction.
Outputs consolidated into ONE Excel.
"""

import numpy as np
import pandas as pd
from scipy.stats import truncnorm, gaussian_kde
import warnings

warnings.filterwarnings('ignore', category=RuntimeWarning)

# ===== Globals =====
usd_to_rmb = 7.1428
N = 10000
np.random.seed(42)

# Moisture → dry fraction
MC_AGR_PCT = 20.0   # agri
MC_FOR_PCT = 25.0   # forestry
def get_dry_fraction(name):
    return (100.0 - (MC_FOR_PCT if name == "林业残余" else MC_AGR_PCT)) / 100.0

# Wet-base resources (t/yr) and climate
resource_wet_base = {
    "稻谷":   0.7483e8,
    "小麦":   0.6434e8,
    "玉米":   1.4373e8,
    "其他秸秆": 0.7122e8,
    "林业残余": 1.1723e8,
}
CLIMATE_TRI_PARAMS = {
    "稻谷":   (0.91, 1.00, 1.056),
    "小麦":   (0.79, 1.00, 1.13),
    "玉米":   (0.71, 1.00, 1.41),
    "其他秸秆": (0.85, 1.00, 1.15),
    "林业残余": (1.00, 1.11, 2.92),
}

# Transport (wet t·km tariff)
DIST_TRI      = (20.0, 30.0, 40.0)      # km
PRICE_TKM_TRI = (0.8, 1.0, 1.2)         # RMB/(t·km)

# Biochar params (DRY-basis)
# alpha: t char / t dry biomass; beta: t C / t char; progas: t syngas / t dry biomass
bio_params = {
    "稻谷":   {"alpha": 0.362, "beta": 0.529, "progas": 2.79, "price_rmb": 250},
    "小麦":   {"alpha": 0.429, "beta": 0.493, "progas": 1.64, "price_rmb": 230},
    "玉米":   {"alpha": 0.286, "beta": 0.630, "progas": 4.09, "price_rmb": 240},
    "其他秸秆": {"alpha": 0.268, "beta": 0.652, "progas": 2.84, "price_rmb": 240},
    "林业残余": {"alpha": 0.292, "beta": 0.772, "progas": 2.68, "price_rmb": 300},
}

# Yield uplift & application
yield_pct = {"稻谷": 0.114, "小麦": 0.144, "玉米": 0.105, "其他秸秆": 0.121, "林业残余": 0.180}
Y0        = {"稻谷": 7.03,  "小麦": 5.42,  "玉米": 6.10,  "其他秸秆": 5.00,  "林业残余": 5.00}
app_rate  = {"稻谷": 20.0,  "小麦": 20.0,  "玉米": 20.0,  "其他秸秆": 20.0,  "林业残余": 20.0}  # t-char/ha
crop_price= {"稻谷": 391,   "小麦": 339,   "玉米": 265,   "其他秸秆": 332,   "林业残余": 1662}  # USD/t crop

# ===== Samplers =====
def tri(low, mode, high, size=N): return np.random.triangular(low, mode, high, size=size)
def tnorm(mean, sd, low, high, size=N):
    a, b = (low-mean)/sd, (high-mean)/sd
    return truncnorm.rvs(a, b, loc=mean, scale=sd, size=size)

def sample_purchase_price_B_style_rmb(center_rmb, size=N):
    sd, low, high = 50.0, center_rmb - 50.0, center_rmb + 50.0
    a, b = (low-center_rmb)/sd, (high-center_rmb)/sd
    return truncnorm.rvs(a, b, loc=center_rmb, scale=sd, size=size)  # RMB/t-dry

def sample_salvage_rate(size=N): return tri(0.10, 0.15, 0.20, size=size)

# Finance
r = 0.08
project_life = 20
factor = 44.0/12.0  # CO2/C

# DRY-basis cost intensities
# CAPEX (USD/t-dry throughput), perturbed
capex_mean_dry, capex_sd_dry = 105.0, 105.0*0.15
capex_low_dry, capex_high_dry = 105.0*0.70, 105.0*1.30
capex_initial_dry = tnorm(capex_mean_dry, capex_sd_dry, capex_low_dry, capex_high_dry, size=N)

# OPEX (USD/t-dry)
opex_mode_dry = 22.5
opex_dry = tri(opex_mode_dry*0.8, opex_mode_dry, opex_mode_dry*1.2, size=N)

# Pretreatment (USD/t-dry)
def sample_pret_dry(name, size=N):
    if name == "林业残余":
        return tri(12.4,  (12.4+15.2)/2, 15.2,  size=size)
    else:
        return tri(12.2,  (12.2+18.4)/2, 18.4,  size=size)

# Transport tariff (RMB/t·km) → USD/t transported (any material per tonne)
dist_km       = tri(*DIST_TRI, size=N)                 # km
price_tkm_rmb = tri(*PRICE_TKM_TRI, size=N)           # RMB/(t·km)
transport_rate_usd_per_t = (dist_km * price_tkm_rmb) / usd_to_rmb  # USD per tonne moved

# Syngas value (USD/t) & biochar C stability
unit_syngas_value_usd = tri(8.5, 10.6, 12.7, size=N)  # USD/t-syngas
stable = tnorm(0.7508, 0.05, 0.70, 0.80, size=N)

# Annualize CAPEX (USD/t-dry)
def annualized_capex_general(inv, project_life, r, salvage_rate):
    SV = salvage_rate * inv
    total_pv = inv - SV/(1+r)**project_life
    crf = r*(1+r)**project_life / ((1+r)**project_life - 1)
    return total_pv * crf
capex_annualized_dry = annualized_capex_general(capex_initial_dry, project_life, r, sample_salvage_rate(N))

# ===== Containers (DRY-basis) =====
names = list(bio_params.keys())
m = len(names)

net_costs_per_dry = np.zeros((N, m))         # USD/t-dry
sequestration_per_dry = np.zeros((N, m))     # tCO2/t-dry

components_per_co2 = {
    '原料采购':   np.zeros((N, m)),
    '运维成本':   np.zeros((N, m)),
    '投资成本':   np.zeros((N, m)),
    '生物质运输': np.zeros((N, m)),
    '预处理':     np.zeros((N, m)),
    '生物炭运输': np.zeros((N, m)),
    '施用成本':   np.zeros((N, m)),
    '合成气收益': np.zeros((N, m)),  # negative cost
    '增产收益':   np.zeros((N, m)),  # negative cost
}

# Dynamic DRY weights (t-dry)
weight_mat_dry = np.zeros((N, m))

# ===== Monte Carlo =====
for j, name in enumerate(names):
    dry_fraction = get_dry_fraction(name)

    # Climate & dry-mass weight
    c_low, c_mode, c_high = CLIMATE_TRI_PARAMS[name]
    climate_factor = tri(c_low, c_mode, c_high, size=N)
    weight_mat_dry[:, j] = resource_wet_base[name] * climate_factor * dry_fraction  # t-dry

    # Purchase (USD/t-dry)
    price_dry_rmb = sample_purchase_price_B_style_rmb(bio_params[name]["price_rmb"], size=N)
    comp_purchase = price_dry_rmb / usd_to_rmb

    # Pretreatment & OPEX & CAPEX (USD/t-dry)
    comp_pretreat = sample_pret_dry(name, size=N)
    comp_opex     = opex_dry
    comp_capex    = capex_annualized_dry

    # Transport — biomass to plant (wet tariff → per t-dry)
    comp_trans_bm = transport_rate_usd_per_t / np.maximum(dry_fraction, 1e-12)  # USD/t-dry

    # Biochar formation & sequestration (per t-dry)
    p = bio_params[name]
    alpha = tnorm(p["alpha"],  p["alpha"]*0.05,  p["alpha"]*0.95,  p["alpha"]*1.05,  size=N)  # t-char/t-dry
    beta  = tnorm(p["beta"],   p["beta"]*0.05,   p["beta"]*0.95,   p["beta"]*1.05,   size=N)  # t-C/t-char
    progas= tnorm(p["progas"], p["progas"]*0.05, p["progas"]*0.95, p["progas"]*1.05, size=N)  # t-syngas/t-dry

    seq_dry = np.maximum(alpha * beta * stable * factor, 1e-6)  # tCO2/t-dry
    sequestration_per_dry[:, j] = seq_dry

    # Char-related (per t-dry)
    char_mass_per_dry = alpha  # t-char/t-dry

    # Char transport (assume same t·km tariff): per t-dry = rate_per_t × alpha
    comp_trans_char = transport_rate_usd_per_t * char_mass_per_dry

    # Application: USD/t-char × alpha
    apply_unit_cost_usd = tri(80.0/usd_to_rmb, 90.0/usd_to_rmb, 100.0/usd_to_rmb, size=N)
    comp_apply = apply_unit_cost_usd * char_mass_per_dry

    # Revenues (per t-dry)
    comp_syngas_rev = - progas * unit_syngas_value_usd
    land_area = np.where(app_rate[name] > 0, char_mass_per_dry / app_rate[name], 0.0)  # ha/t-dry
    yield_inc = land_area * Y0[name] * yield_pct[name]  # t-crop/t-dry
    comp_yield_rev = - (yield_inc * crop_price[name])

    # Net cost per t-dry (USD)
    total_cost_per_dry = (comp_purchase + comp_opex + comp_capex +
                          comp_trans_bm + comp_pretreat +
                          comp_trans_char + comp_apply)
    total_benefit_per_dry = - (comp_syngas_rev + comp_yield_rev)
    net_costs_per_dry[:, j] = total_cost_per_dry - total_benefit_per_dry

    # Record components as USD/tCO2 (DRY basis)
    with np.errstate(divide='ignore', invalid='ignore'):
        for k, arr in {
            '原料采购':   comp_purchase,
            '运维成本':   comp_opex,
            '投资成本':   comp_capex,
            '生物质运输': comp_trans_bm,
            '预处理':     comp_pretreat,
            '生物炭运输': comp_trans_char,
            '施用成本':   comp_apply,
            '合成气收益': comp_syngas_rev,
            '增产收益':   comp_yield_rev,
        }.items():
            val = arr / seq_dry
            val[~np.isfinite(val)] = 0.0
            components_per_co2[k][:, j] = val

# ===== National weighted LCOC (DRY weights) =====
sum_cost = np.nansum(net_costs_per_dry * weight_mat_dry, axis=1)       # USD
sum_co2  = np.nansum(sequestration_per_dry * weight_mat_dry, axis=1)   # tCO2
with np.errstate(divide='ignore', invalid='ignore'):
    national_lcoc = sum_cost / sum_co2
    national_lcoc[~np.isfinite(national_lcoc)] = 0.0

# ===== Outputs =====
# Change log
change_log = pd.DataFrame({
    '变更项': ['统一口径', '运输口径换算', '封存口径', '全国加权'],
    '说明': [
        '所有环节统一为每吨干生物质（t-dry）',
        '运价为湿吨·公里；成本/干吨 = 距离×运价÷干分率',
        'seq = α×β×stable×(44/12)（tCO2/干吨）',
        '权重 = 湿基资源×气候×干分率（动态干基质量）'
    ]
})

# Components mean (USD/tCO2) by feedstock
components_df = pd.DataFrame([
    {'原料': name, **{f'{k}(美元/tCO2)': np.nanmean(arr[:, j]) for k, arr in components_per_co2.items()}}
    for j, name in enumerate(names)
])

# Feedstock summary (DRY basis)
feedstock_rows = []
for j, name in enumerate(names):
    with np.errstate(divide='ignore', invalid='ignore'):
        lcoc_arr = net_costs_per_dry[:, j] / sequestration_per_dry[:, j]
        lcoc_arr[~np.isfinite(lcoc_arr)] = 0.0
    valid = lcoc_arr[lcoc_arr != 0]
    if valid.size > 0:
        mean_val = np.mean(valid); p25 = np.percentile(valid, 2.5); p975 = np.percentile(valid, 97.5)
        positive_ratio = (valid > 0).mean()*100
    else:
        mean_val = p25 = p975 = positive_ratio = 0.0
    feedstock_rows.append({
        '原料': name,
        '单位封存量均值(tCO2/干吨生物质)': np.mean(sequestration_per_dry[:, j]),
        '净成本均值(美元/干吨生物质)': np.mean(net_costs_per_dry[:, j]),
        '单位净成本均值(美元/tCO2)': mean_val,
        '净成本>0的比例(%)': positive_ratio,
        '2.5%分位(美元/tCO2)': p25,
        '97.5%分位(美元/tCO2)': p975
    })
feedstock_df = pd.DataFrame(feedstock_rows)

# National stats & distributions
valid_vals = national_lcoc[national_lcoc != 0]
if valid_vals.size > 2:
    hist_counts, bin_edges = np.histogram(valid_vals, bins=50, density=False)
    hist_df = pd.DataFrame({'Bin_下限(美元/tCO2)': bin_edges[:-1],
                            'Bin_上限(美元/tCO2)': bin_edges[1:], '频数': hist_counts})
    x_lin = np.linspace(valid_vals.min(), valid_vals.max(), 400)
    kde = gaussian_kde(valid_vals)
    kde_df = pd.DataFrame({'LCOC_美元每tCO2': x_lin, 'KDE密度': kde(x_lin)})
else:
    hist_df = pd.DataFrame(columns=['Bin_下限(美元/tCO2)', 'Bin_上限(美元/tCO2)', '频数'])
    kde_df = pd.DataFrame(columns=['LCOC_美元每tCO2', 'KDE密度'])

national_stats = (pd.DataFrame([{
    '均值(美元/tCO2)': np.mean(valid_vals) if valid_vals.size else 0,
    '中位数(美元/tCO2)': np.median(valid_vals) if valid_vals.size else 0,
    '5%分位(美元/tCO2)': np.percentile(valid_vals, 5) if valid_vals.size else 0,
    '95%分位(美元/tCO2)': np.percentile(valid_vals, 95) if valid_vals.size else 0,
    '正值比例(%)': (valid_vals > 0).mean()*100 if valid_vals.size else 0
}]))

totals_df = pd.DataFrame([{
    '全国年度总净成本均值(十亿美元)': np.mean(sum_cost)/1e9,
    '全国年度总封存量均值(百万吨CO2)': np.mean(sum_co2)/1e6,
    '净成本5%分位(十亿美元)': np.percentile(sum_cost, 5)/1e9,
    '净成本95%分位(十亿美元)': np.percentile(sum_cost, 95)/1e9,
    '封存量5%分位(百万吨CO2)': np.percentile(sum_co2, 5)/1e6,
    '封存量95%分位(百万吨CO2)': np.percentile(sum_co2, 95)/1e6
}])

lcoc_series_df = pd.DataFrame({'模拟序号': np.arange(1, N+1),
                               '全国加权单位成本(美元/tCO2)': national_lcoc})

# ===== Write Excel =====
outfile = 'Biochar_LCOC_DRY_unified.xlsx'
with pd.ExcelWriter(outfile, engine='xlsxwriter') as w:
    change_log.to_excel(w, sheet_name='变更说明', index=False)
    components_df.to_excel(w, sheet_name='各环节成本_美元每tCO2', index=False)
    feedstock_df.to_excel(w, sheet_name='各原料单位成本', index=False)
    national_stats.to_excel(w, sheet_name='全国总体统计_美元每tCO2', index=False)
    hist_df.to_excel(w, sheet_name='全国分布_直方图', index=False)
    kde_df.to_excel(w, sheet_name='全国分布_KDE', index=False)
    totals_df.to_excel(w, sheet_name='全国年度总指标', index=False)
    lcoc_series_df.to_excel(w, sheet_name='全国加权成本模拟', index=False)

print(f"✅ 完成：已生成单一 Excel -> {outfile}")
