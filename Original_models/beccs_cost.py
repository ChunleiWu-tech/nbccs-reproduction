# -*- coding: utf-8 -*-
"""
Code A — DRY-basis unified version.
Everything is expressed per tonne of dry biomass (t-dry), except transport tariff which is wet t·km
but converted to DRY-basis cost. National weighting uses dynamic DRY mass (wet resource × climate × dry_fraction).
All outputs go to ONE Excel file (no plotting).
"""

import numpy as np
import pandas as pd
from scipy.stats import truncnorm, gaussian_kde

# RNG
np.random.seed(42)

# ===== Constants & finance =====
N = 10000
factor = 3.67              # C → CO2
usd_to_rmb = 7.1428
efficiency_power = 0.30
MJ_to_kWh = 1 / 3.6
r = 0.08
n = 20

# ===== Moisture → dry fraction (fixed) =====
MC_AGR_PCT = 20.0   # agriculture
MC_FOR_PCT = 25.0   # forestry
def get_dry_fraction(name):
    return (100.0 - (MC_FOR_PCT if name == "林业残余" else MC_AGR_PCT)) / 100.0

# ===== Resources (WET) & climate (triangular) =====
resource_wet_base = {
    "稻谷":   0.7483e8,
    "小麦":   0.6434e8,
    "玉米":   1.4373e8,
    "其他秸秆": 0.7122e8,
    "林业残余": 1.1723e8,
}
CLIMATE_TRI_PARAMS = {
    "稻谷":   (0.91, 1.00, 1.056),
    "小麦":   (0.79, 1.00, 1.13 ),
    "玉米":   (0.71, 1.00, 1.41 ),
    "其他秸秆": (0.85, 1.00, 1.15 ),
    "林业残余": (1.00, 1.11, 2.92 ),
}

# ===== Transport (tariff on WET t·km, converted to DRY-basis) =====
DIST_TRI      = (20.0, 30.0, 40.0)  # km
PRICE_TKM_TRI = (0.8, 1.0, 1.2)     # RMB/(t·km)

# ===== CAPEX & OPEX (treated as DRY-basis intensities) =====
residual_rate_arr = np.random.triangular(0.10, 0.15, 0.20, N)  # salvage rate (for both plant & ccs)

orig_capex = {
    "稻谷": {"plant": 1547.03, "ccs": 825.66},
    "小麦": {"plant": 1610.61, "ccs": 859.59},
    "玉米": {"plant": 1589.41, "ccs": 848.28},
    "其他秸秆": {"plant": 1568.22, "ccs": 836.97},
    "林业残余": {"plant": 1960.28, "ccs": 1046.21},
}
ccs_opex_base = {
    "稻谷": 338.76, "小麦": 341.10, "玉米": 340.28, "其他秸秆": 339.96, "林业残余": 366.15
}

materials = {
    # price_center: RMB/t-dry; opex: RMB/t-dry; heat: MJ/t-dry; carbon: fraction on DRY
    "稻谷": {"price_center": 250, "carbon": (0.45, 0.015, 0.42, 0.48), "heat": 14600, "opex": 170.17},
    "小麦": {"price_center": 230, "carbon": (0.45, 0.015, 0.42, 0.48), "heat": 15200, "opex": 177.17},
    "玉米": {"price_center": 240, "carbon": (0.45, 0.015, 0.42, 0.48), "heat": 15000, "opex": 174.84},
    "其他秸秆": {"price_center": 240, "carbon": (0.45, 0.015, 0.42, 0.48), "heat": 14800, "opex": 172.50},
    "林业残余": {"price_center": 300, "carbon": (0.47, 0.015, 0.44, 0.50), "heat": 18500, "opex": 215.63}
}

names = list(materials.keys())
num_species = len(names)

# ===== Helpers =====
def annualize(orig, rate, years, resid):
    crf = rate * (1 + rate)**years / ((1 + rate)**years - 1)
    pv_res = orig * resid / (1 + rate)**years
    return (orig - pv_res) * crf

def sample_tr(mean, sd_pct, bound_pct):
    std = mean * sd_pct
    low, high = mean * (1 - bound_pct), mean * (1 + bound_pct)
    a, b = (low - mean)/std, (high - mean)/std
    return truncnorm.rvs(a, b, loc=mean, scale=std, size=N)

def sample_tri(low, mode, high, size=N):
    return np.random.triangular(low, mode, high, size=size)

def sample_purchase_price_B_style(center, size=N):
    low, high, sd = center - 50.0, center + 50.0, 50.0
    a, b = (low-center)/sd, (high-center)/sd
    return truncnorm.rvs(a, b, loc=center, scale=sd, size=size)  # RMB/t-dry

def sample_cr(mu=0.9, sd=0.025, low=0.85, high=0.95, size=N):
    a, b = (low - mu) / sd, (high - mu) / sd
    return truncnorm.rvs(a, b, loc=mu, scale=sd, size=N)

# Annualized CAPEX (RMB/t-dry)
annualized_capex = {}
for name, caps in orig_capex.items():
    p_init = sample_tr(caps["plant"], 0.15, 0.30)  # RMB/t-dry
    c_init = sample_tr(caps["ccs"],   0.15, 0.30)  # RMB/t-dry
    annualized_capex[name] = {
        "plant": annualize(p_init, r, n, residual_rate_arr),  # RMB/t-dry·yr
        "ccs":   annualize(c_init, r, n, residual_rate_arr)   # RMB/t-dry·yr
    }

# ===== Containers (all DRY-basis per-ton arrays) =====
seq = np.zeros((N, num_species))      # tCO2 / t-dry
net_rmb = np.zeros((N, num_species))  # RMB   / t-dry

purchase_arrs = {}
trans_bio_arrs = {}
pret_arrs = {}
opex_pl_arrs = {}
pplant_arrs = {}
pccs_arrs = {}
ccs_stream_arrs = {}
rev_arrs = {}

# Dynamic DRY weights for national aggregation (tons-dry)
weight_mat = np.zeros((N, num_species))

# CO2 transport & storage (RMB/tCO2)
trans_co2 = np.random.triangular(5, 10, 15, N) * usd_to_rmb
stor_co2  = np.random.triangular(10, 15, 20, N) * usd_to_rmb

# Pretreatment (RMB/t-dry) — treat as DRY-basis intensities
ag_low, ag_hi = 12.2 * usd_to_rmb, 18.4 * usd_to_rmb
fr_low, fr_hi = 12.4 * usd_to_rmb, 15.2 * usd_to_rmb
def sample_pret_dry(name):
    if name == "林业残余":
        return np.random.triangular(fr_low, (fr_low + fr_hi) / 2, fr_hi, size=N)
    else:
        return np.random.triangular(ag_low, (ag_low + ag_hi) / 2, ag_hi, size=N)

# ===== Monte Carlo =====
for i, name in enumerate(names):
    m = materials[name]

    # Climate factor
    c_low, c_mode, c_high = CLIMATE_TRI_PARAMS[name]
    climate_factor = sample_tri(c_low, c_mode, c_high, size=N)

    # Dry fraction (scalar per species)
    dry_fraction = get_dry_fraction(name)

    # Dynamic DRY weight = WET resource × climate × dry_fraction
    weight_mat[:, i] = resource_wet_base[name] * climate_factor * dry_fraction  # t-dry

    # Purchase (RMB/t-dry)
    price_dry = sample_purchase_price_B_style(m["price_center"], size=N)

    # Transport (WET tariff to DRY-basis): RMB/t-dry
    dist_km   = sample_tri(*DIST_TRI, size=N)
    price_tkm = sample_tri(*PRICE_TKM_TRI, size=N)         # RMB/(t-wet·km)
    trans_bio = dist_km * price_tkm / max(dry_fraction, 1e-12)   # RMB/t-dry

    # Other DRY-basis items
    pt       = sample_pret_dry(name)                                        # RMB/t-dry
    opex_pl  = sample_tri(m['opex'] * 0.8, m['opex'], m['opex'] * 1.2, size=N)  # RMB/t-dry
    pplant   = annualized_capex[name]["plant"]                               # RMB/t-dry
    pccs     = annualized_capex[name]["ccs"]                                 # RMB/t-dry
    ccs_opex = sample_tri(ccs_opex_base[name] * 0.8, ccs_opex_base[name], ccs_opex_base[name] * 1.2, size=N)  # RMB/tCO2
    cap_rate = sample_cr(size=N)

    # Carbon fraction (on DRY)
    c_mu, c_sd, c_low_c, c_high_c = m['carbon']
    c_rate = truncnorm.rvs((c_low_c - c_mu) / c_sd, (c_high_c - c_mu) / c_sd, loc=c_mu, scale=c_sd, size=N)

    # Electricity revenue (RMB/t-dry) — heat is assumed DRY LHV
    elec_price = sample_tri(0.3, 0.4, 0.5, size=N)         # RMB/kWh
    rev = m['heat'] * efficiency_power * MJ_to_kWh * elec_price  # RMB/t-dry

    # CO2 captured per t-dry
    seq[:, i] = np.maximum(c_rate * cap_rate * factor, 1e-6)  # tCO2/t-dry

    # Plant-side cost (RMB/t-dry)
    total_plant = price_dry + trans_bio + pt + opex_pl + pplant

    # CCS stream cost (RMB/t-dry)
    ccs_stream = (ccs_opex + trans_co2 + stor_co2) * seq[:, i]  # RMB/t-dry

    # Total CCS (RMB/t-dry)
    total_ccs = pccs + ccs_stream

    # Net cost (RMB/t-dry)
    net_rmb[:, i] = total_plant + total_ccs - rev

    # Record components (RMB/t-dry)
    purchase_arrs[name]   = price_dry
    trans_bio_arrs[name]  = trans_bio
    pret_arrs[name]       = pt
    opex_pl_arrs[name]    = opex_pl
    pplant_arrs[name]     = pplant
    pccs_arrs[name]       = pccs
    ccs_stream_arrs[name] = ccs_stream
    rev_arrs[name]        = rev

# ===== National weighted LCOC (DRY-basis weights) =====
weighted_seq  = seq * weight_mat          # tCO2
weighted_cost = net_rmb * weight_mat      # RMB

sum_seq = np.nansum(weighted_seq, axis=1)
sum_cost_rmb = np.nansum(weighted_cost, axis=1)

national_rmb = sum_cost_rmb / np.maximum(sum_seq, 1e-12)
national_usd = national_rmb / usd_to_rmb

# ===== Stats & Excel outputs =====
vals = national_usd[np.isfinite(national_usd)]
if vals.size > 2:
    hist_counts, hist_bins = np.histogram(vals, bins=50)
    x_kde = np.linspace(np.nanmin(vals), np.nanmax(vals), 400)
    kde = gaussian_kde(vals)
    y_kde = kde(x_kde)
else:
    hist_counts, hist_bins = np.array([vals.size]), np.array([np.nan, np.nan])
    x_kde = np.array([np.nan])
    y_kde = np.array([np.nan])

hist_df = pd.DataFrame({
    'Bin_Left':  hist_bins[:-1] if hist_bins.size > 1 else [],
    'Bin_Right': hist_bins[1:]  if hist_bins.size > 1 else [],
    'Frequency': hist_counts    if hist_counts.size > 0 else []
})
kde_df = pd.DataFrame({'LCOC_USD': x_kde, 'KDE_Density': y_kde})

overall_df = pd.DataFrame([{
    '指标': '全国加权 LCOC (USD/吨CO2)',
    '均值': np.nanmean(national_usd),
    'CI2.5%': np.nanpercentile(national_usd, 2.5),
    'CI97.5%': np.nanpercentile(national_usd, 97.5)
}])

# Stages (USD/tCO2) — all components are RMB/t-dry; divide by seq (tCO2/t-dry)
stage_records = []
for i, name in enumerate(names):
    seq_i = np.maximum(seq[:, i], 1e-12)
    stage_records.append({
        '原料': name,
        '采购成本_USD每吨CO2':        np.nanmean((purchase_arrs[name]   / seq_i) / usd_to_rmb),
        '生物质运输_USD每吨CO2':       np.nanmean((trans_bio_arrs[name]  / seq_i) / usd_to_rmb),
        '预处理成本_USD每吨CO2':       np.nanmean((pret_arrs[name]       / seq_i) / usd_to_rmb),
        '电厂OPEX_USD每吨CO2':        np.nanmean((opex_pl_arrs[name]    / seq_i) / usd_to_rmb),
        '厂房CAPEX_USD每吨CO2':       np.nanmean((pplant_arrs[name]     / seq_i) / usd_to_rmb),
        'CCS_CAPEX_USD每吨CO2':       np.nanmean((pccs_arrs[name]       / seq_i) / usd_to_rmb),
        'CCS运储OPEX_USD每吨CO2':     np.nanmean((ccs_stream_arrs[name] / seq_i) / usd_to_rmb),
        '发电收益_USD每吨CO2(负)':     -np.nanmean((rev_arrs[name]       / seq_i) / usd_to_rmb),
    })
stage_df = pd.DataFrame(stage_records)

# Simulation series (USD/tCO2)
weighted_cost_results = pd.DataFrame({
    '模拟序号': np.arange(1, N + 1),
    '全国加权单位成本_USD每吨CO2': national_usd
})

# Simple species mean (USD/tCO2), non-weighted
unit_costs_usd_species = []
for i in range(num_species):
    unit_cost_i = (net_rmb[:, i] / np.maximum(seq[:, i], 1e-12)) / usd_to_rmb
    unit_costs_usd_species.append(np.nanmean(unit_cost_i))
species_df = pd.DataFrame({
    '原料平均单位成本_USD每吨CO2': unit_costs_usd_species
}, index=names)

# Summary tables
national_df = pd.DataFrame({
    '全国加权单位成本均值_USD每吨CO2': [np.nanmean(national_usd)],
    '标准差': [np.nanstd(national_usd)],
    '5%分位': [np.nanpercentile(national_usd, 5)],
    '50%分位': [np.nanpercentile(national_usd, 50)],
    '95%分位': [np.nanpercentile(national_usd, 95)],
})
national_total_df = pd.DataFrame({
    '全国年度总成本均值_USD': [np.nanmean(sum_cost_rmb / usd_to_rmb)],
    '标准差': [np.nanstd(sum_cost_rmb / usd_to_rmb)],
    '5%分位': [np.nanpercentile(sum_cost_rmb / usd_to_rmb, 5)],
    '50%分位': [np.nanpercentile(sum_cost_rmb / usd_to_rmb, 50)],
    '95%分位': [np.nanpercentile(sum_cost_rmb / usd_to_rmb, 95)],
})

# Change log
change_log = pd.DataFrame({
    '变更项': ['统一口径', '运输口径换算', 'CO2产出口径', '全国加权权重'],
    '说明': [
        '所有环节改为每吨干生物质（t-dry）口径（采购/预处理/OPEX/CAPEX/收益/CCS）',
        '运价为湿吨·公里 → 成本/干吨 = 距离×运价÷干分率',
        'seq = 碳含量×捕集率×3.67（tCO2/干吨），与成本同为干基',
        '权重 = 湿基资源×气候×干分率（动态干基质量）'
    ]
})

# ===== Write Excel =====
outfile = 'NBCCS_CodeA_DRY_unified.xlsx'
with pd.ExcelWriter(outfile, engine='xlsxwriter') as w:
    change_log.to_excel(w, sheet_name='变更说明', index=False)
    # hist + KDE
    sheet_hist = '直方图与KDE数据'
    hist_df.to_excel(w, sheet_name=sheet_hist, index=False)
    startrow = len(hist_df) + 2 if len(hist_df) > 0 else 0
    kde_df.to_excel(w, sheet_name=sheet_hist, index=False, startrow=startrow)
    # summaries
    overall_df.to_excel(w, sheet_name='全国LCOC统计_USD', index=False)
    stage_df.to_excel(w, sheet_name='环节成本_各原料_USD每吨CO2', index=False)
    weighted_cost_results.to_excel(w, sheet_name='全国加权成本模拟_USD每吨CO2', index=False)
    species_df.to_excel(w, sheet_name='平均单位成本_各原料_USD每吨CO2')
    national_df.to_excel(w, sheet_name='全国加权单位成本_USD每吨CO2', index=False)
    national_total_df.to_excel(w, sheet_name='全国年度总成本_美元', index=False)

print(f'✅ 完成：Excel 已保存 -> {outfile}')
