import numpy as np
import pandas as pd
from scipy.stats import truncnorm, gaussian_kde

# ==== 全局与MC设置 ====
EXCHANGE_RATE = 7.1428   # RMB/USD
N = 10000
np.random.seed(42)

# ==== 常量 ====
plant_MW = 600
coal_LHV = 23.0        # MJ/kg（≈5,500 kcal/kg NAR）
CO2_per_C = 44.0/12.0  # 3.666...

# ==== 工具函数 ====
def truncnorm_rvs(mu, std, low, high, size=N):
    a, b = (low - mu) / std, (high - mu) / std
    return truncnorm.rvs(a, b, loc=mu, scale=std, size=size)

def calculate_ci(data, confidence=0.95):
    mean = np.mean(data); std = np.std(data, ddof=1)
    n = len(data); se = std / np.sqrt(n)
    h = 1.96 * se
    return mean - h, mean + h

def calculate_distribution(data, bins=50):
    hist, bin_edges = np.histogram(data, bins=bins)
    mids = (bin_edges[:-1] + bin_edges[1:]) / 2
    kde  = gaussian_kde(data)
    kde_values = kde(mids)
    return pd.DataFrame({
        '区间起点': bin_edges[:-1],
        '区间终点': bin_edges[1:],
        '区间中点': mids,
        '频数': hist,
        '频率(%)': hist / len(data) * 100,
        'KDE值': kde_values
    })

def summarize_series(x, name):
    mean = np.mean(x); median = np.median(x); std = np.std(x, ddof=1)
    p5, p95 = np.percentile(x, [5, 95]); lo, hi = calculate_ci(x)
    return {
        '名称': name,
        '均值': mean,
        '标准差': std,
        '5%分位': p5,
        '50%分位': median,
        '95%分位': p95,
        '95%CI下限': lo,
        '95%CI上限': hi
    }

# Excel 工作表名清洗器（防止 '[]:*?/\' 等非法字符 + >31 字符 + 重名）
def make_sheet_namer():
    used = set()
    def ws(name: str) -> str:
        cleaned = ''.join('_' if c in '[]:*?/\\' else c for c in name)
        cleaned = cleaned.strip("'")
        cleaned = cleaned[:31] if len(cleaned) > 31 else cleaned
        base = cleaned or 'Sheet'
        i = 2
        while cleaned in used or cleaned == '':
            suffix = f' ({i})'
            cleaned = (base[:31 - len(suffix)]) + suffix
            i += 1
        used.add(cleaned)
        return cleaned
    return ws

# ==== 捕集效率（截断正态） ====
def sample_capture_rate(mu=0.90, std=0.025, low=0.85, high=0.95, size=N):
    a, b = (low - mu) / std, (high - mu) / std
    return truncnorm.rvs(a, b, loc=mu, scale=std, size=size)

# ==== 机组与排放基础（分布） ====
# 1) 发电净效率（LHV）：600MW 超临界的合理区间
eta_th = truncnorm_rvs(mu=0.42, std=0.015, low=0.38, high=0.45, size=N)

# 2) 年运行小时（利用小时）
annual_h = np.random.triangular(left=4000, mode=4500, right=5500, size=N)

# 3) 含碳率（质量分数）：依据 IPCC 单位热值含碳量换算区间
C_frac = np.random.triangular(left=0.56, mode=0.593, right=0.63, size=N)

# ==== 基准排放量与排放强度 ====
E_MWh = plant_MW * annual_h                     # 年发电量 (MWh)
E_MJ  = E_MWh * 3600.0                          # 年发电量 (MJ)
coal_kg_year = E_MJ / (coal_LHV * eta_th)       # 年耗煤量 (kg)
C_kg_year    = coal_kg_year * C_frac            # 年元素碳 (kg)
CO2_total    = (C_kg_year * CO2_per_C) / 1000.0 # 年CO2 (t/y)

I_gross_t_MWh = CO2_total / E_MWh               # 基准强度 tCO2/MWh
I_gross_g_kWh = I_gross_t_MWh * 1000.0          # gCO2/kWh

# ==== 捕集后残余强度（不含能耗回灌） ====
capture_eff = sample_capture_rate(size=N)
annual_CO2_captured = CO2_total * capture_eff
I_postcap_no_penalty = (CO2_total * (1.0 - capture_eff)) / E_MWh

# ==== CAPEX 与年金化 ====
capex_per_kw  = np.random.triangular(3000, 4000, 5000, size=N)
capex_total   = capex_per_kw * (plant_MW * 1000.0)
salvage_rate  = np.random.triangular(0.10, 0.15, 0.20, size=N)
r, n          = 0.08, 20
CRF = r * (1 + r)**n / ((1 + r)**n - 1)
discount_factor = (1 + r)**n
annualized_capex = (capex_total - capex_total * salvage_rate / discount_factor) * CRF
capex_cost_per_t = annualized_capex / annual_CO2_captured

# ==== 固定 O&M ====
om_rate = 0.065
annual_om = capex_total * om_rate
om_cost_per_t = annual_om / annual_CO2_captured

# ==== 吸收剂成本（6–8 USD/tCO2） ====
solvent_cost_usd = np.random.triangular(6.0, 7.0, 8.0, size=N)   # USD/tCO2
solvent_cost_rmb = solvent_cost_usd * EXCHANGE_RATE              # RMB/tCO2

# ==== 煤价（600–1400 RMB/t） ====
coal_price_per_t  = np.random.triangular(600, 1000, 1400, size=N)
coal_price_per_kg = coal_price_per_t / 1000.0

# ==== 捕集能耗（电力机会成本：internal fuel 口径） ====
elec_consumption = np.random.triangular(200, 250, 300, size=N)   # kWh/tCO2
coal_kg_per_kWh  = 3.6 / (eta_th * coal_LHV)                     # kg/kWh（随 η 抽样）
internal_elec_price = coal_price_per_kg * coal_kg_per_kWh        # RMB/kWh
elec_cost_per_t  = elec_consumption * internal_elec_price        # RMB/tCO2

# ==== 蒸汽成本（由额外煤提供） ====
steam_energy_MJ_per_t = np.random.triangular(2600, 3150, 3500, size=N)
boiler_eff = 0.90
coal_needed_for_steam_kg = steam_energy_MJ_per_t / (coal_LHV * boiler_eff)
steam_cost_per_t = coal_needed_for_steam_kg * coal_price_per_kg  # RMB/tCO2

# ==== 运输与封存（USD/t → RMB/t） ====
transport_cost_per_t = np.random.triangular(5, 10, 15, size=N)  * EXCHANGE_RATE
storage_cost_per_t   = np.random.triangular(10, 15, 20, size=N) * EXCHANGE_RATE

# ==== 总成本（per tCO2 captured） ====
total_cost_per_t = (
    capex_cost_per_t + om_cost_per_t + solvent_cost_rmb +
    elec_cost_per_t + steam_cost_per_t +
    transport_cost_per_t + storage_cost_per_t
)

# ==== 成本表（RMB→USD） ====
columns = ['CAPEX年化','O&M','吸收剂','电力机会成本','蒸汽','运输','封存','总成本']
cost_data = np.vstack([
    capex_cost_per_t, om_cost_per_t, solvent_cost_rmb,
    elec_cost_per_t, steam_cost_per_t,
    transport_cost_per_t, storage_cost_per_t, total_cost_per_t
]).T
df_costs_rmb = pd.DataFrame(cost_data, columns=columns)
df_costs_usd = df_costs_rmb / EXCHANGE_RATE

# ==== 成本统计摘要 ====
summary_rows = [summarize_series(df_costs_usd[col].values, col + ' (美元/吨)') for col in columns]
df_summary_usd = pd.DataFrame(summary_rows)

# ==== 排放强度统计与原始 ====
df_emission_raw = pd.DataFrame({
    '年发电量(MWh)': E_MWh,
    '年CO2排放量(t/年)': CO2_total,
    '基准强度(tCO2/MWh)': I_gross_t_MWh,
    '基准强度(gCO2/kWh)': I_gross_g_kWh,
    '捕集率': capture_eff,
    '捕集后强度(tCO2/MWh,不含能耗回灌)': I_postcap_no_penalty
})

emission_summary = [
    summarize_series(I_gross_t_MWh, '基准强度 (tCO2/MWh)'),
    summarize_series(I_gross_g_kWh, '基准强度 (gCO2/kWh)'),
    summarize_series(I_postcap_no_penalty, '捕集后强度 (tCO2/MWh,不含能耗回灌)')
]
df_emission_summary = pd.DataFrame(emission_summary)

# （可选）强度分布（基准强度，t/MWh）
emission_dist_t = calculate_distribution(I_gross_t_MWh, bins=50)

# ==== 导出 Excel ====
excel_file = "碳捕集成本分析报告_含排放强度_美元.xlsx"
ws = make_sheet_namer()  # 工作表名安全函数

with pd.ExcelWriter(excel_file) as writer:
    # 成本页
    df_summary_usd.to_excel(writer, sheet_name=ws('成本统计摘要'), index=False)
    df_costs_usd.to_excel(writer, sheet_name=ws('原始数据'), index=False)

    total_cost_dist_usd = calculate_distribution(df_costs_usd['总成本'])
    total_cost_dist_usd.to_excel(writer, sheet_name=ws('总成本分布'), index=False)

    total_summary = df_summary_usd[df_summary_usd['名称'].str.contains('总成本')]
    total_summary.to_excel(
        writer,
        sheet_name=ws('总成本分布_统计'),
        startrow=0,
        startcol=len(total_cost_dist_usd.columns)+2,
        index=False
    )

    for cost_item in columns[:-1]:
        item_data = df_costs_usd[cost_item]
        item_dist = calculate_distribution(item_data, bins=30)
        item_dist.to_excel(writer, sheet_name=ws(f'{cost_item}分布'), index=False)
        item_summary = df_summary_usd[df_summary_usd['名称'].str.contains(cost_item)]
        item_summary.to_excel(
            writer,
            sheet_name=ws(f'{cost_item}分布_统计'),
            startrow=0,
            startcol=len(item_dist.columns)+2,
            index=False
        )

    # 排放强度页（避免 “/”）
    df_emission_summary.to_excel(writer, sheet_name=ws('排放强度统计'), index=False)
    df_emission_raw.to_excel(writer, sheet_name=ws('排放强度原始'), index=False)
    emission_dist_t.to_excel(writer, sheet_name=ws('排放强度分布_t_MWh'), index=False)

# ==== 打印关键结果 ====
def p(v): return f"{v:.1f}"

total_cost_mean_usd = np.mean(df_costs_usd['总成本'])
total_cost_std_usd  = np.std(df_costs_usd['总成本'], ddof=1)
ci_low, ci_high     = calculate_ci(df_costs_usd['总成本'])

print(f"报告已生成: {excel_file}")
print("="*80)
print("总成本统计摘要 (美元):")
print(f"均值: {total_cost_mean_usd:.1f} 美元/吨")
print(f"标准差: {total_cost_std_usd:.1f} 美元/吨")
print(f"95%置信区间: [{ci_low:.1f}, {ci_high:.1f}] 美元/吨")
print(f"5%分位: {np.percentile(df_costs_usd['总成本'], 5):.1f} 美元/吨")
print(f"95%分位: {np.percentile(df_costs_usd['总成本'], 95):.1f} 美元/吨")

print("-"*80)
print("排放强度（tCO2/MWh）基准：")
print(f"均值: {np.mean(I_gross_t_MWh):.3f}，5%分位: {np.percentile(I_gross_t_MWh,5):.3f}，"
      f"中位数: {np.median(I_gross_t_MWh):.3f}，95%分位: {np.percentile(I_gross_t_MWh,95):.3f}")
print("捕集后残余强度（不含能耗回灌，tCO2/MWh）：")
print(f"均值: {np.mean(I_postcap_no_penalty):.3f}，5%分位: {np.percentile(I_postcap_no_penalty,5):.3f}，"
      f"中位数: {np.median(I_postcap_no_penalty):.3f}，95%分位: {np.percentile(I_postcap_no_penalty,95):.3f}")
