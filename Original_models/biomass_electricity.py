import numpy as np
import pandas as pd
from scipy.stats import truncnorm
import matplotlib.pyplot as plt
import os

# ===== 基础参数 =====
N = 10000  # 模拟次数
usd_to_rmb = 7.1428  # 美元兑人民币汇率
MJ_to_kWh = 1 / 3.6  # 兆焦耳转千瓦时转换系数
r = 0.08  # 折现率
n = 20  # 项目年限

# ===== 根据文献数据重新设定的参数 =====
# 年运行小时数：基于文献中的6294小时，设定为5500-7000小时
annual_operating_hours_min = 5500
annual_operating_hours_max = 7000

# 每kW投资成本：基于文献数据重新估算
capex_min = 8000
capex_max = 10000

# ===== 基于文献的运营成本参数 =====
# 修改为810元/kW，在700-900元/kW之间做分布
fixed_opex_min = 700  # 元/kW/年
fixed_opex_max = 1100  # 元/kW/年
fixed_opex_most_likely = 900  # 元/kW/年

# ===== 技术参数 =====
efficiency_params = (0.25, 0.275, 0.30)
residual_rate_params = (0.10, 0.15, 0.20)

# ===== 资源权重参数 =====
weight_params = {
    "稻谷": 0.7483 * 0.8,
    "小麦": 0.6434 * 0.8,
    "玉米": 1.4373 * 0.8,
    "其他秸秆": 0.7122 * 0.8,
    "林业残余": 1.1723 * 0.75
}

# ===== 原料特性参数 =====
material_params = {
    "稻谷": {
        "price": 250,  # 原料价格 (元/吨)
        "heat": 14600,  # 热值 (千焦/千克，干基低位发热量)
    },
    "小麦": {
        "price": 230,
        "heat": 15200,
    },
    "玉米": {
        "price": 240,
        "heat": 15000,
    },
    "其他秸秆": {
        "price": 240,
        "heat": 14800,
    },
    "林业残余": {
        "price": 300,
        "heat": 18500,
    }
}

# 原料价格波动参数
price_std = 50
price_bound = 1

# ===== 运输成本参数 =====
transport_params = (20, 30, 40)
transport_rate = 1.0

# ===== 预处理成本参数 =====
ag_pretreatment_usd = (12.2, (12.2 + 18.4) / 2, 18.4)
fr_pretreatment_usd = (12.4, (12.4 + 15.2) / 2, 15.2)

ag_pretreatment_rmb = (12.2 * usd_to_rmb, (12.2 + 18.4) / 2 * usd_to_rmb, 18.4 * usd_to_rmb)
fr_pretreatment_rmb = (12.4 * usd_to_rmb, (12.4 + 15.2) / 2 * usd_to_rmb, 15.2 * usd_to_rmb)

# ===== 随机数种子 =====
random_seed = 42
output_filename = 'biopower_LCOE_fixed_opex_810.xlsx'

# ===== 代码实现 =====
plt.switch_backend('Agg')
np.random.seed(random_seed)

# 生成随机变量
# 年运行小时数：基于文献中的6294小时
annual_operating_hours = np.random.triangular(
    annual_operating_hours_min,
    6294,  # 文献中的实际值
    annual_operating_hours_max,
    N
)

# 每kW投资成本
capex_per_kw = np.random.uniform(capex_min, capex_max, N)

# 固定运营成本：基于810元/kW，在700-900之间做三角分布
fixed_opex_per_kw = np.random.triangular(
    fixed_opex_min,
    fixed_opex_most_likely,
    fixed_opex_max,
    N
)

# 发电效率和残值率
efficiency_elec = np.random.triangular(efficiency_params[0], efficiency_params[1], efficiency_params[2], size=N)
residual_rate_arr = np.random.triangular(residual_rate_params[0], residual_rate_params[1], residual_rate_params[2], N)

names = list(material_params.keys())
weight_array = np.array([weight_params[name] for name in names])


# 年化函数
def annualize(orig, rate, years, resid):
    crf = rate * (1 + rate) ** years / ((1 + rate) ** years - 1)
    pv_res = orig * resid / (1 + rate) ** years
    return (orig - pv_res) * crf


# 预处理成本采样函数
def sample_pret(name):
    if name == "林业残余":
        return np.random.triangular(fr_pretreatment_rmb[0], fr_pretreatment_rmb[1], fr_pretreatment_rmb[2], size=N)
    else:
        return np.random.triangular(ag_pretreatment_rmb[0], ag_pretreatment_rmb[1], ag_pretreatment_rmb[2], size=N)


# ===== 容器 =====
power_per_ton = np.zeros((N, len(names)))  # kWh/吨生物质
annual_capex_per_kw = np.zeros(N)  # 每千瓦年化投资 元/kW/年
annual_fuel_opex_per_kw = np.zeros((N, len(names)))  # 每千瓦年燃料相关OPEX 元/kW/年
annual_total_opex_per_kw = np.zeros((N, len(names)))  # 每千瓦年总OPEX 元/kW/年
annual_power_per_kw = np.zeros(N)  # 每千瓦年发电量 kWh/kW/年

# 分解项存储
price_arrs, trans_bio_arrs, pret_arrs = {}, {}, {}

# ===== 蒙特卡洛主循环 =====
# 计算与原料无关的部分
annual_capex_per_kw = annualize(capex_per_kw, r, n, residual_rate_arr)
annual_power_per_kw = annual_operating_hours  # 1kW运行1小时 = 1kWh

# 计算与原料相关的部分
for i, name in enumerate(names):
    m = material_params[name]

    # 原料价格
    price = truncnorm.rvs(-price_bound, price_bound, loc=m["price"], scale=price_std, size=N)

    # 生物质运输
    transport_dist_km = np.random.triangular(transport_params[0], transport_params[1], transport_params[2], N)
    trans_bio = transport_dist_km * transport_rate

    # 预处理成本
    pt = sample_pret(name)

    # 每吨生物质发电量（kWh/t）
    power_per_ton[:, i] = m['heat'] * efficiency_elec * MJ_to_kWh

    # 计算每千瓦年燃料相关OPEX
    biomass_consumption_per_kw_year = annual_power_per_kw / power_per_ton[:, i]
    annual_fuel_opex_per_kw[:, i] = (price + trans_bio + pt) * biomass_consumption_per_kw_year

    # 总每千瓦年OPEX = 固定OPEX + 燃料相关OPEX
    annual_total_opex_per_kw[:, i] = fixed_opex_per_kw + annual_fuel_opex_per_kw[:, i]

    # 存储分解项
    price_arrs[name] = price
    trans_bio_arrs[name] = trans_bio
    pret_arrs[name] = pt

# ===== 计算度电成本 =====
annual_total_cost_per_kw = np.zeros((N, len(names)))
cost_per_kwh_rmb = np.zeros((N, len(names)))

for i in range(len(names)):
    annual_total_cost_per_kw[:, i] = annual_capex_per_kw + annual_total_opex_per_kw[:, i]
    cost_per_kwh_rmb[:, i] = annual_total_cost_per_kw[:, i] / annual_power_per_kw

# ===== 全国加权计算 =====
weighted_cost_per_kwh = np.average(cost_per_kwh_rmb, axis=1, weights=weight_array)
weighted_cost_per_kwh_usd = weighted_cost_per_kwh / usd_to_rmb

weighted_capex_per_kw = capex_per_kw
weighted_annual_opex_per_kw = np.average(annual_total_opex_per_kw, axis=1, weights=weight_array)
weighted_annual_power_per_kw = annual_power_per_kw

# ===== 输出结果 =====
with pd.ExcelWriter(output_filename) as writer:
    # 1) 模拟结果
    simulation_data = []
    for sim_idx in range(min(N, 1000)):
        row = {
            '模拟序号': sim_idx + 1,
            '发电效率': efficiency_elec[sim_idx],
            '年运行小时数': annual_operating_hours[sim_idx],
            '建设投资_元_kW': weighted_capex_per_kw[sim_idx],
            '固定运营成本_元_kW_年': fixed_opex_per_kw[sim_idx],
            '全国加权度电成本_RMB_kWh': weighted_cost_per_kwh[sim_idx],
            '全国加权度电成本_USD_kWh': weighted_cost_per_kwh_usd[sim_idx],
            '加权平均年总OPEX_元_kW_年': weighted_annual_opex_per_kw[sim_idx],
            '加权平均年发电量_kWh_kW_年': weighted_annual_power_per_kw[sim_idx],
            '固定OPEX占比': fixed_opex_per_kw[sim_idx] / weighted_annual_opex_per_kw[sim_idx] if
            weighted_annual_opex_per_kw[sim_idx] > 0 else 0
        }

        for i, name in enumerate(names):
            row[f'{name}_度电成本_USD_kWh'] = cost_per_kwh_rmb[sim_idx, i] / usd_to_rmb

        simulation_data.append(row)

    simulation_df = pd.DataFrame(simulation_data)
    simulation_df.to_excel(writer, sheet_name='模拟结果', index=False)

    # 2) 统计摘要
    summary_data = []

    national_stats = {
        '指标': '全国加权度电成本(USD/kWh)',
        '平均值': np.mean(weighted_cost_per_kwh_usd),
        '标准差': np.std(weighted_cost_per_kwh_usd),
        '最小值': np.min(weighted_cost_per_kwh_usd),
        '5%分位数': np.percentile(weighted_cost_per_kwh_usd, 5),
        '25%分位数': np.percentile(weighted_cost_per_kwh_usd, 25),
        '中位数': np.percentile(weighted_cost_per_kwh_usd, 50),
        '75%分位数': np.percentile(weighted_cost_per_kwh_usd, 75),
        '95%分位数': np.percentile(weighted_cost_per_kwh_usd, 95),
        '最大值': np.max(weighted_cost_per_kwh_usd)
    }
    summary_data.append(national_stats)

    capex_stats = {
        '指标': '建设投资(元/kW)',
        '平均值': np.mean(weighted_capex_per_kw),
        '标准差': np.std(weighted_capex_per_kw),
        '最小值': np.min(weighted_capex_per_kw),
        '5%分位数': np.percentile(weighted_capex_per_kw, 5),
        '25%分位数': np.percentile(weighted_capex_per_kw, 25),
        '中位数': np.percentile(weighted_capex_per_kw, 50),
        '75%分位数': np.percentile(weighted_capex_per_kw, 75),
        '95%分位数': np.percentile(weighted_capex_per_kw, 95),
        '最大值': np.max(weighted_capex_per_kw)
    }
    summary_data.append(capex_stats)

    fixed_opex_stats = {
        '指标': '固定运营成本(元/kW/年)',
        '平均值': np.mean(fixed_opex_per_kw),
        '标准差': np.std(fixed_opex_per_kw),
        '最小值': np.min(fixed_opex_per_kw),
        '5%分位数': np.percentile(fixed_opex_per_kw, 5),
        '25%分位数': np.percentile(fixed_opex_per_kw, 25),
        '中位数': np.percentile(fixed_opex_per_kw, 50),
        '75%分位数': np.percentile(fixed_opex_per_kw, 75),
        '95%分位数': np.percentile(fixed_opex_per_kw, 95),
        '最大值': np.max(fixed_opex_per_kw)
    }
    summary_data.append(fixed_opex_stats)

    hours_stats = {
        '指标': '年运行小时数',
        '平均值': np.mean(annual_operating_hours),
        '标准差': np.std(annual_operating_hours),
        '最小值': np.min(annual_operating_hours),
        '5%分位数': np.percentile(annual_operating_hours, 5),
        '25%分位数': np.percentile(annual_operating_hours, 25),
        '中位数': np.percentile(annual_operating_hours, 50),
        '75%分位数': np.percentile(annual_operating_hours, 75),
        '95%分位数': np.percentile(annual_operating_hours, 95),
        '最大值': np.max(annual_operating_hours)
    }
    summary_data.append(hours_stats)

    summary_df = pd.DataFrame(summary_data)
    summary_df.to_excel(writer, sheet_name='统计摘要', index=False)

    # 3) 参数设置
    param_data = [
        ['基础参数', '', ''],
        ['模拟次数', N, '次'],
        ['美元兑人民币汇率', usd_to_rmb, 'RMB/USD'],
        ['兆焦耳转千瓦时系数', MJ_to_kWh, 'kWh/MJ'],
        ['折现率', r, ''],
        ['项目年限', n, '年'],
        ['年运行小时数范围', f'{annual_operating_hours_min}-{annual_operating_hours_max}', '小时/年'],
        ['年运行小时数最可能值', 6294, '小时/年 (基于文献)'],
        ['建设投资范围', f'{capex_min}-{capex_max}', '元/kW'],
        ['固定运营成本范围', f'{fixed_opex_min}-{fixed_opex_max}', '元/kW/年'],
        ['固定运营成本最可能值', fixed_opex_most_likely, '元/kW/年'],
        ['', '', ''],
        ['技术参数', '', ''],
        ['发电效率分布', f'三角分布({efficiency_params[0]}, {efficiency_params[1]}, {efficiency_params[2]})', ''],
        ['残值率分布', f'三角分布({residual_rate_params[0]}, {residual_rate_params[1]}, {residual_rate_params[2]})', '']
    ]

    param_df = pd.DataFrame(param_data, columns=['参数名称', '参数值', '说明'])
    param_df.to_excel(writer, sheet_name='参数设置', index=False)

print(f"已输出：{output_filename}")
print("\n基于新运营成本参数的统计结果：")
print(f"全国加权平均度电成本: {np.mean(weighted_cost_per_kwh_usd):.3f} USD/kWh")
print(f"平均建设投资: {np.mean(weighted_capex_per_kw):.0f} 元/kW")
print(f"平均固定运营成本: {np.mean(fixed_opex_per_kw):.0f} 元/kW/年")
print(f"平均年运行小时数: {np.mean(annual_operating_hours):.0f} 小时")
print(f"平均年总OPEX: {np.mean(weighted_annual_opex_per_kw):.0f} 元/kW/年")

# 成本构成分析
avg_annual_capex = np.mean(annual_capex_per_kw)
avg_fixed_opex = np.mean(fixed_opex_per_kw)
avg_fuel_opex = np.mean(weighted_annual_opex_per_kw) - avg_fixed_opex
total_annual_cost = avg_annual_capex + avg_fixed_opex + avg_fuel_opex

capex_share = avg_annual_capex / total_annual_cost * 100
fixed_opex_share = avg_fixed_opex / total_annual_cost * 100
fuel_opex_share = avg_fuel_opex / total_annual_cost * 100

print(f"\n成本构成分析（基于平均值）:")
print(f"年化投资成本占比: {capex_share:.1f}%")
print(f"固定运营成本占比: {fixed_opex_share:.1f}%")
print(f"燃料成本占比: {fuel_opex_share:.1f}%")

# 固定运营成本分布分析
print(f"\n固定运营成本分布分析:")
print(f"范围: {fixed_opex_min}-{fixed_opex_max} 元/kW/年")
print(f"最可能值: {fixed_opex_most_likely} 元/kW/年")
print(f"实际模拟平均值: {np.mean(fixed_opex_per_kw):.0f} 元/kW/年")
print(f"实际模拟中位数: {np.percentile(fixed_opex_per_kw, 50):.0f} 元/kW/年")

# 敏感性分析：不同固定运营成本对度电成本的影响
print(f"\n敏感性分析 - 不同固定运营成本对度电成本的影响:")
test_opex_values = [700, 750, 800, 810, 850, 900]

for opex in test_opex_values:
    # 简化的度电成本计算
    avg_capex = np.mean(capex_per_kw)
    annual_capex_avg = annualize(avg_capex, r, n, np.median(residual_rate_arr))
    avg_hours = np.mean(annual_operating_hours)

    # 计算平均燃料成本
    avg_efficiency = np.mean(efficiency_elec)
    avg_fuel_cost = 0
    for i, name in enumerate(names):
        m = material_params[name]
        avg_price = m["price"]
        avg_trans_bio = np.mean(transport_params) * transport_rate
        avg_pret = np.mean(ag_pretreatment_rmb) if name != "林业残余" else np.mean(fr_pretreatment_rmb)
        power_per_ton_avg = m['heat'] * avg_efficiency * MJ_to_kWh
        biomass_consumption = avg_hours / power_per_ton_avg
        fuel_cost = (avg_price + avg_trans_bio + avg_pret) * biomass_consumption
        avg_fuel_cost += fuel_cost * weight_params[name]

    total_annual_cost = annual_capex_avg + opex + avg_fuel_cost
    lcoe = total_annual_cost / avg_hours / usd_to_rmb
    print(f"固定运营成本 {opex} 元/kW/年: {lcoe:.3f} USD/kWh")