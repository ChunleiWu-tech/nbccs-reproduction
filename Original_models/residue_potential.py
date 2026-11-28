import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import gaussian_kde, norm, pearsonr
from scipy.linalg import pinv
import matplotlib as mpl
from matplotlib.gridspec import GridSpec
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.patheffects as path_effects
from sklearn.utils import resample

# ===== 高级可视化配置 =====
# 设置专业科学出版物风格
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_style("whitegrid", {
    'axes.edgecolor': '0.15',
    'axes.linewidth': 1.2,
    'grid.color': '.92',
    'grid.linestyle': '-',
    'xtick.bottom': True,
    'ytick.left': True,
})

# 自定义颜色方案
color_dict = {
    'primary': '#2c3e50',
    'secondary': '#3498db',
    'accent': '#e74c3c',
    'background': '#f8f9fa',
    'text': '#343a40',
    'highlight': '#f39c12'
}

# 创建专业色阶
cmap = LinearSegmentedColormap.from_list('sci_cmap', ['#3498db', '#2c3e50', '#e74c3c'])

# 全局字体配置
plt.rcParams.update({
    'font.family': 'Arial',
    'font.size': 11,
    'axes.titlesize': 16,
    'axes.labelsize': 13,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'legend.fontsize': 11,
    'figure.titlesize': 18,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'axes.facecolor': color_dict['background'],
    'figure.facecolor': color_dict['background']
})

# ===== 配置设置 =====
# 设置输出文件夹路径
OUTPUT_FOLDER = "carbon_storage_advanced_output"
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# ===== 1. 模拟参数 =====
np.random.seed(42)  # 确保结果可复现
N = 10000  # 模拟次数
CARBON_FACTOR = 3.67  # 含碳转CO₂因子
BOOTSTRAP_SAMPLES = 5000  # 自助法样本量

# ===== 2. 概率分布采样 =====
# 定义每种生物质的三角分布参数 (最小值, 最可能值, 最大值)
biomass_params = {
    "Rice": (0.7483 * 0.91 * 0.8, 0.7483 * 0.8, 0.7483 * 1.056 * 0.8),
    "Wheat": (0.6434 * 0.79 * 0.8, 0.6434 * 0.8, 0.6434 * 1.13 * 0.8),
    "Corn": (1.4373 * 0.71 * 0.8, 1.4373 * 0.8, 1.4373 * 1.41 * 0.8),
    "Other_Crop": (0.7122 * 0.85 * 0.8, 0.7122 * 0.8, 0.7122 * 1.15 * 0.8),
    "Forestry": (1.172 * 0.75, 1.172 * 0.8325, 1.172 * 2.92 * 0.75)  # 修正顺序
}

# 含碳率及封存效率采样
carbon_params = {
    "straw": (0.45, 0.015, 0.42, 0.48),  # (均值, 标准差, 下限, 上限)
    "forest": (0.47, 0.015, 0.44, 0.50)
}

# 创建数据框
df = pd.DataFrame()

# 为每种生物质单独采样，严格按照其范围
for biomass, params in biomass_params.items():
    df[biomass] = np.random.triangular(params[0], params[1], params[2], N)

# 含碳率和封存效率采样
df["Crop_Carbon_Rate"] = np.clip(norm.rvs(carbon_params["straw"][0], carbon_params["straw"][1], size=N),
                                 carbon_params["straw"][2], carbon_params["straw"][3])
df["Forest_Carbon_Rate"] = np.clip(norm.rvs(carbon_params["forest"][0], carbon_params["forest"][1], size=N),
                                   carbon_params["forest"][2], carbon_params["forest"][3])
df["Storage_Efficiency"] = np.clip(norm.rvs(0.95, 0.025, size=N), 0.90, 1.00)

# ===== 3. CO₂封存量计算 =====
# 向量化计算提高效率
straw_crops = ["Rice", "Wheat", "Corn", "Other_Crop"]
for crop in straw_crops:
    df[f"CO2_{crop}"] = df[crop] * df["Crop_Carbon_Rate"] * df["Storage_Efficiency"] * CARBON_FACTOR

df["CO2_Forestry"] = df["Forestry"] * df["Forest_Carbon_Rate"] * df["Storage_Efficiency"] * CARBON_FACTOR

# 计算总量
co2_columns = [f"CO2_{crop}" for crop in straw_crops] + ["CO2_Forestry"]
df["Total_CO2"] = df[co2_columns].sum(axis=1)

# ===== 4. 结果分析 =====
# 统计概览 - 使用5%和95%置信区间
total_desc = df["Total_CO2"].describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95])

# 分项贡献分析
co2_breakdown = df[co2_columns].mean().sort_values(ascending=False)

# ===== 5. 敏感性分析 =====
# 计算各参数的相关系数 - 包括所有生物质资源量
sensitivity_results = []
all_params = list(biomass_params.keys()) + ["Crop_Carbon_Rate", "Forest_Carbon_Rate", "Storage_Efficiency"]


# 使用精度矩阵法计算偏相关系数
def partial_corr_precision_matrix(data, variables, target):
    # 提取相关数据
    all_vars = variables + [target]
    data_subset = data[all_vars].values

    # 计算协方差矩阵
    cov_matrix = np.cov(data_subset, rowvar=False)

    # 计算精度矩阵（协方差矩阵的伪逆）
    precision_matrix = pinv(cov_matrix)

    # 标准化精度矩阵以得到偏相关系数
    diag = np.diag(precision_matrix)
    diag_sqrt = np.sqrt(np.abs(diag))
    diag_matrix = np.diag(1.0 / diag_sqrt)
    partial_corr_matrix = -np.dot(np.dot(diag_matrix, precision_matrix), diag_matrix)

    # 提取目标变量与其他变量的偏相关系数
    target_idx = len(variables)  # 目标变量在矩阵中的位置
    partial_corrs = {}

    for i, var in enumerate(variables):
        partial_corrs[var] = partial_corr_matrix[i, target_idx]

    return partial_corrs


# 计算所有参数的偏相关系数
partial_corrs = partial_corr_precision_matrix(df, all_params, "Total_CO2")


# 计算标准化回归系数
def standardized_regression_coefficients(data, predictors, target):
    # 标准化数据
    X = data[predictors].copy()
    y = data[target].copy()

    X_std = (X - X.mean()) / X.std()
    y_std = (y - y.mean()) / y.std()

    # 添加常数项
    X_std_const = np.column_stack((np.ones(len(X_std)), X_std))

    # 计算回归系数
    beta = np.linalg.lstsq(X_std_const, y_std, rcond=None)[0]

    # 返回系数（排除常数项）
    beta_coefs = {var: beta[i + 1] for i, var in enumerate(predictors)}

    return beta_coefs


# 计算标准化回归系数
beta_coefs = standardized_regression_coefficients(df, all_params, "Total_CO2")

# ===== 6. 相关系数误差估计（自助法） =====
# 初始化存储结构
bootstrap_results = {param: {'pearson': [], 'partial': [], 'beta': []} for param in all_params}

# 执行自助法
for _ in range(BOOTSTRAP_SAMPLES):
    # 重采样
    sample_df = df.sample(n=len(df), replace=True)

    # 计算Pearson相关系数
    for param in all_params:
        corr, _ = pearsonr(sample_df[param], sample_df["Total_CO2"])
        bootstrap_results[param]['pearson'].append(corr)

    # 计算偏相关系数
    sample_partial_corrs = partial_corr_precision_matrix(sample_df, all_params, "Total_CO2")
    for param in all_params:
        bootstrap_results[param]['partial'].append(sample_partial_corrs.get(param, np.nan))

    # 计算标准化回归系数
    sample_beta_coefs = standardized_regression_coefficients(sample_df, all_params, "Total_CO2")
    for param in all_params:
        bootstrap_results[param]['beta'].append(sample_beta_coefs.get(param, np.nan))


# 计算置信区间和标准误差
def calculate_ci(data, alpha=0.05):
    """计算95%置信区间和标准误差"""
    mean = np.mean(data)
    std_err = np.std(data, ddof=1)
    lower = np.percentile(data, 100 * alpha / 2)
    upper = np.percentile(data, 100 * (1 - alpha / 2))
    return mean, std_err, lower, upper


# 收集所有敏感性指标（含误差估计）
for param in all_params:
    # 原始相关系数
    corr, p_value = pearsonr(df[param], df["Total_CO2"])

    # 自助法估计的置信区间
    _, pearson_se, pearson_lower, pearson_upper = calculate_ci(bootstrap_results[param]['pearson'])
    _, partial_se, partial_lower, partial_upper = calculate_ci(bootstrap_results[param]['partial'])
    _, beta_se, beta_lower, beta_upper = calculate_ci(bootstrap_results[param]['beta'])

    # 偏相关系数
    partial_corr = partial_corrs.get(param, np.nan)

    # 标准化回归系数
    beta_coef = beta_coefs.get(param, np.nan)

    sensitivity_results.append({
        "Parameter": param,
        "Pearson_Correlation": corr,
        "Pearson_SE": pearson_se,
        "Pearson_CI_lower": pearson_lower,
        "Pearson_CI_upper": pearson_upper,
        "P_value": p_value,
        "Partial_Correlation": partial_corr,
        "Partial_SE": partial_se,
        "Partial_CI_lower": partial_lower,
        "Partial_CI_upper": partial_upper,
        "Standardized_Regression_Coefficient": beta_coef,
        "Beta_SE": beta_se,
        "Beta_CI_lower": beta_lower,
        "Beta_CI_upper": beta_upper
    })

sensitivity_df = pd.DataFrame(sensitivity_results)


# 创建敏感性分析数据
def create_sensitivity_data(param, n_points=100):
    """创建单个参数的敏感性分析数据"""
    # 固定其他参数为均值
    fixed_params = {
        "Crop_Carbon_Rate": df["Crop_Carbon_Rate"].mean(),
        "Forest_Carbon_Rate": df["Forest_Carbon_Rate"].mean(),
        "Storage_Efficiency": df["Storage_Efficiency"].mean(),
    }

    # 添加生物质资源量均值
    for biomass in biomass_params.keys():
        fixed_params[biomass] = df[biomass].mean()

    # 生成参数范围
    if param in biomass_params:
        min_val, mode_val, max_val = biomass_params[param]
        param_range = np.linspace(min_val, max_val, n_points)
    elif param == "Crop_Carbon_Rate":
        param_range = np.linspace(carbon_params["straw"][2], carbon_params["straw"][3], n_points)
    elif param == "Forest_Carbon_Rate":
        param_range = np.linspace(carbon_params["forest"][2], carbon_params["forest"][3], n_points)
    else:  # Storage_Efficiency
        param_range = np.linspace(0.90, 1.00, n_points)

    # 计算不同参数值下的CO2封存量
    co2_results = []
    for value in param_range:
        # 使用固定参数，只改变当前参数
        params = fixed_params.copy()
        params[param] = value

        # 计算农作物CO2
        crop_co2 = 0
        for crop in straw_crops:
            crop_co2 += params[crop] * params["Crop_Carbon_Rate"] * params["Storage_Efficiency"] * CARBON_FACTOR

        # 计算森林CO2
        forest_co2 = params["Forestry"] * params["Forest_Carbon_Rate"] * params["Storage_Efficiency"] * CARBON_FACTOR

        total_co2 = crop_co2 + forest_co2
        co2_results.append(total_co2)

    return pd.DataFrame({param: param_range, "Total_CO2": co2_results})


# 为所有参数创建敏感性数据
sensitivity_data = {}
for param in all_params:
    sensitivity_data[param] = create_sensitivity_data(param)

# ===== 7. 准备输出数据 =====
try:
    # 创建Excel写入器
    with pd.ExcelWriter(os.path.join(OUTPUT_FOLDER, "carbon_storage_results.xlsx")) as writer:
        # 工作表1: 总体统计 - 使用5%和95%置信区间
        stats_df = pd.DataFrame({
            "Statistic": ["Mean", "Median", "5% Percentile", "95% Percentile",
                          "Minimum", "Maximum", "Standard Deviation"],
            "Value (Billion Tons)": [
                total_desc["mean"],
                total_desc["50%"],
                total_desc["5%"],
                total_desc["95%"],
                total_desc["min"],
                total_desc["max"],
                total_desc["std"]
            ]
        })
        stats_df.to_excel(writer, sheet_name="Summary Statistics", index=False)

        # 工作表2: 详细模拟数据
        keep_cols = co2_columns + ["Total_CO2"] + list(biomass_params.keys())
        detailed_df = df[keep_cols].copy()
        detailed_df.to_excel(writer, sheet_name="Detailed Results", index=False)

        # 工作表3: 生物质贡献分析
        breakdown_df = pd.DataFrame({
            "Biomass Type": co2_breakdown.index,
            "Average CO2 Storage (Billion Tons)": co2_breakdown.values,
            "Percentage Contribution": co2_breakdown.values / co2_breakdown.sum() * 100
        })
        breakdown_df.to_excel(writer, sheet_name="Biomass Contribution", index=False)

        # 工作表4: 直方图和KDE数据 - 合并到一个工作表
        plt.figure(figsize=(10, 6))
        hist_data = plt.hist(df["Total_CO2"], bins=50)
        plt.close()  # 关闭图形，不显示

        # 准备直方图数据
        bin_edges = hist_data[1]
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
        frequencies = hist_data[0]

        # 计算KDE - 使用与直方图相同的点
        kde = gaussian_kde(df["Total_CO2"])
        y_vals = kde(bin_centers)  # 在直方图中心点计算KDE值

        # 创建合并的DataFrame
        hist_kde_df = pd.DataFrame({
            "Bin_Lower": bin_edges[:-1],
            "Bin_Upper": bin_edges[1:],
            "Bin_Center": bin_centers,
            "Frequency": frequencies,
            "KDE_Density": y_vals
        })

        # 写入Excel
        hist_kde_df.to_excel(writer, sheet_name="Histogram and KDE", index=False)

        # 工作表5: 敏感性分析结果（含误差估计）
        sensitivity_df.to_excel(writer, sheet_name="Sensitivity Analysis", index=False)

        # 工作表6-14: 各参数的敏感性数据
        for param in all_params:
            sheet_name = f"Sens_{param}" if len(param) < 30 else f"Sens_{param[:27]}"
            sensitivity_data[param].to_excel(writer, sheet_name=sheet_name, index=False)
except Exception as e:
    print(f"Excel写入失败: {str(e)}")
    # 备用保存方案
    df.to_csv(os.path.join(OUTPUT_FOLDER, "backup_results.csv"))
    print("已保存CSV备份文件")

# ===== 8. 高级可视化结果 =====
# 1. 高端主分布图
fig = plt.figure(figsize=(14, 10), facecolor=color_dict['background'])
gs = GridSpec(2, 1, height_ratios=[3, 1], figure=fig)
ax1 = fig.add_subplot(gs[0])
ax2 = fig.add_subplot(gs[1])

# 主分布图
sns.histplot(df["Total_CO2"], bins=50, kde=False, ax=ax1,
             edgecolor="white", color=color_dict['secondary'], alpha=0.8,
             linewidth=0.5, stat="density")

# KDE曲线
sns.kdeplot(df["Total_CO2"], color=color_dict['accent'], linewidth=3, ax=ax1,
            label="Probability Density", alpha=0.9)

# 关键统计线 - 使用5%和95%置信区间
stats = {
    "Mean": total_desc["mean"],
    "Median": total_desc["50%"],
    "5% Percentile": total_desc["5%"],
    "95% Percentile": total_desc["95%"]
}

stat_colors = [color_dict['primary'], color_dict['highlight'], color_dict['accent'], color_dict['accent']]
linestyles = ["-", "--", ":", ":"]
linewidths = [3, 2.5, 2, 2]

for i, (label, value) in enumerate(stats.items()):
    ax1.axvline(value, color=stat_colors[i], linestyle=linestyles[i],
                linewidth=linewidths[i], label=f"{label}: {value:.2f} B tons")

# 添加阴影区域 - 使用5%-95%置信区间
ax1.axvspan(total_desc["5%"], total_desc["95%"],
            color=color_dict['secondary'], alpha=0.15, label="90% Confidence Interval (5%-95%)")

# 添加分布信息框
stats_text = "\n".join([f"{k}: {v:.2f} B tons" for k, v in stats.items()])
ax1.text(0.97, 0.95, stats_text, transform=ax1.transAxes,
         bbox=dict(facecolor='white', alpha=0.9, boxstyle='round,pad=0.5', edgecolor='gray'),
         verticalalignment='top', horizontalalignment='right', fontsize=11,
         linespacing=1.5)

# 箱线图
sns.boxplot(x=df["Total_CO2"], ax=ax2, color=color_dict['secondary'], width=0.4, fliersize=3)
ax2.set_xlabel("Total CO₂ Storage (Billion Tons)", fontsize=12, labelpad=10)
ax2.set_ylabel("")
ax2.set_yticks([])

# 图表装饰
ax1.set_title("Monte Carlo Simulation of Biomass Carbon Storage Potential",
              fontsize=18, pad=20, color=color_dict['text'], weight='bold')
ax1.set_xlabel("Total CO₂ Storage (Billion Tons)", fontsize=13, labelpad=10, color=color_dict['text'])
ax1.set_ylabel("Probability Density", fontsize=13, labelpad=10, color=color_dict['text'])
ax1.legend(loc="upper left", fontsize=11, frameon=True, framealpha=0.9)

# 设置专业网格
ax1.grid(True, linestyle='-', alpha=0.15, color='gray')
ax2.grid(False)

# 保存图片
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_FOLDER, "high_end_distribution.png"),
            dpi=300, bbox_inches='tight', facecolor=color_dict['background'])
plt.close()

# 2. 高端贡献度分析图
plt.figure(figsize=(14, 8), facecolor=color_dict['background'])
contributions = df[co2_columns].mean().sort_values(ascending=True)

# 使用专业色阶
bar_colors = plt.cm.viridis(np.linspace(0.2, 0.9, len(contributions)))

# 创建水平条形图
bars = plt.barh(contributions.index, contributions.values,
                color=bar_colors, edgecolor='white', linewidth=1.2, height=0.75)

# 添加数据标签和值
for i, bar in enumerate(bars):
    width = bar.get_width()
    plt.text(width + 0.02, bar.get_y() + bar.get_height() / 2,
             f"{width:.2f} B tons",
             ha='left', va='center', fontsize=11, color=color_dict['text'])

    # 添加百分比贡献
    pct = (width / contributions.sum()) * 100
    plt.text(width / 2, bar.get_y() + bar.get_height() / 2,
             f"{pct:.1f}%",
             ha='center', va='center', fontsize=11, color='white',
             weight='bold',
             path_effects=[path_effects.withStroke(linewidth=2, foreground='black')])

# 添加总CO2标注
plt.text(0.98, 0.95, f"Total CO₂ Storage: {contributions.sum():.2f} B tons",
         transform=plt.gca().transAxes, ha='right', fontsize=12,
         bbox=dict(facecolor='white', alpha=0.9, boxstyle='round,pad=0.5'))

plt.title("Contribution Analysis of Biomass Carbon Storage",
          fontsize=18, pad=20, color=color_dict['text'], weight='bold')
plt.xlabel("CO₂ Storage (Billion Tons)", fontsize=13, labelpad=10, color=color_dict['text'])
plt.ylabel("Biomass Type", fontsize=13, labelpad=10, color=color_dict['text'])
plt.grid(axis='x', linestyle='--', alpha=0.3, color='gray')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_FOLDER, "high_end_contribution.png"),
            dpi=300, bbox_inches='tight', facecolor=color_dict['background'])
plt.close()

# 3. 高端敏感性分析图
plt.figure(figsize=(18, 15), facecolor=color_dict['background'])
plt.subplots_adjust(wspace=0.25, hspace=0.35)

# 参数标签映射
param_labels = {
    "Rice": "Rice Biomass",
    "Wheat": "Wheat Biomass",
    "Corn": "Corn Biomass",
    "Other_Crop": "Other Crop Biomass",
    "Forestry": "Forestry Biomass",
    "Crop_Carbon_Rate": "Crop Carbon Rate",
    "Forest_Carbon_Rate": "Forest Carbon Rate",
    "Storage_Efficiency": "Storage Efficiency"
}

# 绘制所有参数的敏感性分析
for i, param in enumerate(all_params, 1):
    ax = plt.subplot(3, 3, i, facecolor='white')
    data = sensitivity_data[param]

    # 获取当前参数的相关系数
    corr_row = sensitivity_df[sensitivity_df["Parameter"] == param]
    corr = corr_row["Pearson_Correlation"].values[0] if not corr_row.empty else 0
    partial_corr = corr_row["Partial_Correlation"].values[0] if not corr_row.empty else 0
    beta_coef = corr_row["Standardized_Regression_Coefficient"].values[0] if not corr_row.empty else 0

    # 获取置信区间
    corr_ci = (corr_row["Pearson_CI_lower"].values[0], corr_row["Pearson_CI_upper"].values[0])
    partial_ci = (corr_row["Partial_CI_lower"].values[0], corr_row["Partial_CI_upper"].values[0])
    beta_ci = (corr_row["Beta_CI_lower"].values[0], corr_row["Beta_CI_upper"].values[0])

    # 绘制敏感性曲线
    plt.plot(data[param], data["Total_CO2"], '-', linewidth=3,
             color=color_dict['secondary'], alpha=0.9)

    # 填充区域
    plt.fill_between(data[param], data["Total_CO2"],
                     color=color_dict['secondary'], alpha=0.15)

    # 标题
    title = f"{param_labels.get(param, param)}"
    plt.title(title, fontsize=14, pad=15, color=color_dict['text'], weight='bold')

    # 添加统计信息（含置信区间）
    stats_text = (f"Pearson: {corr:.3f} ({corr_ci[0]:.3f}, {corr_ci[1]:.3f})\n"
                  f"Partial: {partial_corr:.3f} ({partial_ci[0]:.3f}, {partial_ci[1]:.3f})\n"
                  f"Beta: {beta_coef:.3f} ({beta_ci[0]:.3f}, {beta_ci[1]:.3f})")
    plt.text(0.95, 0.05, stats_text, transform=ax.transAxes,
             ha='right', fontsize=10, bbox=dict(facecolor='white', alpha=0.8))

    # 标记均值点
    mean_val = df[param].mean()
    closest_idx = np.abs(data[param] - mean_val).argmin()
    mean_co2 = data.iloc[closest_idx]["Total_CO2"]

    plt.scatter(mean_val, mean_co2, color=color_dict['accent'], s=80, zorder=5,
                edgecolor='white', linewidth=1.5)

    # 添加范围标记
    if param in biomass_params:
        min_val, mode_val, max_val = biomass_params[param]
        plt.axvline(min_val, color='gray', linestyle='--', alpha=0.7)
        plt.axvline(max_val, color='gray', linestyle='--', alpha=0.7)
        plt.text(min_val, plt.ylim()[1] * 0.95, f"Min: {min_val:.3f}",
                 fontsize=9, ha='left', va='top', alpha=0.8)
        plt.text(max_val, plt.ylim()[1] * 0.95, f"Max: {max_val:.3f}",
                 fontsize=9, ha='right', va='top', alpha=0.8)

    # 网格设置
    plt.grid(True, linestyle='--', alpha=0.15, color='gray')

# 整体标题
plt.suptitle("Sensitivity Analysis of Carbon Storage Parameters (with 95% Confidence Intervals)",
             fontsize=20, weight='bold', y=0.98, color=color_dict['text'])
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig(os.path.join(OUTPUT_FOLDER, "high_end_sensitivity.png"),
            dpi=300, bbox_inches='tight', facecolor=color_dict['background'])
plt.close()

# 4. 高端敏感性指标对比图（含误差线）
plt.figure(figsize=(16, 9), facecolor=color_dict['background'])
bar_width = 0.25
index = np.arange(len(all_params))

# 简单相关系数
plt.bar(index - bar_width, sensitivity_df["Pearson_Correlation"], bar_width,
        yerr=[sensitivity_df["Pearson_Correlation"] - sensitivity_df["Pearson_CI_lower"],
              sensitivity_df["Pearson_CI_upper"] - sensitivity_df["Pearson_Correlation"]],
        label='Pearson Correlation', alpha=0.9, color=color_dict['secondary'],
        edgecolor='white', linewidth=1.2, error_kw=dict(elinewidth=1.5, ecolor='black', capsize=3))

# 偏相关系数
plt.bar(index, sensitivity_df["Partial_Correlation"], bar_width,
        yerr=[sensitivity_df["Partial_Correlation"] - sensitivity_df["Partial_CI_lower"],
              sensitivity_df["Partial_CI_upper"] - sensitivity_df["Partial_Correlation"]],
        label='Partial Correlation', alpha=0.9, color=color_dict['primary'],
        edgecolor='white', linewidth=1.2, error_kw=dict(elinewidth=1.5, ecolor='black', capsize=3))

# 标准化回归系数
plt.bar(index + bar_width, sensitivity_df["Standardized_Regression_Coefficient"], bar_width,
        yerr=[sensitivity_df["Standardized_Regression_Coefficient"] - sensitivity_df["Beta_CI_lower"],
              sensitivity_df["Beta_CI_upper"] - sensitivity_df["Standardized_Regression_Coefficient"]],
        label='Standardized Regression Coefficient', alpha=0.9, color=color_dict['accent'],
        edgecolor='white', linewidth=1.2, error_kw=dict(elinewidth=1.5, ecolor='black', capsize=3))

# 添加数据标签
for i in range(len(all_params)):
    plt.text(index[i] - bar_width, sensitivity_df["Pearson_Correlation"][i] + 0.01,
             f"{sensitivity_df['Pearson_Correlation'][i]:.2f}",
             ha='center', va='bottom', fontsize=10)
    plt.text(index[i], sensitivity_df["Partial_Correlation"][i] + 0.01,
             f"{sensitivity_df['Partial_Correlation'][i]:.2f}",
             ha='center', va='bottom', fontsize=10)
    plt.text(index[i] + bar_width, sensitivity_df["Standardized_Regression_Coefficient"][i] + 0.01,
             f"{sensitivity_df['Standardized_Regression_Coefficient'][i]:.2f}",
             ha='center', va='bottom', fontsize=10)

plt.xlabel('Parameters', fontsize=14, labelpad=15, color=color_dict['text'])
plt.ylabel('Sensitivity Measure', fontsize=14, labelpad=15, color=color_dict['text'])
plt.title('Comparison of Sensitivity Analysis Methods (with 95% Confidence Intervals)',
          fontsize=18, pad=20, color=color_dict['text'], weight='bold')
plt.xticks(index, [param_labels.get(p, p) for p in all_params],
           rotation=45, ha='right', fontsize=11)
plt.legend(fontsize=12, loc='upper left', bbox_to_anchor=(1, 1), frameon=True, framealpha=0.9)
plt.grid(True, linestyle='--', alpha=0.15, axis='y', color='gray')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_FOLDER, "high_end_sensitivity_comparison.png"),
            dpi=300, bbox_inches='tight', facecolor=color_dict['background'])
plt.close()

# 5. 高端偏相关系数矩阵热力图
plt.figure(figsize=(14, 12), facecolor=color_dict['background'])

# 提取所有变量数据
all_vars = all_params + ["Total_CO2"]
data_subset = df[all_vars]

# 计算协方差矩阵
cov_matrix = np.cov(data_subset, rowvar=False)

# 计算精度矩阵（协方差矩阵的伪逆）
precision_matrix = pinv(cov_matrix)

# 标准化精度矩阵以得到偏相关系数
diag = np.diag(precision_matrix)
diag_sqrt = np.sqrt(np.abs(diag))
diag_matrix = np.diag(1.0 / diag_sqrt)
partial_corr_matrix = -np.dot(np.dot(diag_matrix, precision_matrix), diag_matrix)

# 创建DataFrame用于热力图
partial_corr_df = pd.DataFrame(
    partial_corr_matrix,
    index=all_vars,
    columns=all_vars
)

# 重命名列名
rename_dict = {p: param_labels.get(p, p) for p in all_params}
rename_dict["Total_CO2"] = "Total CO₂ Storage"
partial_corr_df = partial_corr_df.rename(index=rename_dict, columns=rename_dict)

# 绘制热力图
mask = np.triu(np.ones_like(partial_corr_df, dtype=bool))
sns.heatmap(
    partial_corr_df,
    annot=True,
    fmt=".2f",
    cmap=cmap,
    vmin=-1,
    vmax=1,
    center=0,
    linewidths=0.5,
    annot_kws={"size": 10, "weight": "bold"},
    mask=mask,
    square=True,
    cbar_kws={"shrink": 0.8, "label": "Partial Correlation"}
)

plt.title("Partial Correlation Matrix of Carbon Storage Parameters",
          fontsize=18, pad=20, color=color_dict['text'], weight='bold')
plt.xticks(rotation=45, ha='right', fontsize=11)
plt.yticks(rotation=0, fontsize=11)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_FOLDER, "high_end_partial_corr_matrix.png"),
            dpi=300, bbox_inches='tight', facecolor=color_dict['background'])
plt.close()

print(f"所有结果已保存到: {OUTPUT_FOLDER}")
print(f"Excel文件: carbon_storage_results.xlsx")
print(f"包含以下工作表:")
print("1. Summary Statistics - 总体统计指标 (使用5%-95%置信区间)")
print("2. Detailed Results - 详细模拟数据")
print("3. Biomass Contribution - 生物质贡献分析")
print("4. Histogram and KDE - 直方图和KDE合并数据")
print("5. Sensitivity Analysis - 敏感性分析统计（含误差估计）")
print("6-14. Sens_* - 各参数的敏感性数据")
print("\n高端图表:")
print("- high_end_distribution.png: 主分布图 (使用5%-95%置信区间)")
print("- high_end_contribution.png: 贡献度分析图")
print("- high_end_sensitivity.png: 敏感性分析图（含置信区间）")
print("- high_end_sensitivity_comparison.png: 敏感性指标对比图（含误差线）")
print("- high_end_partial_corr_matrix.png: 偏相关系数矩阵热力图")