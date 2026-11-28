import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import truncnorm, triang, pearsonr, t
from numpy.linalg import pinv
import statsmodels.api as sm
import warnings
from matplotlib.ticker import ScalarFormatter

# 忽略警告
warnings.filterwarnings('ignore', category=UserWarning)

# 设置
N = 10000  # 模拟次数
CARBON_FACTOR = 3.67  # 碳转化系数
OUTPUT_DIR = "./biochar_structured_sensitivity"
os.makedirs(OUTPUT_DIR, exist_ok=True)
EXCEL_PATH = os.path.join(OUTPUT_DIR, "Biochar_Structured_Sensitivity_FIXED.xlsx")
PLOT_DIR = os.path.join(OUTPUT_DIR, "response_plots")
os.makedirs(PLOT_DIR, exist_ok=True)
HEATMAP_DIR = os.path.join(OUTPUT_DIR, "heatmaps")
os.makedirs(HEATMAP_DIR, exist_ok=True)
DISTRIBUTION_DIR = os.path.join(OUTPUT_DIR, "distributions")
os.makedirs(DISTRIBUTION_DIR, exist_ok=True)

# 设置绘图风格
sns.set_style("whitegrid")
sns.set_palette("tab10")
plt.rcParams['font.family'] = 'DejaVu Sans'  # 确保支持中文
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

# 生物质参数 - 基于科学文献
bio_params = {
    "Rice": {"alpha": 0.362, "beta": 0.529, "alpha_std": 0.0362, "beta_std": 0.0529},
    "Wheat": {"alpha": 0.429, "beta": 0.493, "alpha_std": 0.0429, "beta_std": 0.0493},
    "Corn": {"alpha": 0.286, "beta": 0.630, "alpha_std": 0.0286, "beta_std": 0.0630},
    "OtherStraw": {"alpha": 0.268, "beta": 0.652, "alpha_std": 0.0268, "beta_std": 0.0652},
    "Forestry": {"alpha": 0.292, "beta": 0.772, "alpha_std": 0.0292, "beta_std": 0.0772}
}

# 可利用资源量（亿吨） - 基于国家统计数据
resource_params = {
    "Rice": {"min": 0.7483 * 0.91 * 0.8, "mode": 0.7483 * 0.8, "max": 0.7483 * 1.056 * 0.8},
    "Wheat": {"min": 0.6434 * 0.79 * 0.8, "mode": 0.6434 * 0.8, "max": 0.6434 * 1.13 * 0.8},
    "Corn": {"min": 1.4373 * 0.71 * 0.8, "mode": 1.4373 * 0.8, "max": 1.4373 * 1.41 * 0.8},
    "OtherStraw": {"min": 0.7122 * 0.85 * 0.8, "mode": 0.7122 * 0.8, "max": 0.7122 * 1.15 * 0.8},
    "Forestry": {"min": 1.172 * 0.75, "mode": 1.172 * 1.11 * 0.75, "max": 1.172 * 2.92 * 0.75}
}

# 稳定性参数 - 基于实验室研究
stable_mean = 0.7508
stable_std = (stable_mean * 1.05 - stable_mean * 0.95) / (2 * 1.96)  # 95%置信区间
stable_min = stable_mean * 0.95
stable_max = stable_mean * 1.05


# 采样函数（科学严谨的分布采样）
def sample_truncnorm(mu, sd, low, high, size=N):
    """从截断正态分布采样，确保值在指定范围内"""
    a, b = (low - mu) / sd, (high - mu) / sd
    samples = truncnorm.rvs(a, b, loc=mu, scale=sd, size=size)
    return np.clip(samples, low, high)


def sample_triangular(low, mode, high, size=N):
    """从三角分布采样，确保值在指定范围内"""
    c = (mode - low) / (high - low)
    samples = triang.rvs(c, loc=low, scale=high - low, size=size)
    return np.clip(samples, low, high)


# 初始化
print("开始参数采样...")
input_data = {}
for feedstock in bio_params:
    # 资源量采样
    res_params = resource_params[feedstock]
    input_data[f"{feedstock}_Resource"] = sample_triangular(
        res_params["min"], res_params["mode"], res_params["max"]
    )

    # α系数采样（截断正态分布）
    alpha_params = bio_params[feedstock]
    input_data[f"{feedstock}_Alpha"] = sample_truncnorm(
        alpha_params["alpha"], alpha_params["alpha_std"],
        alpha_params["alpha"] * 0.85, alpha_params["alpha"] * 1.15
    )

    # β系数采样（截断正态分布）
    input_data[f"{feedstock}_Beta"] = sample_truncnorm(
        alpha_params["beta"], alpha_params["beta_std"],
        alpha_params["beta"] * 0.90, alpha_params["beta"] * 1.10
    )

# 稳定性采样
input_data["Stability"] = sample_truncnorm(stable_mean, stable_std, stable_min, stable_max)

# 创建 DataFrame
df = pd.DataFrame(input_data)

# 计算碳封存量（单位：百万吨CO2）
print("计算碳封存量...")
total_co2 = np.zeros(N)
for feedstock in bio_params:
    alpha = df[f"{feedstock}_Alpha"]
    beta = df[f"{feedstock}_Beta"]
    resource_million_tons = df[f"{feedstock}_Resource"] * 100  # 亿吨 -> 百万吨
    co2_per_ton = alpha * beta * df["Stability"] * CARBON_FACTOR
    total_co2 += co2_per_ton * resource_million_tons

df["Total_CO2"] = total_co2

# 保存描述性统计
desc_stats = df.describe(percentiles=[0.025, 0.25, 0.5, 0.75, 0.975]).T
desc_stats.to_csv(os.path.join(OUTPUT_DIR, "descriptive_statistics.csv"))
desc_stats.to_excel(os.path.join(OUTPUT_DIR, "descriptive_statistics.xlsx"))

# 1. Pearson 敏感性分析
print("计算Pearson相关系数...")
pearson_results = []
for col in df.columns:
    if col != "Total_CO2":
        r, p_value = pearsonr(df[col], df["Total_CO2"])
        pearson_results.append({
            "Parameter": col,
            "Pearson_r": r,
            "Pearson_p": p_value
        })
pearson_df = pd.DataFrame(pearson_results)

# 添加显著性标记
pearson_df["Pearson_Sig"] = pearson_df["Pearson_p"].apply(
    lambda p: "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
)

# 2. 偏相关分析（控制其他变量）
print("计算偏相关系数...")
all_cols = [col for col in df.columns if col != "Total_CO2"]
Z = df[all_cols + ["Total_CO2"]].copy()
Z_standardized = (Z - Z.mean()) / Z.std()
Z_cov = np.cov(Z_standardized, rowvar=False)
precision_matrix = pinv(Z_cov)

n_vars = precision_matrix.shape[0]
partial_corrs = []
for col in all_cols:
    i = all_cols.index(col)
    k = n_vars - 1  # Total_CO2的索引
    pcorr = -precision_matrix[i, k] / np.sqrt(precision_matrix[i, i] * precision_matrix[k, k])

    # 计算偏相关的p值（t检验）
    df_value = len(df) - len(all_cols) - 2  # 自由度
    t_value = pcorr * np.sqrt(df_value / (1 - pcorr ** 2))
    p_value = 2 * (1 - t.cdf(np.abs(t_value), df_value))

    partial_corrs.append({
        "Parameter": col,
        "Partial_r": pcorr,
        "Partial_p": p_value
    })

partial_df = pd.DataFrame(partial_corrs)

# 添加显著性标记
partial_df["Partial_Sig"] = partial_df["Partial_p"].apply(
    lambda p: "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
)

# 合并结果
sensitivity_df = pd.merge(pearson_df, partial_df, on="Parameter")
sensitivity_df["Abs_Pearson"] = sensitivity_df["Pearson_r"].abs()
sensitivity_df["Abs_Partial"] = sensitivity_df["Partial_r"].abs()
sensitivity_df["Pearson_Rank"] = sensitivity_df["Abs_Pearson"].rank(ascending=False, method='min')
sensitivity_df["Partial_Rank"] = sensitivity_df["Abs_Partial"].rank(ascending=False, method='min')

# 3. SRC敏感性分析（标准回归系数）
print("进行SRC敏感性分析...")

# 标准化所有变量
X = df[all_cols].copy()
y = df["Total_CO2"].copy()

# 标准化
X_std = (X - X.mean()) / X.std()
y_std = (y - y.mean()) / y.std()

# 添加常数项
X_std_const = sm.add_constant(X_std)

# 拟合多元线性回归模型
model = sm.OLS(y_std, X_std_const)
results = model.fit()

# 提取标准回归系数(SRC)
src_results = []
for i, col in enumerate(all_cols):
    src = results.params[col]
    src_results.append({
        "Parameter": col,
        "SRC": src,
        "SRC_pvalue": results.pvalues[col]
    })

src_df = pd.DataFrame(src_results)

# 添加绝对值、显著性标记和排名
src_df["SRC_Abs"] = src_df["SRC"].abs()
src_df["SRC_Sig"] = src_df["SRC_pvalue"].apply(
    lambda p: "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
)
src_df["SRC_Rank"] = src_df["SRC_Abs"].rank(ascending=False, method='min')

# 合并到总敏感性表
sensitivity_df = pd.merge(sensitivity_df, src_df, on="Parameter")

# 4. 响应曲线分析（科学可视化）- 修复版本
print("生成响应曲线...")
response_outputs = {}
for col in df.columns:
    if col == "Total_CO2":
        continue

    # 创建分箱
    bins = pd.cut(df[col], bins=20)
    response = df.groupby(bins)["Total_CO2"].agg(["mean", "std", "count"])

    # 重置索引并重命名分箱列
    response = response.reset_index()
    response = response.rename(columns={response.columns[0]: "bin"})  # 确保列名正确

    # 计算中点
    response["mid"] = response["bin"].apply(
        lambda x: (x.left + x.right) / 2
    )

    response_outputs[col] = response

    # 生成响应曲线图（科学可视化）
    plt.figure(figsize=(10, 6))
    plt.errorbar(response["mid"], response["mean"], yerr=response["std"],
                 fmt='o-', ecolor='lightgray', elinewidth=2, capsize=4, capthick=1.5,
                 markersize=6, label="Mean ± Std")

    # 添加回归线
    sns.regplot(x=response["mid"], y=response["mean"],
                scatter=False, ci=None, color='red', line_kws={'linestyle': '--', 'alpha': 0.7},
                label="Linear Trend")

    plt.xlabel(col, fontsize=12)
    plt.ylabel("Total CO2 Sequestration (Million Tons)", fontsize=12)
    plt.title(f"Response of CO2 Sequestration to {col}", fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, f"response_{col}.png"), dpi=300)
    plt.close()

# 5. 相关性热力图（科学可视化）
print("生成相关性热力图...")
corr_matrix = df.corr()

# 全参数热力图
plt.figure(figsize=(16, 14))
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm",
            cbar=True, linewidths=0.5, annot_kws={"size": 9}, mask=mask)
plt.title("Parameter Correlation Matrix", fontsize=16)
plt.tight_layout()
plt.savefig(os.path.join(HEATMAP_DIR, "full_correlation_heatmap.png"), dpi=300)
plt.close()

# 仅与Total_CO2相关的热力图
co2_corr = corr_matrix[["Total_CO2"]].sort_values("Total_CO2", ascending=False)
plt.figure(figsize=(10, 12))
sns.heatmap(co2_corr, annot=True, fmt=".2f", cmap="coolwarm",
            cbar=True, linewidths=0.5, annot_kws={"size": 10})
plt.title("Correlation with Total CO2 Sequestration", fontsize=16)
plt.tight_layout()
plt.savefig(os.path.join(HEATMAP_DIR, "co2_correlation_heatmap.png"), dpi=300)
plt.close()

# 6. 输入参数分布可视化（科学可视化）
print("生成输入参数分布图...")
for col in df.columns:
    if col == "Total_CO2":
        continue

    plt.figure(figsize=(10, 6))

    # 核密度估计
    sns.kdeplot(df[col], fill=True, color='skyblue', alpha=0.7, label="KDE")

    # 添加均值线
    mean_val = df[col].mean()
    plt.axvline(mean_val, color='red', linestyle='--', label=f"Mean: {mean_val:.4f}")

    # 添加95%置信区间
    lower = df[col].quantile(0.025)
    upper = df[col].quantile(0.975)
    plt.axvspan(lower, upper, color='green', alpha=0.1, label="95% CI")

    plt.xlabel(col, fontsize=12)
    plt.ylabel("Density", fontsize=12)
    plt.title(f"Distribution of {col}", fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(DISTRIBUTION_DIR, f"distribution_{col}.png"), dpi=300)
    plt.close()

# 7. 保存回归摘要
print("保存回归摘要...")
with open(os.path.join(OUTPUT_DIR, "regression_summary.txt"), "w") as f:
    f.write(results.summary().as_text())

# 8. 写入 Excel（科学数据组织）
print("保存结果到Excel...")
with pd.ExcelWriter(EXCEL_PATH) as writer:
    # 原始模拟数据
    df.to_excel(writer, sheet_name="Simulation Data", index=False)

    # 敏感性分析汇总
    sensitivity_df.to_excel(writer, sheet_name="Sensitivity Summary", index=False)

    # 描述性统计
    desc_stats.to_excel(writer, sheet_name="Descriptive Stats")

    # SRC结果
    src_df.to_excel(writer, sheet_name="SRC Results", index=False)

    # 参数响应数据
    for name, response_df in response_outputs.items():
        clean_name = name.replace("_", " ")[:25]
        # 将分箱列转换为字符串
        response_df["bin"] = response_df["bin"].astype(str)
        response_df.to_excel(writer, sheet_name=f"Resp_{clean_name}", index=False)

    # 相关性矩阵
    corr_matrix.to_excel(writer, sheet_name="Correlation Matrix")

# 9. 可视化分析结果（科学可视化）
print("生成分析图表...")

# 9.1 SRC系数图（科学可视化）
plt.figure(figsize=(14, 8))
src_df_sorted = src_df.sort_values("SRC_Abs", ascending=False)
colors = ['#1f77b4' if x > 0 else '#d62728' for x in src_df_sorted["SRC"]]
bars = plt.bar(src_df_sorted["Parameter"], src_df_sorted["SRC"], color=colors)

# 添加系数值标签
for i, bar in enumerate(bars):
    height = bar.get_height()
    param = src_df_sorted.iloc[i]
    label = f"{param['SRC']:.3f}{param['SRC_Sig']}"
    va = 'bottom' if height >= 0 else 'top'
    y_offset = 0.01 if height >= 0 else -0.01
    plt.text(bar.get_x() + bar.get_width() / 2., height + y_offset,
             label, ha='center', va=va, fontsize=10)

plt.axhline(0, color='black', linewidth=0.8)
plt.title("Standardized Regression Coefficients (SRC)", fontsize=16)
plt.ylabel("SRC Value", fontsize=12)
plt.xticks(rotation=45, ha='right', fontsize=10)
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "src_coefficients.png"), dpi=300)
plt.close()

# 9.2 系数比较图（SRC vs Pearson）
plt.figure(figsize=(12, 10))
plt.scatter(sensitivity_df["Pearson_r"], sensitivity_df["SRC"],
            c='blue', s=80, alpha=0.8, edgecolors='w')

# 添加标签（只显示前5个最敏感的）
sensitivity_df_sorted = sensitivity_df.sort_values("SRC_Abs", ascending=False)
top_params = sensitivity_df_sorted.head(5)["Parameter"].tolist()
for i, row in sensitivity_df.iterrows():
    if row["Parameter"] in top_params:
        plt.annotate(row["Parameter"],
                     (row["Pearson_r"], row["SRC"]),
                     textcoords="offset points",
                     xytext=(8, 8),
                     ha='left',
                     fontsize=10,
                     bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.7))

# 添加参考线
plt.axhline(0, color='grey', linestyle='--', alpha=0.5)
plt.axvline(0, color='grey', linestyle='--', alpha=0.5)
plt.axline((0, 0), slope=1, color='red', linestyle='--', alpha=0.5, label='y=x')

plt.xlabel("Pearson Correlation Coefficient", fontsize=12)
plt.ylabel("Standardized Regression Coefficient (SRC)", fontsize=12)
plt.title("Comparison of Correlation Coefficients", fontsize=16)
plt.grid(True, alpha=0.3)
plt.legend(fontsize=12)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "pearson_vs_src.png"), dpi=300)
plt.close()

# 9.3 综合敏感性排序图（科学可视化）
plt.figure(figsize=(16, 10))
sensitivity_df_sorted = sensitivity_df.sort_values("SRC_Abs", ascending=False)

# 创建三组条形图
ind = np.arange(len(sensitivity_df_sorted))
width = 0.25

plt.bar(ind - width, sensitivity_df_sorted["Abs_Pearson"], width,
        color='#1f77b4', label='Pearson', edgecolor='gray', alpha=0.8)
plt.bar(ind, sensitivity_df_sorted["Abs_Partial"], width,
        color='#ff7f0e', label='Partial', edgecolor='gray', alpha=0.8)
plt.bar(ind + width, sensitivity_df_sorted["SRC_Abs"], width,
        color='#2ca02c', label='SRC', edgecolor='gray', alpha=0.8)

# 添加标签
for i, (p, pr, s) in enumerate(zip(sensitivity_df_sorted["Abs_Pearson"],
                                   sensitivity_df_sorted["Abs_Partial"],
                                   sensitivity_df_sorted["SRC_Abs"])):
    plt.text(i - width, p + 0.01, f"{p:.2f}", ha='center', va='bottom', fontsize=8)
    plt.text(i, pr + 0.01, f"{pr:.2f}", ha='center', va='bottom', fontsize=8)
    plt.text(i + width, s + 0.01, f"{s:.2f}", ha='center', va='bottom', fontsize=8)

plt.ylabel("Absolute Sensitivity Value", fontsize=12)
plt.title("Sensitivity Analysis Method Comparison", fontsize=16)
plt.xticks(ind, sensitivity_df_sorted["Parameter"], rotation=45, ha='right', fontsize=10)
plt.legend(fontsize=12, loc='upper right')
plt.grid(axis='y', alpha=0.3)
plt.ylim(0, 1.1)  # 为标签留出空间
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "sensitivity_comparison.png"), dpi=300)
plt.close()

# 9.4 输出结果分布图（科学可视化）
plt.figure(figsize=(12, 8))
sns.histplot(df["Total_CO2"], kde=True, color='purple', bins=50, stat='density')

# 添加统计信息
mean_val = df["Total_CO2"].mean()
median_val = df["Total_CO2"].median()
std_val = df["Total_CO2"].std()
plt.axvline(mean_val, color='red', linestyle='--', label=f"Mean: {mean_val:.2f}")
plt.axvline(median_val, color='blue', linestyle='-', label=f"Median: {median_val:.2f}")

# 添加95%置信区间
lower = df["Total_CO2"].quantile(0.025)
upper = df["Total_CO2"].quantile(0.975)
plt.axvspan(lower, upper, color='green', alpha=0.1, label="95% CI")

plt.xlabel("Total CO2 Sequestration (Million Tons)", fontsize=12)
plt.ylabel("Density", fontsize=12)
plt.title("Distribution of CO2 Sequestration Results", fontsize=16)
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "co2_distribution.png"), dpi=300)
plt.close()

# 9.5 前5个敏感参数的散点矩阵图
top_params = sensitivity_df_sorted.head(5)["Parameter"].tolist()
top_params.append("Total_CO2")
scatter_matrix = df[top_params].copy()

# 散点图矩阵（科学可视化）
print("生成散点图矩阵...")
g = sns.pairplot(scatter_matrix, diag_kind='kde', corner=True,
                 plot_kws=dict(alpha=0.3, s=15, edgecolor=None),
                 diag_kws=dict(fill=True, alpha=0.7, common_norm=False))
g.map_lower(sns.kdeplot, levels=4, color=".2")
g.fig.suptitle("Scatter Matrix of Top Sensitive Parameters", fontsize=16, y=1.02)
g.tight_layout()
g.savefig(os.path.join(OUTPUT_DIR, "scatter_matrix_top_params.png"), dpi=300)
plt.close()

# 9.6 敏感性分析总结图（科学可视化）
plt.figure(figsize=(14, 8))
top_sensitive = sensitivity_df_sorted.head(10)

# 创建双轴
fig, ax1 = plt.subplots(figsize=(14, 8))
ax2 = ax1.twinx()

# 绘制条形图（绝对值）
bars = ax1.bar(top_sensitive["Parameter"], top_sensitive["SRC_Abs"],
               color='#2ca02c', alpha=0.7, label="SRC (Absolute)")

# 绘制点图（实际值）
points = ax2.scatter(top_sensitive["Parameter"], top_sensitive["SRC"],
                     s=100, color='red', edgecolor='black',
                     zorder=3, label="SRC (Actual)")

# 添加0参考线
ax2.axhline(0, color='gray', linestyle='--', alpha=0.7)

# 设置标签和标题
ax1.set_xlabel("Parameters", fontsize=12)
ax1.set_ylabel("Absolute SRC Value", fontsize=12)
ax2.set_ylabel("Actual SRC Value", fontsize=12)
plt.title("Top 10 Sensitive Parameters (by SRC)", fontsize=16)

# 添加数值标签
for i, (index, row) in enumerate(top_sensitive.iterrows()):
    ax1.text(i, row["SRC_Abs"] + 0.02, f"{row['SRC_Abs']:.2f}",
             ha='center', va='bottom', fontsize=9)
    ax2.text(i, row["SRC"], f"{row['SRC']:.2f}{row['SRC_Sig']}",
             ha='center', va='bottom' if row["SRC"] >= 0 else 'top', fontsize=9)

# 合并图例
lines, labels = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax2.legend(lines + lines2, labels + labels2, loc='upper right')

plt.xticks(rotation=45, ha='right')
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "top_sensitive_parameters.png"), dpi=300)
plt.close()

print("分析完成!")
print(f"结果保存至: {EXCEL_PATH}")
print(f"图表保存至: {OUTPUT_DIR}")
print(f"响应曲线保存至: {PLOT_DIR}")
print(f"热力图保存至: {HEATMAP_DIR}")
print(f"分布图保存至: {DISTRIBUTION_DIR}")