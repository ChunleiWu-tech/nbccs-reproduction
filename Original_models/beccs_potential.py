import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import truncnorm, gaussian_kde
import os
from datetime import datetime
import statsmodels.api as sm  # 新增统计模型库

# ================= 配置设置 =================
OUTPUT_FOLDER = "./beccs_carbon_output"
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

plt.rcParams.update({
    'font.family': 'Arial',
    'font.size': 12,
    'axes.titlesize': 14,
    'axes.labelsize': 12,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10
})
sns.set_style("whitegrid")

# ================= 模拟参数 =================
N = 10000  # Monte Carlo 次数
CARBON_FACTOR = 3.67  # tC → tCO₂

# ===== 生物质产量参数（三角分布 low, mode, high） =====
yield_params = {
    "Rice": (0.7483 * 0.91 * 0.8, 0.7483 * 0.8, 0.7483 * 1.056 * 0.8),
    "Wheat": (0.6434 * 0.79 * 0.8, 0.6434 * 0.8, 0.6434 * 1.13 * 0.8),
    "Corn": (1.4373 * 0.71 * 0.8, 1.4373 * 0.8, 1.4373 * 1.41 * 0.8),
    "Other_Crop": (0.7122 * 0.85 * 0.8, 0.7122 * 0.8, 0.7122 * 1.15 * 0.8),
    "Forestry": (1.172 * 0.75, 1.172 * 1.11 * 0.75, 1.172 * 2.92 * 0.75)
}


# ===== 含碳率 β（截断正态分布采样） =====
def sample_beta(mu, std, low, high, size):
    a, b = (low - mu) / std, (high - mu) / std
    return truncnorm.rvs(a, b, loc=mu, scale=std, size=size)


carbon_straw = sample_beta(0.45, 0.015, 0.42, 0.48, N)
carbon_forest = sample_beta(0.47, 0.015, 0.44, 0.50, N)


# ===== 捕集效率 η（截断正态分布采样） =====
def sample_capture_rate(mu=0.90, std=0.025, low=0.85, high=0.95, size=N):
    a, b = (low - mu) / std, (high - mu) / std
    return truncnorm.rvs(a, b, loc=mu, scale=std, size=size)


eta = sample_capture_rate()

# ===== 产量采样：对每种生物质做三角分布采样 =====
yield_samples = {}
for name, (low, mode, high) in yield_params.items():
    yield_samples[name] = np.random.triangular(low, mode, high, size=N)

# ===== 蒙特卡洛模拟主程序 =====
results = pd.DataFrame({
    "Capture_Efficiency": eta
})
co2_columns = []

for name in yield_params:
    β = carbon_straw if name != "Forestry" else carbon_forest
    S = β * eta
    Y = yield_samples[name]
    CO2 = Y * S * CARBON_FACTOR

    results[f"{name}_Yield"] = Y
    results[f"{name}_Beta"] = β
    results[f"{name}_S"] = S
    results[f"{name}_CO2"] = CO2
    co2_columns.append(f"{name}_CO2")

# ===== 总封存 CO₂ =====
results["Total_CO2"] = results[co2_columns].sum(axis=1)

# ===== 描述统计 =====
summary = results["Total_CO2"].describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95])
summary = summary[["mean", "std", "min", "5%", "25%", "50%", "75%", "95%", "max"]]

# ===== 各原料平均封存量 =====
means = {name: results[f"{name}_CO2"].mean() for name in yield_params}
means["Total_CO2"] = results["Total_CO2"].mean()

# ================= SRC 敏感性分析 =================
# 准备输入变量：捕集效率和所有生物质的产量与含碳率
input_columns = ["Capture_Efficiency"]
for name in yield_params:
    input_columns.append(f"{name}_Yield")
    input_columns.append(f"{name}_Beta")

# 标准化输入和输出变量
X = results[input_columns]
y = results["Total_CO2"]

# 标准化处理
X_std = (X - X.mean()) / X.std()
y_std = (y - y.mean()) / y.std()

# 执行多元线性回归
model = sm.OLS(y_std, sm.add_constant(X_std))
results_src = model.fit()

# 提取标准化回归系数（排除常数项）
src_coeffs = results_src.params.iloc[1:].sort_values(key=abs, ascending=False)
src_results = pd.DataFrame({
    "Variable": src_coeffs.index,
    "SRC": src_coeffs.values,
    "Absolute_SRC": np.abs(src_coeffs.values)
})

# ================= 输出到 Excel =================
excel_path = os.path.join(OUTPUT_FOLDER, "BECCS_results.xlsx")
with pd.ExcelWriter(excel_path) as writer:
    # 1. Summary Statistics
    stats_df = pd.DataFrame({
        "Statistic": ["Mean", "Std Dev", "Min", "5%", "25%", "Median", "75%", "95%", "Max"],
        "Value (Billion Tons)": [
            summary["mean"], summary["std"], summary["min"],
            summary["5%"], summary["25%"], summary["50%"],
            summary["75%"], summary["95%"], summary["max"]
        ]
    })
    stats_df.to_excel(writer, sheet_name="Summary Statistics", index=False)

    # 2. Detailed Results
    results[co2_columns + ["Total_CO2"]].to_excel(writer, sheet_name="Detailed Results", index=False)

    # 3. Biomass Contribution
    contribution_df = pd.DataFrame({
        "Biomass Type": list(means.keys()),
        "Average CO2 Storage (Billion Tons)": list(means.values())
    })
    contribution_df["Percentage"] = (contribution_df["Average CO2 Storage (Billion Tons)"]
                                     / means["Total_CO2"] * 100)
    contribution_df.to_excel(writer, sheet_name="Biomass Contribution", index=False)

    # 4. Histogram Data
    hist_vals, bin_edges = np.histogram(results["Total_CO2"], bins=50)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    hist_df = pd.DataFrame({
        "Bin_Lower": bin_edges[:-1],
        "Bin_Upper": bin_edges[1:],
        "Bin_Center": bin_centers,
        "Frequency": hist_vals
    })
    hist_df.to_excel(writer, sheet_name="Histogram Data", index=False)

    # 5. KDE Data
    kde = gaussian_kde(results["Total_CO2"])
    x_vals = np.linspace(results["Total_CO2"].min(), results["Total_CO2"].max(), 500)
    kde_df = pd.DataFrame({
        "CO2_Storage": x_vals,
        "KDE_Density": kde(x_vals)
    })
    kde_df.to_excel(writer, sheet_name="KDE Data", index=False)

    # 6. SRC 敏感性分析结果（新增）
    src_results.to_excel(writer, sheet_name="SRC Sensitivity", index=False)

# ================= 可视化 =================
# 1. 分布图
plt.figure(figsize=(12, 8))
ax = sns.histplot(results["Total_CO2"], bins=50, kde=False,
                  edgecolor="white", color="#1f77b4", alpha=0.7)
sns.kdeplot(results["Total_CO2"], color="darkred", linewidth=2, label="KDE Curve")

stats_lines = {
    "Mean": summary["mean"],
    "Median": summary["50%"],
    "5%": summary["95%"],
    "95%": summary["95%"]
}
for label, v in stats_lines.items():
    plt.axvline(v, linestyle="--", linewidth=1.5, label=f"{label}: {v:.2f}")

plt.title("BECCS Carbon Storage Potential Distribution", fontsize=16, pad=20)
plt.xlabel("Total CO₂ Storage (Billion Tons)", fontsize=12)
plt.ylabel("Frequency", fontsize=12)
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_FOLDER, "beccs_distribution.png"), dpi=300)
plt.close()

# 2. 生物质贡献图
contrib = contribution_df[contribution_df["Biomass Type"] != "Total_CO2"]
contrib = contrib.sort_values("Average CO2 Storage (Billion Tons)", ascending=False)

plt.figure(figsize=(10, 6))
sns.barplot(x="Biomass Type", y="Average CO2 Storage (Billion Tons)",
            data=contrib, edgecolor="grey", alpha=0.8)
for i, row in contrib.iterrows():
    plt.text(i, row["Average CO2 Storage (Billion Tons)"] + 0.05,
             f"{row['Average CO2 Storage (Billion Tons)']:.2f}",
             ha='center', va='bottom')
plt.title("BECCS CO₂ Storage by Biomass Type", fontsize=14)
plt.xlabel("Biomass Type", fontsize=12)
plt.ylabel("CO₂ Storage (Billion Tons)", fontsize=12)
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_FOLDER, "beccs_contribution.png"), dpi=300)
plt.close()

# 3. SRC 敏感性分析图（新增）
plt.figure(figsize=(12, 8))
src_sorted = src_results.sort_values("Absolute_SRC", ascending=False)
colors = ['#1f77b4' if x > 0 else '#d62728' for x in src_sorted["SRC"]]

bars = plt.barh(
    src_sorted["Variable"],
    src_sorted["Absolute_SRC"],
    color=colors,
    edgecolor='black',
    alpha=0.8
)

# 添加系数值标签
for i, bar in enumerate(bars):
    width = bar.get_width()
    label_x = width if width > 0 else 0.01
    plt.text(
        label_x, bar.get_y() + bar.get_height() / 2,
        f"{src_sorted.iloc[i]['SRC']:.3f}",
        ha='left' if width < max(src_sorted["Absolute_SRC"]) / 10 else 'right',
        va='center',
        fontsize=10
    )

plt.title("Sensitivity Analysis: Standardized Regression Coefficients (SRC)", fontsize=16)
plt.xlabel("Absolute Value of SRC", fontsize=12)
plt.ylabel("Input Variables", fontsize=12)
plt.xlim(0, src_sorted["Absolute_SRC"].max() * 1.1)
plt.grid(axis='x', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_FOLDER, "beccs_src_sensitivity.png"), dpi=300)
plt.close()

print("✅ BECCS 模拟完成，结果已保存到:", OUTPUT_FOLDER)
print("Excel 文件:", excel_path)
print("图像文件: beccs_distribution.png, beccs_contribution.png, beccs_src_sensitivity.png")