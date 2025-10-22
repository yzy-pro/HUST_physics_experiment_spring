# U_s = 3.002V, R_a = 1000\Omega, R_b  = 1000\Omega, R_n = 57.3\Omega, 
# 根据公式 R_x = R_n + \frac{4 U_0 R_n}{U_s}计算R_x,填入表格
# 绘制R_x与t的关系图像（图中不要使用中文字符），给出拟合直线参数
# 根据公式 R_x = R_0(1+\alpha t),取R_0 = 50\Omega,利用最小二乘法计算\alpha
# 取\alpha参考值0.004280，分析相对误差

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

# 给定参数
U_s = 3.002  # V
R_a = 1000   # Ω
R_b = 1000   # Ω
R_n = 57.3   # Ω
R_0 = 50     # Ω
alpha_ref = 0.004280  # 参考值

# 读取CSV文件
df = pd.read_csv('./1.csv')

# 计算R_x
# R_x = R_n + (4 * U_0 * R_n) / U_s
# 注意：U_0在CSV中单位是mV，需要转换为V
df['U_0(V)'] = df['U_0(MV)'] / 1000  # 转换为V
df['R_x(Ω)'] = R_n + (4 * df['U_0(V)'] * R_n) / U_s

# 保存更新后的表格
df_output = df[['t(摄氏度）', 'U_0(MV)', 'R_x(Ω)']].copy()
df_output.to_csv('1.csv', index=False)

print("Updated data:")
print(df_output)
print("\n")

# 提取t和R_x数据（排除空值）
t = df['t(摄氏度）'].dropna().values
R_x = df['R_x(Ω)'].dropna().values

# 线性拟合 R_x = a + b*t
slope, intercept, r_value, p_value, std_err = stats.linregress(t, R_x)

print(f"Linear fitting: R_x = {intercept:.4f} + {slope:.4f} * t")
print(f"Correlation coefficient (r): {r_value:.6f}")
print(f"R-squared: {r_value**2:.6f}")
print(f"Standard error: {std_err:.6f}\n")

# 绘制图像
plt.figure(figsize=(10, 6))
plt.scatter(t, R_x, color='blue', label='Experimental data', s=50)
plt.plot(t, intercept + slope * t, 'r-', label=f'R_x = {intercept:.2f} + {slope:.4f}t, r = {r_value:.4f}')
plt.xlabel('Temperature t (Celsius)', fontsize=12)
plt.ylabel('Resistance R_x (Ohm)', fontsize=12)
plt.title('Resistance vs Temperature', fontsize=14)
plt.legend(fontsize=10)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('R_x_vs_t.png', dpi=300)
plt.show()

print("Figure saved as 'R_x_vs_t.png'\n")

# 使用最小二乘法计算α
# R_x = R_0(1 + α*t) = R_0 + R_0*α*t
# 对比 R_x = intercept + slope*t
# 可得: R_0*α = slope
alpha_calculated = slope / R_0

print(f"Calculated alpha: {alpha_calculated:.6f}")
print(f"Reference alpha: {alpha_ref:.6f}")

# 计算相对误差
relative_error = abs(alpha_calculated - alpha_ref) / alpha_ref * 100

print(f"Relative error: {relative_error:.2f}%")