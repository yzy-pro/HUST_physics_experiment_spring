import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
import os

# 读取CSV文件
# 获取当前脚本所在目录
script_dir = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(script_dir, '3.csv')
data = pd.read_csv(csv_path)

# 提取数据
R_set = data['R_set(k\\Omega)'].values
R_measured = data['R_measured(k\\Omega)'].values

# Linear proportional fitting (y = kx, forced through origin)
# Using least squares method to calculate slope k = sum(x*y) / sum(x^2)
slope = np.sum(R_set * R_measured) / np.sum(R_set**2)

# Calculate correlation coefficient
correlation = np.corrcoef(R_set, R_measured)[0, 1]

# Calculate R² value
y_pred = slope * R_set
ss_res = np.sum((R_measured - y_pred)**2)
ss_tot = np.sum((R_measured - np.mean(R_measured))**2)
r_squared = 1 - (ss_res / ss_tot)

print(f"Linear proportional fitting results:")
print(f"Fitting line equation: y = {slope:.6f}x")
print(f"Slope k = {slope:.6f}")
print(f"Correlation coefficient r = {correlation:.6f}")
print(f"R-squared = {r_squared:.6f}")

# Plot scatter plot and fitting line
plt.figure(figsize=(10, 8))
plt.scatter(R_set, R_measured, color='blue', alpha=0.7, label='Experimental data')
x_line = np.linspace(0, max(R_set), 100)
y_line = slope * x_line
plt.plot(x_line, y_line, 'r-', linewidth=2, label=f'Fitting line: y = {slope:.6f}x')

plt.xlabel('R_set (kΩ)')
plt.ylabel('R_measured (kΩ)')
plt.title('Resistance Measurement: Set vs Measured Resistance')
plt.legend()
plt.grid(True, alpha=0.3)
plt.xlim(0, None)
plt.ylim(0, None)
plt.tight_layout()

# Save the plot
plt.savefig('resistance_fitting.png', dpi=300, bbox_inches='tight')
plt.show()

# Calculate residual analysis
residuals = R_measured - slope * R_set
print(f"\nResidual analysis:")
print(f"Mean residual: {np.mean(residuals):.6f}")
print(f"Standard deviation of residuals: {np.std(residuals):.6f}")
print(f"Maximum absolute residual: {np.max(np.abs(residuals)):.6f}")