import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
import os

# 读取CSV文件
# 获取当前脚本所在目录
script_dir = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(script_dir, '5.csv')
data = pd.read_csv(csv_path)

# 提取数据
I_set = data['I_set(mA)'].values
I_measured = data['I_measured(mA)'].values

# Linear proportional fitting (y = kx, forced through origin)
# Using least squares method to calculate slope k = sum(x*y) / sum(x^2)
slope = np.sum(I_set * I_measured) / np.sum(I_set**2)

# Calculate correlation coefficient
correlation = np.corrcoef(I_set, I_measured)[0, 1]

# Calculate R² value
y_pred = slope * I_set
ss_res = np.sum((I_measured - y_pred)**2)
ss_tot = np.sum((I_measured - np.mean(I_measured))**2)
r_squared = 1 - (ss_res / ss_tot)

print(f"Linear proportional fitting results:")
print(f"Fitting line equation: y = {slope:.6f}x")
print(f"Slope k = {slope:.6f}")
print(f"Correlation coefficient r = {correlation:.6f}")
print(f"R-squared = {r_squared:.6f}")

# Plot scatter plot and fitting line
plt.figure(figsize=(10, 8))
plt.scatter(I_set, I_measured, color='blue', alpha=0.7, label='Experimental data')
x_line = np.linspace(0, max(I_set), 100)
y_line = slope * x_line
plt.plot(x_line, y_line, 'r-', linewidth=2, label=f'Fitting line: y = {slope:.6f}x')

plt.xlabel('I_set (mA)')
plt.ylabel('I_measured (mA)')
plt.title('AC Current Measurement: Set vs Measured Current')
plt.legend()
plt.grid(True, alpha=0.3)
plt.xlim(0, None)
plt.ylim(0, None)
plt.tight_layout()

# Save the plot
plt.savefig('ac_current_fitting.png', dpi=300, bbox_inches='tight')
plt.show()

# Calculate residual analysis
residuals = I_measured - slope * I_set
print(f"\nResidual analysis:")
print(f"Mean residual: {np.mean(residuals):.6f}")
print(f"Standard deviation of residuals: {np.std(residuals):.6f}")
print(f"Maximum absolute residual: {np.max(np.abs(residuals)):.6f}")
