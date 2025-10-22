import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend to avoid Qt issues
import matplotlib.pyplot as plt
import numpy as np

# Read the CSV file manually to handle formatting issues
data = []
with open('2.csv', 'r', encoding='utf-8') as file:
    lines = file.readlines()
    
    # Skip the header line and comment lines
    for line in lines[1:]:
        line = line.strip().rstrip(',')
        # Skip empty lines and comment lines
        if line and not line.startswith('#'):
            parts = line.split(',')
            if len(parts) >= 2:  # Ensure we have at least 2 columns
                try:
                    time_val = float(parts[0])
                    disk_c_temp = float(parts[1])
                    data.append([time_val, disk_c_temp])
                except ValueError:
                    continue  # Skip lines that can't be converted to numbers

# Create DataFrame from cleaned data
df = pd.DataFrame(data, columns=['Time_s', 'Disk_C_Temp_C'])

# Perform least squares linear fitting
x = df['Time_s'].values
y = df['Disk_C_Temp_C'].values

# Calculate least squares fit: y = ax + b
n = len(x)
sum_x = np.sum(x)
sum_y = np.sum(y)
sum_xy = np.sum(x * y)
sum_x2 = np.sum(x * x)

# Calculate slope (a) and intercept (b)
a = (n * sum_xy - sum_x * sum_y) / (n * sum_x2 - sum_x * sum_x)
b = (sum_y - a * sum_x) / n

# Generate fitted line
x_fit = np.linspace(x.min(), x.max(), 100)
y_fit = a * x_fit + b

# Calculate R-squared (coefficient of determination)
y_mean = np.mean(y)
ss_tot = np.sum((y - y_mean) ** 2)
ss_res = np.sum((y - (a * x + b)) ** 2)
r_squared = 1 - (ss_res / ss_tot)

# Create the plot
plt.figure(figsize=(12, 8))

# Plot the cooling curve and fitted line
plt.plot(df['Time_s'], df['Disk_C_Temp_C'], 'bo', label='Experimental Data', markersize=6)
plt.plot(x_fit, y_fit, 'r-', label=f'Linear Fit: y = {a:.4f}x + {b:.2f}', linewidth=2)

# Customize the plot
plt.xlabel('Time (s)', fontsize=14)
plt.ylabel('Temperature (°C)', fontsize=14)
plt.title('Disk C Cooling Curve', fontsize=16, fontweight='bold')
plt.legend(fontsize=12)
plt.grid(True, alpha=0.3)

# Set axis limits with some padding
plt.xlim(-30, max(df['Time_s']) + 30)
plt.ylim(min(df['Disk_C_Temp_C']) - 1, max(df['Disk_C_Temp_C']) + 1)

# Add some styling
plt.tight_layout()

# Save the plot
plt.savefig('cooling_curve.png', dpi=300, bbox_inches='tight')
print("Plot saved as 'cooling_curve.png'")

# Print some basic statistics
print("Data Summary:")
print(f"Time range: {df['Time_s'].min():.0f} - {df['Time_s'].max():.0f} seconds")
print("\nDisk C Temperature:")
print(f"  Initial: {df['Disk_C_Temp_C'].iloc[0]:.1f}°C")
print(f"  Final: {df['Disk_C_Temp_C'].iloc[-1]:.1f}°C")
print(f"  Temperature drop: {df['Disk_C_Temp_C'].iloc[0] - df['Disk_C_Temp_C'].iloc[-1]:.1f}°C")
print(f"  Maximum: {df['Disk_C_Temp_C'].max():.1f}°C")
print(f"  Minimum: {df['Disk_C_Temp_C'].min():.1f}°C")
print(f"  Average: {df['Disk_C_Temp_C'].mean():.1f}°C")

# Calculate cooling rate
time_diff = df['Time_s'].max() - df['Time_s'].min()
temp_diff = df['Disk_C_Temp_C'].iloc[0] - df['Disk_C_Temp_C'].iloc[-1]
cooling_rate = temp_diff / time_diff * 60  # °C per minute
print(f"  Average cooling rate: {cooling_rate:.2f}°C/min")

# Print least squares fitting results
print(f"\nLeast Squares Linear Fit:")
print(f"  Equation: T = {a:.6f}t + {b:.2f}")
print(f"  Slope: {a:.6f} °C/s")
print(f"  Intercept: {b:.2f} °C")
print(f"  R-squared: {r_squared:.4f}")
print(f"  Correlation coefficient: {np.sqrt(r_squared):.4f}")

# Calculate standard error
residuals = y - (a * x + b)
std_error = np.sqrt(np.sum(residuals**2) / (n - 2))
print(f"  Standard error: {std_error:.3f} °C")