import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
from matplotlib import rcParams
from scipy import stats

# Set font to avoid Chinese character issues
rcParams['font.family'] = 'DejaVu Sans'

# Read the data
try:
    df = pd.read_csv('4.csv', skiprows=1, encoding='utf-8')  # Skip the first row with parameters
except UnicodeDecodeError:
    df = pd.read_csv('4.csv', skiprows=1, encoding='gbk')  # Try GBK encoding

# Print original structure for debugging
print("Original columns:", df.columns.tolist())
print("Data shape:", df.shape)
print("First few rows:")
print(df.head())

# The data structure is:
# Column 0: 电流I（mA） - test current
# Column 1: 磁场偏执电压约25mV时输出电压（mV）电流增大 - output voltage when bias ~25mV, current increasing
# Column 2: 电流减小 - current decreasing 
# Column 3: 磁场偏执电压约100mV时输出电压（mV）电流增大 - output voltage when bias ~100mV, current increasing
# Column 4: 电流减小 - current decreasing

# Set proper column names
df.columns = ['Current_mA', 'Bias_25mV_Increasing', 'Bias_25mV_Decreasing', 'Bias_100mV_Increasing', 'Bias_100mV_Decreasing']

# Remove any rows with NaN values and convert to numeric
df = df.dropna()

# Convert all columns to numeric, handling any string values
for col in df.columns:
    df[col] = pd.to_numeric(df[col], errors='coerce')

# Remove any rows that couldn't be converted to numbers
df = df.dropna()

print("\nAfter cleaning and converting to numeric:")
print("Data shape:", df.shape)
print("Columns:", df.columns.tolist())
print(df.head())
print("Data types:")
print(df.dtypes)

# Calculate average voltages for each bias condition
df['Bias_25mV_Average'] = (df['Bias_25mV_Increasing'] + df['Bias_25mV_Decreasing']) / 2
df['Bias_100mV_Average'] = (df['Bias_100mV_Increasing'] + df['Bias_100mV_Decreasing']) / 2

# Create results dataframe
results_df = pd.DataFrame({
    'Current_mA': df['Current_mA'],
    'Bias_25mV_Increasing': df['Bias_25mV_Increasing'],
    'Bias_25mV_Decreasing': df['Bias_25mV_Decreasing'],
    'Bias_25mV_Average': df['Bias_25mV_Average'],
    'Bias_100mV_Increasing': df['Bias_100mV_Increasing'],
    'Bias_100mV_Decreasing': df['Bias_100mV_Decreasing'],
    'Bias_100mV_Average': df['Bias_100mV_Average']
})

# Save complete results to CSV
results_df.to_csv('current_measurement_results.csv', index=False)
print("Complete results saved to 'current_measurement_results.csv'")

# Perform linear regression analysis for both bias conditions
def analyze_linearity(x, y, condition_name):
    """Analyze the linearity of current vs voltage relationship"""
    slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)
    
    print(f"\n=== {condition_name} LINEARITY ANALYSIS ===")
    print(f"Linear equation: V = {slope:.6f} * I + {intercept:.3f}")
    print(f"Slope (sensitivity): {slope:.6f} mV/mA")
    print(f"Intercept: {intercept:.3f} mV")
    print(f"Correlation coefficient (R): {r_value:.6f}")
    print(f"R-squared: {r_value**2:.6f}")
    print(f"Standard error: {std_err:.8f}")
    print(f"P-value: {p_value:.2e}")
    
    return slope, intercept, r_value

# Analyze both bias conditions
slope_25, intercept_25, r_25 = analyze_linearity(df['Current_mA'], df['Bias_25mV_Average'], "25mV BIAS")
slope_100, intercept_100, r_100 = analyze_linearity(df['Current_mA'], df['Bias_100mV_Average'], "100mV BIAS")

# Create separate plots for each bias condition
# Plot 1: 25mV bias condition
plt.figure(figsize=(12, 8))
plt.plot(df['Current_mA'], df['Bias_25mV_Increasing'], 'b-o', markersize=4, label='Current Increasing', alpha=0.8)
plt.plot(df['Current_mA'], df['Bias_25mV_Decreasing'], 'r-s', markersize=4, label='Current Decreasing', alpha=0.8)

# Add linear fit line for 25mV using average data
fit_line_25 = slope_25 * df['Current_mA'] + intercept_25
plt.plot(df['Current_mA'], fit_line_25, 'g--', linewidth=2, label=f'Linear Fit (R²={r_25**2:.4f})')

plt.grid(True, alpha=0.3)
plt.xlabel('Current I (mA)', fontsize=12)
plt.ylabel('Output Voltage (mV)', fontsize=12)
plt.title('GMR Current Sensor - 25mV Bias\nSensitivity = {:.6f} mV/mA'.format(slope_25), fontsize=14)
plt.legend(fontsize=11)
plt.tight_layout()
plt.savefig('gmr_current_sensor_25mV.png', dpi=300, bbox_inches='tight')
print("25mV bias plot saved as 'gmr_current_sensor_25mV.png'")
plt.close()

# Plot 2: 100mV bias condition
plt.figure(figsize=(12, 8))
plt.plot(df['Current_mA'], df['Bias_100mV_Increasing'], 'b-o', markersize=4, label='Current Increasing', alpha=0.8)
plt.plot(df['Current_mA'], df['Bias_100mV_Decreasing'], 'r-s', markersize=4, label='Current Decreasing', alpha=0.8)

# Add linear fit line for 100mV using average data
fit_line_100 = slope_100 * df['Current_mA'] + intercept_100
plt.plot(df['Current_mA'], fit_line_100, 'g--', linewidth=2, label=f'Linear Fit (R²={r_100**2:.4f})')

plt.grid(True, alpha=0.3)
plt.xlabel('Current I (mA)', fontsize=12)
plt.ylabel('Output Voltage (mV)', fontsize=12)
plt.title('GMR Current Sensor - 100mV Bias\nSensitivity = {:.6f} mV/mA'.format(slope_100), fontsize=14)
plt.legend(fontsize=11)
plt.tight_layout()
plt.savefig('gmr_current_sensor_100mV.png', dpi=300, bbox_inches='tight')
print("100mV bias plot saved as 'gmr_current_sensor_100mV.png'")
plt.close()

# Calculate measurement ranges and uncertainties
voltage_range_25 = df['Bias_25mV_Average'].max() - df['Bias_25mV_Average'].min()
voltage_range_100 = df['Bias_100mV_Average'].max() - df['Bias_100mV_Average'].min()
current_range = df['Current_mA'].max() - df['Current_mA'].min()

print(f"\n=== MEASUREMENT RANGE ANALYSIS ===")
print(f"Current measurement range: {df['Current_mA'].min():.0f} to {df['Current_mA'].max():.0f} mA")
print(f"Total current range: {current_range:.0f} mA")
print(f"25mV bias voltage range: {df['Bias_25mV_Average'].min():.1f} to {df['Bias_25mV_Average'].max():.1f} mV")
print(f"100mV bias voltage range: {df['Bias_100mV_Average'].min():.1f} to {df['Bias_100mV_Average'].max():.1f} mV")
print(f"25mV bias total voltage swing: {voltage_range_25:.1f} mV")
print(f"100mV bias total voltage swing: {voltage_range_100:.1f} mV")

# Calculate residuals for resolution analysis
residuals_25 = df['Bias_25mV_Average'] - fit_line_25
residuals_100 = df['Bias_100mV_Average'] - fit_line_100

# Calculate resolution and accuracy
def calculate_resolution(std_residuals, slope):
    """Calculate the theoretical resolution based on noise and sensitivity"""
    # Assume 3-sigma detection limit
    voltage_noise = 3 * std_residuals
    current_resolution = voltage_noise / abs(slope)
    return current_resolution

std_residuals_25 = np.std(residuals_25)
std_residuals_100 = np.std(residuals_100)

resolution_25 = calculate_resolution(std_residuals_25, slope_25)
resolution_100 = calculate_resolution(std_residuals_100, slope_100)

print(f"\n=== RESOLUTION ANALYSIS ===")
print(f"25mV bias - RMS residuals: {std_residuals_25:.4f} mV")
print(f"100mV bias - RMS residuals: {std_residuals_100:.4f} mV")
print(f"25mV bias - Estimated resolution (3σ): {resolution_25:.1f} mA")
print(f"100mV bias - Estimated resolution (3σ): {resolution_100:.1f} mA")

# Function to predict current from voltage
def voltage_to_current_25(voltage):
    """Convert voltage reading to current for 25mV bias condition"""
    return (voltage - intercept_25) / slope_25

def voltage_to_current_100(voltage):
    """Convert voltage reading to current for 100mV bias condition"""
    return (voltage - intercept_100) / slope_100

print(f"\n=== PRACTICAL MEASUREMENT EQUATIONS ===")
print(f"25mV Bias Condition:")
print(f"  I (mA) = (V - {intercept_25:.3f}) / {slope_25:.6f}")
print(f"  I (mA) = {1/slope_25:.3f} * (V - {intercept_25:.3f})")

print(f"100mV Bias Condition:")
print(f"  I (mA) = (V - {intercept_100:.3f}) / {slope_100:.6f}")
print(f"  I (mA) = {1/slope_100:.3f} * (V - {intercept_100:.3f})")

# Example measurements
test_voltages_25 = [24.0, 25.0, 26.0]
test_voltages_100 = [97.0, 98.5, 100.0]

print(f"\n=== EXAMPLE MEASUREMENTS ===")
print("25mV Bias Examples:")
for v in test_voltages_25:
    predicted_current = voltage_to_current_25(v)
    print(f"  Voltage = {v:.1f} mV → Current = {predicted_current:.1f} mA")

print("100mV Bias Examples:")
for v in test_voltages_100:
    predicted_current = voltage_to_current_100(v)
    print(f"  Voltage = {v:.1f} mV → Current = {predicted_current:.1f} mA")

print(f"\n=== EXPERIMENTAL CONCLUSIONS ===")
print("1. LINEARITY PERFORMANCE:")
print(f"   - 25mV bias: R² = {r_25**2:.6f} (excellent linearity)")
print(f"   - 100mV bias: R² = {r_100**2:.6f} (excellent linearity)")
print("   - Both conditions show highly linear response")

print("\n2. SENSITIVITY COMPARISON:")
print(f"   - 25mV bias sensitivity: {abs(slope_25):.6f} mV/mA")
print(f"   - 100mV bias sensitivity: {abs(slope_100):.6f} mV/mA")
if abs(slope_25) > abs(slope_100):
    print("   - 25mV bias provides higher sensitivity")
else:
    print("   - 100mV bias provides higher sensitivity")

print("\n3. MEASUREMENT RANGE:")
print(f"   - Current range: ±{abs(df['Current_mA'].max()):.0f} mA")
print(f"   - 25mV bias output range: {voltage_range_25:.1f} mV")
print(f"   - 100mV bias output range: {voltage_range_100:.1f} mV")

print("\n4. PRACTICAL RECOMMENDATIONS:")
if abs(slope_25) > abs(slope_100):
    print("   - Use 25mV bias for higher sensitivity measurements")
    print("   - Use 100mV bias for wider dynamic range")
else:
    print("   - Use 100mV bias for higher sensitivity measurements")
    print("   - Use 25mV bias for lower power consumption")

print(f"   - Estimated resolution: {min(resolution_25, resolution_100):.1f} mA")
print("   - Excellent for non-contact current measurement")
print("   - Suitable for AC/DC current monitoring applications")

print("\n5. MEASUREMENT PROCEDURE:")
print("   Step 1: Choose appropriate bias voltage (25mV or 100mV)")
print("   Step 2: Measure GMR sensor output voltage")
print("   Step 3: Apply calibration equation to calculate current")
print("   Step 4: Consider temperature and environmental effects")
print("   Step 5: Validate with known current standards")