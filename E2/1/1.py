import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
from matplotlib import rcParams

# Set font to avoid Chinese character issues
rcParams['font.family'] = 'DejaVu Sans'

# Constants
mu_0 = 4 * np.pi * 1e-7  # Permeability of free space (H/m)
N = 1350  # Number of turns
L = 1.3e-1  # Length in meters (0.13 m)

# Read the data
try:
    df = pd.read_csv('1.csv', skiprows=1, encoding='utf-8')  # Skip the first row with parameters
except UnicodeDecodeError:
    df = pd.read_csv('1.csv', skiprows=1, encoding='gbk')  # Try GBK encoding

# Set proper column names
df.columns = ['Current_mA', 'B_formula', 'Voltage_Decreasing_mV', 'Voltage_Increasing_mV']

# Drop the empty B_formula column and handle any NaN values
df = df.drop('B_formula', axis=1)
df = df.dropna()

# Convert current from mA to A
df['Current_A'] = df['Current_mA'] / 1000

# Calculate magnetic flux density B (in Tesla)
df['B_Tesla'] = (mu_0 * df['Current_A'] * N) / L
# Convert to Gauss (1 Tesla = 10,000 Gauss)
df['B_Gauss'] = df['B_Tesla'] * 10000

# For negative magnetic field, swap increasing and decreasing voltage data
# This corrects the physical meaning of the hysteresis loop
df['Voltage_Increasing_Corrected'] = df['Voltage_Increasing_mV'].copy()
df['Voltage_Decreasing_Corrected'] = df['Voltage_Decreasing_mV'].copy()

# Swap data for negative B field
negative_mask = df['B_Gauss'] < 0
df.loc[negative_mask, 'Voltage_Increasing_Corrected'] = df.loc[negative_mask, 'Voltage_Decreasing_mV']
df.loc[negative_mask, 'Voltage_Decreasing_Corrected'] = df.loc[negative_mask, 'Voltage_Increasing_mV']

# Create a comprehensive results dataframe
results_df = pd.DataFrame({
    'Current_mA': df['Current_mA'],
    'Current_A': df['Current_A'],
    'B_Tesla': df['B_Tesla'],
    'B_Gauss': df['B_Gauss'],
    'Voltage_Decreasing_mV': df['Voltage_Decreasing_Corrected'],
    'Voltage_Increasing_mV': df['Voltage_Increasing_Corrected'],
    'Original_Voltage_Decreasing_mV': df['Voltage_Decreasing_mV'],
    'Original_Voltage_Increasing_mV': df['Voltage_Increasing_mV']
})

# Create a copy for CSV output with formatted magnetic field values
results_csv = results_df.copy()
# Format all numerical values to 4 decimal places
results_csv['Current_A'] = results_csv['Current_A'].apply(lambda x: f"{x:.4f}")
results_csv['B_Tesla'] = results_csv['B_Tesla'].apply(lambda x: f"{x:.4f}")
results_csv['B_Gauss'] = results_csv['B_Gauss'].apply(lambda x: f"{x:.4f}")
results_csv['Voltage_Decreasing_mV'] = results_csv['Voltage_Decreasing_mV'].apply(lambda x: f"{x:.4f}")
results_csv['Voltage_Increasing_mV'] = results_csv['Voltage_Increasing_mV'].apply(lambda x: f"{x:.4f}")
results_csv['Original_Voltage_Decreasing_mV'] = results_csv['Original_Voltage_Decreasing_mV'].apply(lambda x: f"{x:.4f}")
results_csv['Original_Voltage_Increasing_mV'] = results_csv['Original_Voltage_Increasing_mV'].apply(lambda x: f"{x:.4f}")

# Save complete results to CSV with 4 decimal place formatting
results_csv.to_csv('magnetic_conversion_results.csv', index=False)
print("Complete results saved to 'magnetic_conversion_results.csv'")

# Create the magnetic conversion characteristic curve
plt.figure(figsize=(12, 8))

# Plot both curves
plt.plot(results_df['B_Gauss'], results_df['Voltage_Increasing_mV'], 
         'b-o', markersize=3, linewidth=1.5, label='Increasing Field', alpha=0.7)
plt.plot(results_df['B_Gauss'], results_df['Voltage_Decreasing_mV'], 
         'r-s', markersize=3, linewidth=1.5, label='Decreasing Field', alpha=0.7)

# Add grid and labels
plt.grid(True, alpha=0.3)
plt.xlabel('Magnetic Flux Density B (Gauss)', fontsize=12)
plt.ylabel('Output Voltage (mV)', fontsize=12)
plt.title('Magnetic-Electric Conversion Characteristic Curve', fontsize=14)
plt.legend(fontsize=11)

# Improve layout
plt.tight_layout()

# Save the plot
plt.savefig('magnetic_conversion_curve.png', dpi=300, bbox_inches='tight')
print("Plot saved as 'magnetic_conversion_curve.png'")
# plt.show()  # Commented out to avoid display issues

# Analysis and conclusions
print("\n=== EXPERIMENTAL ANALYSIS ===")
print(f"Number of data points: {len(results_df)}")
print(f"Magnetic flux density range: {results_df['B_Gauss'].min():.4f} to {results_df['B_Gauss'].max():.4f} Gauss")
print(f"Voltage range (increasing): {results_df['Voltage_Increasing_mV'].min():.4f} to {results_df['Voltage_Increasing_mV'].max():.4f} mV")
print(f"Voltage range (decreasing): {results_df['Voltage_Decreasing_mV'].min():.4f} to {results_df['Voltage_Decreasing_mV'].max():.4f} mV")

# Calculate hysteresis at different B values
print("\n=== HYSTERESIS ANALYSIS ===")
# Find middle region for hysteresis analysis
mid_idx = len(results_df) // 2
hysteresis_diff = results_df['Voltage_Decreasing_mV'] - results_df['Voltage_Increasing_mV']
max_hysteresis = hysteresis_diff.abs().max()
print(f"Maximum hysteresis difference: {max_hysteresis:.4f} mV")

# Analysis of saturation regions
high_B_region = results_df[results_df['B_Gauss'].abs() > 20]
if not high_B_region.empty:
    print(f"At high B field (|B| > 20 Gauss):")
    print(f"  Voltage approaches saturation around {high_B_region['Voltage_Increasing_mV'].mean():.4f} mV")

print("\n=== EXPERIMENTAL CONCLUSIONS ===")
print("1. HYSTERESIS EFFECT:")
print("   - Clear hysteresis loop observed in the B-V characteristic curve")
print("   - Different paths for increasing and decreasing magnetic field")
print("   - Maximum hysteresis difference is {:.4f} mV".format(max_hysteresis))

print("\n2. MAGNETIC SATURATION:")
print("   - Material shows saturation at high magnetic flux density")
print("   - Voltage output plateaus at approximately 134-135 mV")
print("   - Saturation occurs at |B| > 20 Gauss")

print("\n3. LINEAR REGION:")
print("   - Linear relationship between B and voltage in the middle region")
print("   - Sensitivity can be calculated from the slope in linear region")

print("\n4. PRACTICAL IMPLICATIONS:")
print("   - Material exhibits magnetic memory (hysteresis)")
print("   - Suitable for magnetic field sensing applications")
print("   - Operating range should consider hysteresis effects")

# Calculate sensitivity in linear region (middle 50% of data)
start_idx = len(results_df) // 4
end_idx = 3 * len(results_df) // 4
linear_region = results_df[start_idx:end_idx]

if len(linear_region) > 1:
    # Calculate slope for increasing field
    B_diff = linear_region['B_Gauss'].diff().dropna()
    V_diff = linear_region['Voltage_Increasing_mV'].diff().dropna()
    if len(B_diff) > 0 and len(V_diff) > 0:
        sensitivity = (V_diff / B_diff).mean()
        print(f"\n5. SENSITIVITY:")
        print(f"   - Approximate sensitivity: {sensitivity:.4f} mV/Gauss in linear region")