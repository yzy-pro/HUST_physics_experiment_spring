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
U = 2  # Voltage (V)

# Read the data
try:
    df = pd.read_csv('3.csv', skiprows=1, encoding='utf-8')  # Skip the first row with parameters
except UnicodeDecodeError:
    df = pd.read_csv('3.csv', skiprows=1, encoding='gbk')  # Try GBK encoding

# Print original structure for debugging
print("Original columns:", df.columns.tolist())
print("Data shape:", df.shape)

# The data structure is the same as 2.csv:
# Column 0: 励磁电流I（mA） - exciting current
# Column 1: B=U0IH/L(Gs) - empty B field column  
# Column 2: 磁阻电流I（mA） - magnetoresistance current 1 (in mA)
# Column 3: R=2U/I（Ω） - empty resistance column 1
# Column 4: 磁阻电流I（mA）.1 - magnetoresistance current 2 (in mA)
# Column 5: R=2U/I（Ω）.1 - empty resistance column 2

df.columns = ['Current_mA', 'B_empty', 'I_magres_1_mA', 'R_1_empty', 'I_magres_2_mA', 'R_2_empty']

# Use the current values and calculate resistance
df = df[['Current_mA', 'I_magres_1_mA', 'I_magres_2_mA']].copy()
df.columns = ['Current_mA', 'I_magres_1_mA', 'I_magres_2_mA']

# Remove any rows with NaN values
df = df.dropna()

# Calculate resistance from current using R = 2U/I (U = 2V)
# Convert current from mA to A first
df['I_magres_1_A'] = df['I_magres_1_mA'] / 1000
df['I_magres_2_A'] = df['I_magres_2_mA'] / 1000

# Calculate resistance values
df['R_1_Ohm'] = 2 * U / df['I_magres_1_A']  # R = 2U/I
df['R_2_Ohm'] = 2 * U / df['I_magres_2_A']  # R = 2U/I

print("\nAfter cleaning and calculating resistance:")
print("Data shape:", df.shape)
print("Columns:", df.columns.tolist())
print("First few rows:")
print(df[['Current_mA', 'I_magres_1_mA', 'I_magres_2_mA', 'R_1_Ohm', 'R_2_Ohm']].head())

# Convert current from mA to A for magnetic field calculation
df['Current_A'] = df['Current_mA'] / 1000

# Calculate magnetic flux density B (in Tesla and Gauss)
df['B_Tesla'] = (mu_0 * df['Current_A'] * N) / L
df['B_Gauss'] = df['B_Tesla'] * 10000  # Convert to Gauss

# Round magnetic field values to 4 significant figures
df['B_Gauss_rounded'] = df['B_Gauss'].apply(lambda x: round(x, 4) if x != 0 else 0)

# For negative magnetic field, swap R_1 and R_2 measurements to maintain consistent field direction meaning
df['R_Increasing_Field'] = df['R_1_Ohm'].copy()
df['R_Decreasing_Field'] = df['R_2_Ohm'].copy()

# Swap data for negative B field to maintain consistent field direction meaning
negative_mask = df['B_Gauss'] < 0
df.loc[negative_mask, 'R_Increasing_Field'] = df.loc[negative_mask, 'R_2_Ohm']
df.loc[negative_mask, 'R_Decreasing_Field'] = df.loc[negative_mask, 'R_1_Ohm']

# Calculate average resistance using corrected values
df['R_avg_Ohm'] = (df['R_Increasing_Field'] + df['R_Decreasing_Field']) / 2

# Create results dataframe
results_df = pd.DataFrame({
    'Current_mA': df['Current_mA'],
    'Current_A': df['Current_A'],
    'B_Tesla': df['B_Tesla'].apply(lambda x: round(x, 7) if x != 0 else 0),
    'B_Gauss': df['B_Gauss_rounded'],
    'I_magres_1_mA': df['I_magres_1_mA'],
    'I_magres_2_mA': df['I_magres_2_mA'], 
    'R_Increasing_Field_Ohm': df['R_Increasing_Field'],
    'R_Decreasing_Field_Ohm': df['R_Decreasing_Field'],
    'R_avg_Ohm': df['R_avg_Ohm'],
    'Original_R_1_Ohm': df['R_1_Ohm'],
    'Original_R_2_Ohm': df['R_2_Ohm']
})

# Save complete results to CSV
results_df.to_csv('magnetoresistance_results_3.csv', index=False)
print("Complete results saved to 'magnetoresistance_results_3.csv'")

# Basic analysis (without GMR calculation)
R_max = results_df['R_avg_Ohm'].max()
R_min = results_df['R_avg_Ohm'].min()
R_variation = R_max - R_min
R_variation_percentage = (R_variation / R_min) * 100

print(f"\n=== RESISTANCE ANALYSIS ===")
print(f"Maximum resistance (R_max): {R_max:.6f} Ω")
print(f"Minimum resistance (R_min): {R_min:.6f} Ω")
print(f"Resistance variation: {R_variation:.6f} Ω")
print(f"Resistance variation percentage: {R_variation_percentage:.4f}%")

# Find the magnetic field values where max and min resistance occur
if R_variation > 0.001:  # Only if there's significant variation
    max_R_idx = results_df['R_avg_Ohm'].idxmax()
    min_R_idx = results_df['R_avg_Ohm'].idxmin()
    B_at_max_R = results_df.loc[max_R_idx, 'B_Gauss']
    B_at_min_R = results_df.loc[min_R_idx, 'B_Gauss']
    
    print(f"Maximum resistance occurs at B = {B_at_max_R:.2f} Gauss")
    print(f"Minimum resistance occurs at B = {B_at_min_R:.2f} Gauss")
else:
    print("Resistance is essentially constant across all magnetic field values")
    B_at_max_R = B_at_min_R = 0

# Create magnetoresistance characteristic curve
plt.figure(figsize=(12, 8))

# Plot both measurements with corrected field direction labels
plt.plot(results_df['B_Gauss'], results_df['R_Increasing_Field_Ohm'], 
         'b-o', markersize=4, linewidth=1.5, label='Increasing Field Resistance', alpha=0.8)
plt.plot(results_df['B_Gauss'], results_df['R_Decreasing_Field_Ohm'], 
         'r-s', markersize=4, linewidth=1.5, label='Decreasing Field Resistance', alpha=0.8)

# Add grid and labels
plt.grid(True, alpha=0.3)
plt.xlabel('Magnetic Flux Density B (Gauss)', fontsize=12)
plt.ylabel('Magnetoresistance R (Ohm)', fontsize=12)
plt.title('Magnetoresistance Characteristic Curve\nResistance Variation = {:.4f}%'.format(R_variation_percentage), fontsize=14)
plt.legend(fontsize=11)

# Highlight max and min points if there's variation
if R_variation > 0.001:
    plt.plot(B_at_max_R, R_max, 'ro', markersize=8, label=f'R_max = {R_max:.1f} Ω')
    plt.plot(B_at_min_R, R_min, 'go', markersize=8, label=f'R_min = {R_min:.1f} Ω')
    plt.legend(fontsize=10)

# Improve layout
plt.tight_layout()

# Save the plot
plt.savefig('magnetoresistance_curve_3.png', dpi=300, bbox_inches='tight')
print("Plot saved as 'magnetoresistance_curve_3.png'")

# Detailed analysis
print("\n=== MAGNETORESISTANCE ANALYSIS ===")
print(f"Number of data points: {len(results_df)}")
print(f"Magnetic flux density range: {results_df['B_Gauss'].min():.2f} to {results_df['B_Gauss'].max():.2f} Gauss")
print(f"Resistance range: {results_df['R_avg_Ohm'].min():.6f} to {results_df['R_avg_Ohm'].max():.6f} Ω")

# Calculate resistance statistics
resistance_std = results_df['R_avg_Ohm'].std()
resistance_mean = results_df['R_avg_Ohm'].mean()
resistance_var_percentage = (resistance_std / resistance_mean) * 100

print(f"Average resistance: {resistance_mean:.6f} Ω")
print(f"Standard deviation: {resistance_std:.6f} Ω")
print(f"Coefficient of variation: {resistance_var_percentage:.4f}%")

# Analyze symmetry
positive_B = results_df[results_df['B_Gauss'] > 0]
negative_B = results_df[results_df['B_Gauss'] < 0]
zero_B = results_df[results_df['B_Gauss'] == 0]

if not positive_B.empty and not negative_B.empty:
    pos_B_avg_R = positive_B['R_avg_Ohm'].mean()
    neg_B_avg_R = negative_B['R_avg_Ohm'].mean()
    print(f"\nAverage resistance at positive B: {pos_B_avg_R:.6f} Ω")
    print(f"Average resistance at negative B: {neg_B_avg_R:.6f} Ω")
    print(f"Asymmetry: {abs(pos_B_avg_R - neg_B_avg_R):.6f} Ω")

if not zero_B.empty:
    zero_B_avg_R = zero_B['R_avg_Ohm'].mean()
    print(f"Average resistance at zero B: {zero_B_avg_R:.6f} Ω")

print("\n=== EXPERIMENTAL CONCLUSIONS ===")
print("1. MAGNETORESISTANCE EFFECT:")
if R_variation_percentage > 1:
    print(f"   - Significant magnetoresistance observed: {R_variation_percentage:.4f}%")
    print(f"   - Resistance varies from {R_min:.6f} Ω to {R_max:.6f} Ω")
elif R_variation_percentage > 0.1:
    print(f"   - Small magnetoresistance observed: {R_variation_percentage:.4f}%")
    print(f"   - Resistance varies from {R_min:.6f} Ω to {R_max:.6f} Ω")
else:
    print(f"   - No significant magnetoresistance observed: {R_variation_percentage:.4f}%")
    print("   - Resistance remains essentially constant")

print("\n2. MAGNETIC FIELD DEPENDENCE:")
if R_variation > 0.001:
    print(f"   - Maximum resistance at B = {B_at_max_R:.2f} Gauss")
    print(f"   - Minimum resistance at B = {B_at_min_R:.2f} Gauss")
    print("   - Material shows field-dependent resistance")
else:
    print("   - No clear correlation between magnetic field and resistance")
    print("   - Material appears to be field-independent")

print("\n3. PRACTICAL SIGNIFICANCE:")
if R_variation_percentage > 1:
    print("   - Material suitable for magnetic field sensing applications")
elif R_variation_percentage > 0.1:
    print("   - Limited sensitivity for magnetic field sensing")
else:
    print("   - Material not suitable for magnetoresistive applications")
    print("   - May be useful as a field-independent reference")