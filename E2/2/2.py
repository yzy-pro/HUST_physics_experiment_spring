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
    df = pd.read_csv('2.csv', skiprows=1, encoding='utf-8')  # Skip the first row with parameters
except UnicodeDecodeError:
    df = pd.read_csv('2.csv', skiprows=1, encoding='gbk')  # Try GBK encoding

# Print original structure for debugging
print("Original columns:", df.columns.tolist())
print("Data shape:", df.shape)

# The actual data structure is:
# Column 0: 励磁电流I（mA） - exciting current
# Column 1: B=U0IH/L(Gs) - empty B field column  
# Column 2: 磁阻电流I（mA） - magnetoresistance current 1 (in mA)
# Column 3: R=2U/I（Ω） - empty resistance column 1
# Column 4: 磁阻电流I（mA）.1 - magnetoresistance current 2 (in mA)
# Column 5: R=2U/I（Ω）.1 - empty resistance column 2

# The values in columns 2 and 4 are magnetoresistance CURRENTS, not resistances!
# We need to calculate resistance using R = 2U/I where U = 2V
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

# Convert current from mA to A
df['Current_A'] = df['Current_mA'] / 1000

# Calculate magnetic flux density B (in Tesla and Gauss)
df['B_Tesla'] = (mu_0 * df['Current_A'] * N) / L
df['B_Gauss'] = df['B_Tesla'] * 10000  # Convert to Gauss

# Format magnetic field values to 4 decimal places
df['B_Gauss_rounded'] = df['B_Gauss'].apply(lambda x: f"{x:.4f}" if x != 0 else "0.0000")

# Calculate average resistance using original R_1 and R_2 measurements
df['R_avg_Ohm'] = (df['R_1_Ohm'] + df['R_2_Ohm']) / 2

# Create results dataframe with 4 decimal place formatting
results_df = pd.DataFrame({
    'Current_mA': df['Current_mA'],
    'Current_A': df['Current_A'].apply(lambda x: f"{x:.4f}"),
    'B_Tesla': df['B_Tesla'].apply(lambda x: f"{x:.4f}"),
    'B_Gauss': df['B_Gauss'].apply(lambda x: f"{x:.4f}"),
    'I_magres_1_mA': df['I_magres_1_mA'].apply(lambda x: f"{x:.4f}"),
    'I_magres_2_mA': df['I_magres_2_mA'].apply(lambda x: f"{x:.4f}"), 
    'R_1_Ohm': df['R_1_Ohm'].apply(lambda x: f"{x:.4f}"),
    'R_2_Ohm': df['R_2_Ohm'].apply(lambda x: f"{x:.4f}"),
    'R_avg_Ohm': df['R_avg_Ohm'].apply(lambda x: f"{x:.4f}")
})

# Save complete results to CSV
results_df.to_csv('magnetoresistance_results.csv', index=False)
print("Complete results saved to 'magnetoresistance_results.csv'")

# Calculate GMR (Giant Magnetoresistance) using original numerical data
R_max = df['R_avg_Ohm'].max()
R_min = df['R_avg_Ohm'].min()
GMR_ratio = (R_max - R_min) / R_min
GMR_percentage = GMR_ratio * 100

print(f"\n=== GMR CALCULATION ===")
print(f"Maximum resistance (R_max): {R_max:.4f} Ω")
print(f"Minimum resistance (R_min): {R_min:.4f} Ω")
print(f"GMR ratio: {GMR_ratio:.4f}")
print(f"GMR percentage: {GMR_percentage:.4f}%")

# Find the magnetic field values where max and min resistance occur
max_R_idx = df['R_avg_Ohm'].idxmax()
min_R_idx = df['R_avg_Ohm'].idxmin()
# Use original B_Gauss values for calculations
B_at_max_R = df.loc[max_R_idx, 'B_Gauss']
B_at_min_R = df.loc[min_R_idx, 'B_Gauss']

print(f"Maximum resistance occurs at B = {B_at_max_R:.4f} Gauss")
print(f"Minimum resistance occurs at B = {B_at_min_R:.4f} Gauss")

# Create magnetoresistance characteristic curve
plt.figure(figsize=(12, 8))

# Plot both measurements
plt.plot(df['B_Gauss'], df['R_1_Ohm'], 
         'b-o', markersize=4, linewidth=1.5, label='Resistance Measurement 1', alpha=0.8)
plt.plot(df['B_Gauss'], df['R_2_Ohm'], 
         'r-s', markersize=4, linewidth=1.5, label='Resistance Measurement 2', alpha=0.8)

# Add grid and labels
plt.grid(True, alpha=0.3)
plt.xlabel('Magnetic Flux Density B (Gauss)', fontsize=12)
plt.ylabel('Magnetoresistance R (Ohm)', fontsize=12)
plt.title('Magnetoresistance Characteristic Curve\nGMR = {:.4f}%'.format(GMR_percentage), fontsize=14)
plt.legend(fontsize=11)

# Highlight max and min points using average values
plt.plot(B_at_max_R, R_max, 'ro', markersize=8, label=f'R_max = {R_max:.4f} Ω')
plt.plot(B_at_min_R, R_min, 'go', markersize=8, label=f'R_min = {R_min:.4f} Ω')

# Update legend to include max/min points
plt.legend(fontsize=10)

# Improve layout
plt.tight_layout()

# Save the plot
plt.savefig('magnetoresistance_curve.png', dpi=300, bbox_inches='tight')
print("Plot saved as 'magnetoresistance_curve.png'")

# Detailed analysis
print("\n=== MAGNETORESISTANCE ANALYSIS ===")
print(f"Number of data points: {len(df)}")
print(f"Magnetic flux density range: {df['B_Gauss'].min():.4f} to {df['B_Gauss'].max():.4f} Gauss")
print(f"Resistance range: {df['R_avg_Ohm'].min():.4f} to {df['R_avg_Ohm'].max():.4f} Ω")

# Calculate resistance variation
resistance_std = df['R_avg_Ohm'].std()
resistance_var_percentage = (resistance_std / df['R_avg_Ohm'].mean()) * 100

print(f"Average resistance: {df['R_avg_Ohm'].mean():.4f} Ω")
print(f"Standard deviation: {resistance_std:.4f} Ω")
print(f"Coefficient of variation: {resistance_var_percentage:.4f}%")

# Analyze symmetry
positive_B = df[df['B_Gauss'] > 0]
negative_B = df[df['B_Gauss'] < 0]

if not positive_B.empty and not negative_B.empty:
    pos_B_avg_R = positive_B['R_avg_Ohm'].mean()
    neg_B_avg_R = negative_B['R_avg_Ohm'].mean()
    print(f"\nAverage resistance at positive B: {pos_B_avg_R:.4f} Ω")
    print(f"Average resistance at negative B: {neg_B_avg_R:.4f} Ω")
    print(f"Asymmetry: {abs(pos_B_avg_R - neg_B_avg_R):.4f} Ω")

print("\n=== EXPERIMENTAL CONCLUSIONS ===")
print("1. MAGNETORESISTANCE EFFECT:")
print(f"   - Giant Magnetoresistance (GMR) observed: {GMR_percentage:.4f}%")
print(f"   - Resistance varies from {R_min:.4f} Ω to {R_max:.4f} Ω")

print("\n2. MAGNETIC FIELD DEPENDENCE:")
print(f"   - Maximum resistance at B = {B_at_max_R:.4f} Gauss")
print(f"   - Minimum resistance at B = {B_at_min_R:.4f} Gauss")
print("   - Clear correlation between magnetic field and resistance")

print("\n3. PRACTICAL SIGNIFICANCE:")
if GMR_percentage > 10:
    print("   - High GMR effect suitable for magnetic sensors")
elif GMR_percentage > 1:
    print("   - Moderate GMR effect with potential applications")
else:
    print("   - Low GMR effect, may require optimization")

print(f"   - Sensitivity: Material shows {GMR_percentage:.4f}% resistance change")
print("   - Applications: Magnetic field sensors, read heads, memory devices")