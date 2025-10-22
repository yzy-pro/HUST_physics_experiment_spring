import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend to avoid Qt issues
import matplotlib.pyplot as plt
import numpy as np

# Read the CSV file manually to handle formatting issues
data = []
with open('1.csv', 'r', encoding='utf-8') as file:
    lines = file.readlines()
    
    # Skip the header line (line 0) which contains Chinese characters
    for line in lines[1:]:
        # Remove trailing commas and split by comma
        line = line.strip().rstrip(',')
        if line:  # Skip empty lines
            parts = line.split(',')
            if len(parts) >= 3:  # Ensure we have at least 3 columns
                try:
                    time_val = float(parts[0])
                    disk_a_temp = float(parts[1])
                    disk_c_temp = float(parts[2])
                    data.append([time_val, disk_a_temp, disk_c_temp])
                except ValueError:
                    continue  # Skip lines that can't be converted to numbers

# Create DataFrame from cleaned data
df = pd.DataFrame(data, columns=['Time_s', 'Disk_A_Temp_C', 'Disk_C_Temp_C'])

# Create the plot
plt.figure(figsize=(12, 8))

# Plot both temperature curves
plt.plot(df['Time_s'], df['Disk_A_Temp_C'], 'r-o', label='Disk A Temperature', linewidth=2, markersize=4)
plt.plot(df['Time_s'], df['Disk_C_Temp_C'], 'b-s', label='Disk C Temperature', linewidth=2, markersize=4)

# Customize the plot
plt.xlabel('Time (s)', fontsize=14)
plt.ylabel('Temperature (°C)', fontsize=14)
plt.title('Disk A and Disk C Temperature Rise Curves', fontsize=16, fontweight='bold')
plt.legend(fontsize=12)
plt.grid(True, alpha=0.3)

# Set axis limits with some padding
plt.xlim(-100, max(df['Time_s']) + 100)
plt.ylim(min(df['Disk_C_Temp_C'].min(), df['Disk_A_Temp_C'].min()) - 2, 
         max(df['Disk_A_Temp_C'].max(), df['Disk_C_Temp_C'].max()) + 2)

# Add some styling
plt.tight_layout()

# Save the plot
plt.savefig('temperature_plot.png', dpi=300, bbox_inches='tight')
print("Plot saved as 'temperature_plot.png'")

# Print some basic statistics
print("Data Summary:")
print(f"Time range: {df['Time_s'].min():.0f} - {df['Time_s'].max():.0f} seconds")
print("\nDisk A Temperature:")
print(f"  Initial: {df['Disk_A_Temp_C'].iloc[0]:.1f}°C")
print(f"  Final: {df['Disk_A_Temp_C'].iloc[-1]:.1f}°C")
print(f"  Maximum: {df['Disk_A_Temp_C'].max():.1f}°C")
print(f"  Average: {df['Disk_A_Temp_C'].mean():.1f}°C")
print("\nDisk C Temperature:")
print(f"  Initial: {df['Disk_C_Temp_C'].iloc[0]:.1f}°C")
print(f"  Final: {df['Disk_C_Temp_C'].iloc[-1]:.1f}°C")
print(f"  Maximum: {df['Disk_C_Temp_C'].max():.1f}°C")
print(f"  Average: {df['Disk_C_Temp_C'].mean():.1f}°C")