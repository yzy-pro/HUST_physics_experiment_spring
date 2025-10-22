"""
圆偏振光的极坐标图绘制
对于圆偏振光，理论上光强在各个角度应该相同，形成一个完美的圆形
I = constant (与角度phi无关)

任务：
1. 读取实验数据
2. 绘制实验数据的极坐标图
3. 计算平均光强和标准差
4. 绘制理论圆形（恒定光强）与实验数据对比
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path


def load_data(csv_path):
    """加载实验数据"""
    df = pd.read_csv(csv_path, encoding='utf-8')
    df.columns = [c.strip().rstrip(',') for c in df.columns]
    
    print(f"Columns: {df.columns.tolist()}")
    
    angle_col = df.columns[0]
    intensity_col = df.columns[1]
    
    angles = pd.to_numeric(df[angle_col], errors='coerce').to_numpy()
    intensities = pd.to_numeric(df[intensity_col], errors='coerce').to_numpy()
    
    # 过滤NaN值
    mask = (~np.isnan(angles)) & (~np.isnan(intensities))
    angles = angles[mask]
    intensities = intensities[mask]
    
    print(f"\nLoaded {len(angles)} data points")
    print(f"Angle range: {angles.min():.1f} - {angles.max():.1f} degrees")
    print(f"Intensity range: {intensities.min():.2f} - {intensities.max():.2f} uW")
    
    return angles, intensities


def calculate_statistics(intensities):
    """计算光强的统计特性"""
    I_mean = np.mean(intensities)
    I_std = np.std(intensities)
    I_max = np.max(intensities)
    I_min = np.min(intensities)
    
    # 计算变异系数 (Coefficient of Variation)
    cv = (I_std / I_mean) * 100
    
    return I_mean, I_std, I_max, I_min, cv


def plot_theoretical_only(I_mean, out_png, title):
    """绘制理论圆形（纯理论图）"""
    theta_theory = np.linspace(0, 2*np.pi, 361)
    I_theory = np.full_like(theta_theory, I_mean)
    
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection='polar')
    
    ax.plot(theta_theory, I_theory, '-', color='C2', linewidth=2.5, alpha=0.8)
    
    ax.set_title(title, fontsize=13, pad=20)
    ax.set_ylabel('Intensity (uW)', fontsize=10)
    
    ax.set_theta_zero_location('E')
    ax.set_theta_direction(1)
    
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(out_png, dpi=200, bbox_inches='tight')
    plt.close()
    
    print(f"Saved: {out_png}")


def plot_experimental_smooth(angles, intensities, out_png, title):
    """绘制实验数据的极坐标图（使用平滑曲线）"""
    from scipy.interpolate import make_interp_spline
    
    theta = np.deg2rad(angles)
    
    # 添加闭合点以便插值
    theta_closed = np.append(theta, theta[0] + 2*np.pi)
    intensities_closed = np.append(intensities, intensities[0])
    
    # 使用样条插值创建平滑曲线
    spl = make_interp_spline(theta_closed, intensities_closed, k=3)
    theta_smooth = np.linspace(theta_closed[0], theta_closed[-1], 300)
    intensities_smooth = spl(theta_smooth)
    
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection='polar')
    
    # 绘制平滑曲线和数据点
    ax.plot(theta_smooth, intensities_smooth, '-', color='C0', linewidth=2, alpha=0.8)
    ax.plot(theta, intensities, 'o', color='C0', markersize=6, alpha=0.7)
    
    ax.set_title(title, fontsize=13, pad=20)
    ax.set_ylabel('Intensity (uW)', fontsize=10)
    
    ax.set_theta_zero_location('E')
    ax.set_theta_direction(1)
    
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(out_png, dpi=200, bbox_inches='tight')
    plt.close()
    
    print(f"Saved: {out_png}")


def plot_circular_comparison(angles, intensities, I_mean, out_png, title):
    """绘制实验数据与理论圆形对比图（平滑曲线）"""
    from scipy.interpolate import make_interp_spline
    
    theta_exp = np.deg2rad(angles)
    
    # 为插值添加闭合点
    theta_closed = np.append(theta_exp, theta_exp[0] + 2*np.pi)
    intensities_closed = np.append(intensities, intensities[0])
    
    # 使用样条插值创建平滑曲线
    spl = make_interp_spline(theta_closed, intensities_closed, k=3)
    theta_smooth = np.linspace(theta_closed[0], theta_closed[-1], 300)
    intensities_smooth = spl(theta_smooth)
    
    # 理论圆形（恒定光强）
    theta_theory = np.linspace(0, 2*np.pi, 361)
    I_theory = np.full_like(theta_theory, I_mean)
    
    fig = plt.figure(figsize=(9, 9))
    ax = fig.add_subplot(111, projection='polar')
    
    # 绘制理论圆和实验数据
    ax.plot(theta_theory, I_theory, '-', color='C2', linewidth=2.5, 
            alpha=0.7, label=f'Theoretical (I = {I_mean:.2f} uW)')
    ax.plot(theta_smooth, intensities_smooth, '-', color='C0', linewidth=2, alpha=0.8, label='Experimental')
    ax.plot(theta_exp, intensities, 'o', color='C0', markersize=6, alpha=0.7)
    
    ax.set_title(title, fontsize=13, pad=20)
    ax.set_ylabel('Intensity (uW)', fontsize=10)
    
    ax.set_theta_zero_location('E')
    ax.set_theta_direction(1)
    
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper right', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(out_png, dpi=200, bbox_inches='tight')
    plt.close()
    
    print(f"Saved: {out_png}")


def plot_cartesian(angles, intensities, I_mean, out_png, title):
    """绘制直角坐标系的 I-phi 图"""
    fig = plt.figure(figsize=(10, 6))
    ax = fig.add_subplot(111)
    
    # 绘制实验数据
    ax.plot(angles, intensities, 'o-', color='C0', markersize=7, 
            linewidth=1.5, alpha=0.8, label='Experimental data')
    
    # 绘制理论平均值线
    ax.axhline(y=I_mean, color='C2', linestyle='--', linewidth=2, 
               alpha=0.7, label=f'Theoretical (I = {I_mean:.2f} uW)')
    
    ax.set_xlabel('Angle phi (degrees)', fontsize=11)
    ax.set_ylabel('Intensity (uW)', fontsize=11)
    ax.set_title(title, fontsize=13)
    ax.set_xlim(-10, 360)
    ax.set_xticks(np.arange(0, 361, 45))
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=10)
    
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()
    
    print(f"Saved: {out_png}")


def main():
    base = Path(__file__).parent
    csv_path = base / '4.csv'
    
    # 加载实验数据
    angles, intensities = load_data(csv_path)
    
    # 计算统计特性
    I_mean, I_std, I_max, I_min, cv = calculate_statistics(intensities)
    
    print("\n" + "="*70)
    print("Circular Polarization Experimental Data Analysis:")
    print("="*70)
    print(f"Mean intensity: {I_mean:.2f} uW")
    print(f"Standard deviation: {I_std:.2f} uW")
    print(f"Max intensity: {I_max:.2f} uW")
    print(f"Min intensity: {I_min:.2f} uW")
    print(f"Intensity variation: {I_max - I_min:.2f} uW")
    print(f"Coefficient of variation: {cv:.2f}%")
    print()
    print("Theoretical expectation for circular polarization:")
    print("  - Intensity should be constant at all angles")
    print("  - I(phi) = constant")
    print(f"  - Ideal CV = 0%, Measured CV = {cv:.2f}%")
    print("="*70)
    
    # 1. 绘制理论图（纯圆形）
    plot_theoretical_only(
        I_mean,
        out_png=str(base / 'circular_theoretical.png'),
        title='Theoretical I-phi curve for circular polarization'
    )
    
    # 2. 绘制实验数据图（平滑曲线）
    plot_experimental_smooth(
        angles, intensities,
        out_png=str(base / 'circular_experimental.png'),
        title='Measured I-phi curve for circular polarization'
    )
    
    # 3. 绘制理论实际结合图
    plot_circular_comparison(
        angles, intensities, I_mean,
        out_png=str(base / 'circular_comparison.png'),
        title='Experimental vs Theoretical (circular polarization)'
    )
    
    # 4. 绘制直角坐标系图
    plot_cartesian(
        angles, intensities, I_mean,
        out_png=str(base / 'circular_cartesian.png'),
        title='I-phi curve in Cartesian coordinates (circular polarization)'
    )
    
    # 保存结果
    result = []
    result.append('='*70)
    result.append('Circular Polarization Measurement Results')
    result.append('='*70)
    result.append('')
    result.append('Experimental Data:')
    result.append(f'  Mean intensity: {I_mean:.2f} uW')
    result.append(f'  Standard deviation: {I_std:.2f} uW')
    result.append(f'  Max intensity: {I_max:.2f} uW')
    result.append(f'  Min intensity: {I_min:.2f} uW')
    result.append(f'  Intensity variation: {I_max - I_min:.2f} uW')
    result.append(f'  Coefficient of variation: {cv:.2f}%')
    result.append('')
    result.append('Theoretical Expectation:')
    result.append('  For ideal circular polarization:')
    result.append('  - Intensity is constant at all angles')
    result.append('  - I(phi) = constant')
    result.append('  - Coefficient of variation = 0%')
    result.append('')
    result.append('Quality Assessment:')
    if cv < 1:
        quality = 'Excellent'
    elif cv < 2:
        quality = 'Very Good'
    elif cv < 5:
        quality = 'Good'
    else:
        quality = 'Fair'
    result.append(f'  Circular polarization quality: {quality}')
    result.append(f'  (Based on CV = {cv:.2f}%)')
    result.append('='*70)
    
    output = '\n'.join(result)
    print('\n' + output)
    
    with open(base / 'circular_analysis.txt', 'w') as f:
        f.write(output)
    
    print(f"\nResults saved to: {base / 'circular_analysis.txt'}")


if __name__ == '__main__':
    main()
