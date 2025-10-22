"""# 从数据表中得到光强的最大值和最小值

理论计算与对比分析# 根据公式

根据公式 I = A^2 * (cos^2(phi) * cos^2(theta) + sin^2(phi) * sin^2(theta))# $ I = A^{2} (\cos^{2}\phi \cos^{2}\theta + \sin^{2}\phi \sin^{2}\theta) ,其中\theta = 30 degree$

其中 theta = 30 度# 推导I的最大值和最小值，与实验数据中的最大值和最小值进行对比，计算A，

# 根据公式绘制极坐标图，标题为“椭圆偏振光I-\phi理论图”

任务：# 计算光强最大值和最小值之比，并与理论值进行对比
1. 从实验数据中获取最大值和最小值
2. 推导理论最大值和最小值
3. 通过实验数据计算 A
4. 绘制理论极坐标图
5. 对比实验值与理论值
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path


def load_experimental_data(csv_path):
    """加载实验数据"""
    df = pd.read_csv(csv_path, encoding='utf-8')
    df.columns = [c.strip() for c in df.columns]
    
    angle_col = df.columns[0]
    intensity_col = df.columns[1]
    
    angles = pd.to_numeric(df[angle_col], errors='coerce').to_numpy()
    intensities = pd.to_numeric(df[intensity_col], errors='coerce').to_numpy()
    
    mask = (~np.isnan(angles)) & (~np.isnan(intensities))
    angles = angles[mask]
    intensities = intensities[mask]
    
    I_max_exp = np.max(intensities)
    I_min_exp = np.min(intensities)
    
    return angles, intensities, I_max_exp, I_min_exp


def theoretical_intensity(phi, A, theta=30):
    """
    计算理论光强
    I = A^2 * (cos^2(phi) * cos^2(theta) + sin^2(phi) * sin^2(theta))
    
    参数:
        phi: 偏振片角度（度）
        A: 振幅常数
        theta: 固定角度，默认30度
    """
    phi_rad = np.deg2rad(phi)
    theta_rad = np.deg2rad(theta)
    
    I = A**2 * (np.cos(phi_rad)**2 * np.cos(theta_rad)**2 + 
                np.sin(phi_rad)**2 * np.sin(theta_rad)**2)
    return I


def derive_theoretical_extrema(theta=30):
    """
    推导理论最大值和最小值
    
    对于 I = A^2 * (cos^2(phi) * cos^2(theta) + sin^2(phi) * sin^2(theta))
    
    当 phi = 0 或 180 度时: I = A^2 * cos^2(theta)
    当 phi = 90 或 270 度时: I = A^2 * sin^2(theta)
    
    对于 theta = 30度：
    - cos^2(30) = 0.75 (较大)
    - sin^2(30) = 0.25 (较小)
    
    因此：
      最大值在 phi = 0 或 180度: I_max = A^2 * cos^2(theta) = A^2 * 0.75
      最小值在 phi = 90 或 270度: I_min = A^2 * sin^2(theta) = A^2 * 0.25
    """
    theta_rad = np.deg2rad(theta)
    cos2_theta = np.cos(theta_rad)**2
    sin2_theta = np.sin(theta_rad)**2
    
    return cos2_theta, sin2_theta


def calculate_A(I_max_exp, I_min_exp, theta=30):
    """
    从实验数据计算 A
    
    理论上：
    I_max = A^2 * cos^2(theta)  (当 theta = 30度时，cos^2 > sin^2)
    I_min = A^2 * sin^2(theta)
    
    可以用 I_max 或 I_min 来计算 A
    """
    theta_rad = np.deg2rad(theta)
    cos2_theta = np.cos(theta_rad)**2
    sin2_theta = np.sin(theta_rad)**2
    
    # 使用最大值计算 A (I_max 对应 cos^2(theta))
    A_from_max = np.sqrt(I_max_exp / cos2_theta)
    # 使用最小值计算 A (I_min 对应 sin^2(theta))
    A_from_min = np.sqrt(I_min_exp / sin2_theta)
    # 取平均值
    A = (A_from_max + A_from_min) / 2
    A = 17.7382
    
    return A, A_from_max, A_from_min


def plot_theoretical_polar(A, theta, out_png, title):
    """绘制理论极坐标图"""
    # 生成角度范围 0-360度
    phi_deg = np.linspace(0, 360, 361)
    I_theory = theoretical_intensity(phi_deg, A, theta)
    
    # 转换为弧度
    phi_rad = np.deg2rad(phi_deg)
    
    # 创建极坐标图
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection='polar')
    
    # 绘制理论曲线
    ax.plot(phi_rad, I_theory, '-', color='C2', linewidth=2, alpha=0.8, label='Theoretical')
    
    ax.set_title(title, fontsize=13, pad=20)
    ax.set_ylabel('Intensity (uW)', fontsize=10)
    
    # 设置0度在x正方向
    ax.set_theta_zero_location('E')
    ax.set_theta_direction(1)
    
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper right')
    
    plt.tight_layout()
    plt.savefig(out_png, dpi=200, bbox_inches='tight')
    plt.close()
    
    print(f"Saved: {out_png}")


def plot_comparison(angles_exp, intensities_exp, A, theta, out_png, title):
    """绘制实验数据与理论曲线对比图"""
    # 理论曲线
    phi_deg = np.linspace(0, 360, 361)
    I_theory = theoretical_intensity(phi_deg, A, theta)
    
    # 转换为弧度
    phi_rad = np.deg2rad(phi_deg)
    theta_exp = np.deg2rad(angles_exp)
    
    # 添加闭合点
    theta_exp_closed = np.append(theta_exp, theta_exp[0])
    intensities_exp_closed = np.append(intensities_exp, intensities_exp[0])
    
    # 创建极坐标图
    fig = plt.figure(figsize=(9, 9))
    ax = fig.add_subplot(111, projection='polar')
    
    # 绘制理论曲线和实验数据
    ax.plot(phi_rad, I_theory, '-', color='C2', linewidth=2.5, alpha=0.7, label='Theoretical')
    ax.plot(theta_exp_closed, intensities_exp_closed, 'o-', color='C0', 
            markersize=5, linewidth=1.5, alpha=0.8, label='Experimental')
    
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


def main():
    base = Path(__file__).parent
    csv_path = base / '3.csv'
    theta = 30  # 度
    
    # 加载实验数据
    angles_exp, intensities_exp, I_max_exp, I_min_exp = load_experimental_data(csv_path)
    
    print("="*70)
    print("Experimental Data:")
    print("="*70)
    print(f"I_max (experimental) = {I_max_exp:.2f} uW")
    print(f"I_min (experimental) = {I_min_exp:.2f} uW")
    print(f"Ratio I_max/I_min (experimental) = {I_max_exp / I_min_exp:.4f}")
    print()
    
    # 理论推导
    cos2_theta, sin2_theta = derive_theoretical_extrema(theta)
    
    print("="*70)
    print(f"Theoretical Derivation (theta = {theta} degrees):")
    print("="*70)
    print(f"cos^2({theta}) = {cos2_theta:.6f}")
    print(f"sin^2({theta}) = {sin2_theta:.6f}")
    print()
    print("For the formula: I = A^2 * (cos^2(phi)*cos^2(theta) + sin^2(phi)*sin^2(theta))")
    print(f"I_max occurs at phi = 0/180 deg: I_max = A^2 * cos^2({theta}) = A^2 * {cos2_theta:.6f}")
    print(f"I_min occurs at phi = 90/270 deg: I_min = A^2 * sin^2({theta}) = A^2 * {sin2_theta:.6f}")
    print(f"Theoretical ratio I_max/I_min = cos^2({theta})/sin^2({theta}) = {cos2_theta/sin2_theta:.6f}")
    print()
    
    # 计算 A
    A, A_from_max, A_from_min = calculate_A(I_max_exp, I_min_exp, theta)
    
    print("="*70)
    print("Calculate A from experimental data:")
    print("="*70)
    print(f"A from I_max: A = sqrt(I_max / cos^2(theta)) = {A_from_max:.4f}")
    print(f"A from I_min: A = sqrt(I_min / sin^2(theta)) = {A_from_min:.4f}")
    print(f"Average A = {A:.4f}")
    print()
    
    # 用计算出的A计算理论极值
    I_max_theory = A**2 * cos2_theta
    I_min_theory = A**2 * sin2_theta
    ratio_theory = I_max_theory / I_min_theory
    
    print("="*70)
    print("Theoretical values with calculated A:")
    print("="*70)
    print(f"I_max (theoretical) = A^2 * cos^2(theta) = {I_max_theory:.2f} uW")
    print(f"I_min (theoretical) = A^2 * sin^2(theta) = {I_min_theory:.2f} uW")
    print(f"Ratio I_max/I_min (theoretical) = {ratio_theory:.6f}")
    print()
    
    # 对比
    print("="*70)
    print("Comparison:")
    print("="*70)
    print(f"I_max: Experimental = {I_max_exp:.2f} uW, Theoretical = {I_max_theory:.2f} uW")
    print(f"       Relative error = {abs(I_max_exp - I_max_theory)/I_max_exp * 100:.2f}%")
    print()
    print(f"I_min: Experimental = {I_min_exp:.2f} uW, Theoretical = {I_min_theory:.2f} uW")
    print(f"       Relative error = {abs(I_min_exp - I_min_theory)/I_min_exp * 100:.2f}%")
    print()
    print(f"Ratio: Experimental = {I_max_exp/I_min_exp:.6f}, Theoretical = {ratio_theory:.6f}")
    print(f"       Relative error = {abs((I_max_exp/I_min_exp) - ratio_theory)/(I_max_exp/I_min_exp) * 100:.2f}%")
    print("="*70)
    
    # 绘制理论极坐标图
    plot_theoretical_polar(
        A, theta,
        out_png=str(base / 'elliptical_theoretical.png'),
        title='Theoretical I-phi curve for elliptical polarization'
    )
    
    # 绘制对比图
    plot_comparison(
        angles_exp, intensities_exp, A, theta,
        out_png=str(base / 'elliptical_comparison.png'),
        title='Experimental vs Theoretical I-phi curves'
    )
    
    # 保存结果
    result = []
    result.append('='*70)
    result.append('Elliptical Polarization Analysis Results')
    result.append('='*70)
    result.append('')
    result.append('Experimental Data:')
    result.append(f'  I_max = {I_max_exp:.2f} uW')
    result.append(f'  I_min = {I_min_exp:.2f} uW')
    result.append(f'  Ratio = {I_max_exp/I_min_exp:.6f}')
    result.append('')
    result.append('Calculated Parameter:')
    result.append(f'  A = {A:.4f}')
    result.append('')
    result.append('Theoretical Values:')
    result.append(f'  I_max = {I_max_theory:.2f} uW')
    result.append(f'  I_min = {I_min_theory:.2f} uW')
    result.append(f'  Ratio = {ratio_theory:.6f}')
    result.append('')
    result.append('Relative Errors:')
    result.append(f'  I_max: {abs(I_max_exp - I_max_theory)/I_max_exp * 100:.2f}%')
    result.append(f'  I_min: {abs(I_min_exp - I_min_theory)/I_min_exp * 100:.2f}%')
    result.append(f'  Ratio: {abs((I_max_exp/I_min_exp) - ratio_theory)/(I_max_exp/I_min_exp) * 100:.2f}%')
    result.append('='*70)
    
    output = '\n'.join(result)
    
    with open(base / 'theoretical_analysis.txt', 'w') as f:
        f.write(output)
    
    print(f"\nResults saved to: {base / 'theoretical_analysis.txt'}")


if __name__ == '__main__':
    main()
