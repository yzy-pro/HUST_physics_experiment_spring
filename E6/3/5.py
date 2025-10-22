"""
椭圆偏振光 I-phi 直角坐标系图与拟合
使用公式 I = A^2 * (cos^2(phi) * cos^2(theta) + sin^2(phi) * sin^2(theta))
拟合实验数据
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from pathlib import Path


def load_data(csv_path):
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
    
    return angles, intensities


def intensity_model(phi, A, theta):
    """
    理论光强模型
    I = A^2 * (cos^2(phi) * cos^2(theta) + sin^2(phi) * sin^2(theta))
    
    参数:
        phi: 偏振片角度（度）
        A: 振幅常数
        theta: 波片角度（度）
    """
    phi_rad = np.deg2rad(phi)
    theta_rad = np.deg2rad(theta)
    
    I = A**2 * (np.cos(phi_rad)**2 * np.cos(theta_rad)**2 + 
                np.sin(phi_rad)**2 * np.sin(theta_rad)**2)
    return I


def fit_model(angles, intensities, theta_fixed=30):
    """
    拟合模型，theta固定，只拟合A
    """
    def model_fixed_theta(phi, A):
        return intensity_model(phi, A, theta_fixed)
    
    # 初始猜测
    A_init = 20.0
    
    # 拟合
    popt, pcov = curve_fit(model_fixed_theta, angles, intensities, p0=[A_init])
    A_fit = popt[0]
    
    # 计算拟合优度
    I_fit = model_fixed_theta(angles, A_fit)
    residuals = intensities - I_fit
    ss_res = np.sum(residuals**2)
    ss_tot = np.sum((intensities - np.mean(intensities))**2)
    r_squared = 1 - (ss_res / ss_tot)
    
    # 计算标准误差
    perr = np.sqrt(np.diag(pcov))
    A_err = perr[0]
    
    return A_fit, A_err, r_squared


def plot_cartesian_with_fit(angles, intensities, A_fit, theta, out_png, title):
    """绘制直角坐标系图与拟合曲线"""
    # 生成平滑的拟合曲线
    phi_smooth = np.linspace(0, 360, 500)
    I_fit_smooth = intensity_model(phi_smooth, A_fit, theta)
    
    fig = plt.figure(figsize=(12, 7))
    ax = fig.add_subplot(111)
    
    # 绘制实验数据点
    ax.plot(angles, intensities, 'o', color='C0', markersize=7, 
            alpha=0.8, label='Experimental data')
    
    # 绘制拟合曲线
    ax.plot(phi_smooth, I_fit_smooth, '-', color='C2', linewidth=2.5, 
            alpha=0.8, label=f'Fitted curve (A = {A_fit:.4f})')
    
    ax.set_xlabel('Angle phi (degrees)', fontsize=12)
    ax.set_ylabel('Intensity (uW)', fontsize=12)
    ax.set_title(title, fontsize=13)
    ax.set_xlim(-5, 365)
    ax.set_xticks(np.arange(0, 361, 30))
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=11, loc='best')
    
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()
    
    print(f"Saved: {out_png}")


def main():
    base = Path(__file__).parent
    csv_path = base / '3.csv'
    theta = 30  # 固定theta = 30度
    
    # 加载数据
    angles, intensities = load_data(csv_path)
    
    print("="*70)
    print("Elliptical Polarization - Cartesian Plot with Fitting")
    print("="*70)
    print(f"Loaded {len(angles)} data points")
    print(f"Fixed parameter: theta = {theta} degrees")
    print()
    
    # 拟合
    A_fit, A_err, r_squared = fit_model(angles, intensities, theta)
    
    print("Fitting Results:")
    print("="*70)
    print(f"Formula: I = A^2 * (cos^2(phi)*cos^2(theta) + sin^2(phi)*sin^2(theta))")
    print(f"         where theta = {theta} degrees")
    print()
    print(f"Fitted parameter:")
    print(f"  A = {A_fit:.6f} ± {A_err:.6f}")
    print()
    print(f"Goodness of fit:")
    print(f"  R^2 = {r_squared:.6f}")
    print("="*70)
    
    # 计算理论极值
    theta_rad = np.deg2rad(theta)
    I_max_theory = A_fit**2 * np.cos(theta_rad)**2
    I_min_theory = A_fit**2 * np.sin(theta_rad)**2
    
    # 实验极值
    I_max_exp = np.max(intensities)
    I_min_exp = np.min(intensities)
    
    print()
    print("Comparison with experimental extrema:")
    print("="*70)
    print(f"Theoretical I_max = {I_max_theory:.2f} uW  (at phi = 0/180 deg)")
    print(f"Experimental I_max = {I_max_exp:.2f} uW")
    print(f"Relative error: {abs(I_max_exp - I_max_theory)/I_max_exp * 100:.2f}%")
    print()
    print(f"Theoretical I_min = {I_min_theory:.2f} uW  (at phi = 90/270 deg)")
    print(f"Experimental I_min = {I_min_exp:.2f} uW")
    print(f"Relative error: {abs(I_min_exp - I_min_theory)/I_min_exp * 100:.2f}%")
    print("="*70)
    
    # 绘制直角坐标系图
    plot_cartesian_with_fit(
        angles, intensities, A_fit, theta,
        out_png=str(base / 'elliptical_cartesian_fit.png'),
        title=f'I-phi curve with fitted model (theta = {theta} deg)'
    )
    
    # 保存结果
    result = []
    result.append('='*70)
    result.append('Elliptical Polarization - Cartesian Fitting Results')
    result.append('='*70)
    result.append('')
    result.append('Model:')
    result.append('  I = A^2 * (cos^2(phi)*cos^2(theta) + sin^2(phi)*sin^2(theta))')
    result.append(f'  theta = {theta} degrees (fixed)')
    result.append('')
    result.append('Fitted Parameter:')
    result.append(f'  A = {A_fit:.6f} ± {A_err:.6f}')
    result.append('')
    result.append('Goodness of Fit:')
    result.append(f'  R^2 = {r_squared:.6f}')
    result.append('')
    result.append('Theoretical Extrema (with fitted A):')
    result.append(f'  I_max = {I_max_theory:.2f} uW  (at phi = 0/180 deg)')
    result.append(f'  I_min = {I_min_theory:.2f} uW  (at phi = 90/270 deg)')
    result.append('')
    result.append('Experimental Extrema:')
    result.append(f'  I_max = {I_max_exp:.2f} uW')
    result.append(f'  I_min = {I_min_exp:.2f} uW')
    result.append('')
    result.append('Relative Errors:')
    result.append(f'  I_max: {abs(I_max_exp - I_max_theory)/I_max_exp * 100:.2f}%')
    result.append(f'  I_min: {abs(I_min_exp - I_min_theory)/I_min_exp * 100:.2f}%')
    result.append('='*70)
    
    output = '\n'.join(result)
    
    with open(base / 'elliptical_cartesian_fit_results.txt', 'w') as f:
        f.write(output)
    
    print(f"\nResults saved to: {base / 'elliptical_cartesian_fit_results.txt'}")


if __name__ == '__main__':
    main()
