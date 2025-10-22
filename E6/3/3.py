"""# 绘制I-\phi极坐标曲线图，标题为“椭圆偏振光I-\phi实际测量图”
绘制 I-φ 极坐标曲线图
读取 3.csv 数据，绘制椭圆偏振光的光强随偏振片角度变化的极坐标图
标题: "椭圆偏振光I-φ实际测量图" 的英文版本
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path


def load_data(csv_path):
    """读取CSV数据"""
    df = pd.read_csv(csv_path, encoding='utf-8')
    df.columns = [c.strip() for c in df.columns]
    
    print(f"Columns: {df.columns.tolist()}")
    
    # 识别列
    angle_col = df.columns[0]  # P2位置（度）
    intensity_col = df.columns[1]  # 光强
    
    # 转换为数值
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


def plot_polar(angles, intensities, out_png, title):
    """绘制极坐标图"""
    # 将角度转换为弧度
    theta = np.deg2rad(angles)
    
    # 为了闭合曲线，添加第一个点到末尾（连接350度和0度）
    theta_closed = np.append(theta, theta[0])
    intensities_closed = np.append(intensities, intensities[0])
    
    # 创建极坐标图
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection='polar')
    
    # 绘制数据点和连线
    ax.plot(theta_closed, intensities_closed, 'o-', color='C0', markersize=5, linewidth=1.5, alpha=0.8)
    
    # 设置标题
    ax.set_title(title, fontsize=13, pad=20)
    
    # 设置径向标签
    ax.set_ylabel('Intensity (uW)', fontsize=10)
    
    # 设置0度在x正方向（东侧），逆时针方向
    ax.set_theta_zero_location('E')  # 0度在东侧（x正方向）
    ax.set_theta_direction(1)  # 逆时针方向
    
    # 添加网格
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(out_png, dpi=200, bbox_inches='tight')
    plt.close()
    
    print(f"Saved: {out_png}")


def main():
    base = Path(__file__).parent
    csv_path = base / '3.csv'
    
    # 加载数据
    angles, intensities = load_data(csv_path)
    
    # 绘制极坐标图
    plot_polar(
        angles, 
        intensities, 
        out_png=str(base / 'elliptical_polarization.png'),
        title='Measured I-phi curve for elliptical polarization'
    )
    
    # 输出统计信息
    result = []
    result.append('='*60)
    result.append('Elliptical Polarization Measurement Statistics:')
    result.append('='*60)
    result.append(f'Number of measurements: {len(angles)}')
    result.append(f'Angle range: {angles.min():.1f} - {angles.max():.1f} degrees')
    result.append(f'Max intensity: {intensities.max():.2f} uW at {angles[np.argmax(intensities)]:.0f} degrees')
    result.append(f'Min intensity: {intensities.min():.2f} uW at {angles[np.argmin(intensities)]:.0f} degrees')
    result.append(f'Intensity ratio (max/min): {intensities.max() / intensities.min():.2f}')
    result.append('='*60)
    
    output = '\n'.join(result)
    print('\n' + output)
    
    with open(base / 'measurement_stats.txt', 'w') as f:
        f.write(output)
    
    print(f"\nStatistics saved to: {base / 'measurement_stats.txt'}")


if __name__ == '__main__':
    main()
