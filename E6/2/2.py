import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats
from pathlib import Path


def parse_degree_minute(s):
    """将 度'分' 格式转换为十进制度数"""
    s = str(s).strip().rstrip(',')
    if "'" in s:
        parts = s.split("'")
        degree = float(parts[0])
        minute = float(parts[1]) if len(parts) > 1 and parts[1] else 0
        return degree + minute / 60.0
    return float(s)


def load_and_prepare(csv_path):
    df = pd.read_csv(csv_path, encoding='utf-8', index_col=0)
    df = df.reset_index()  # 将索引变回列
    df.columns = [c.strip().rstrip(',') for c in df.columns]
    
    print(f"Columns: {df.columns.tolist()}")
    print(f"Data shape: {df.shape}")
    
    # 第一列是 C 位置，第二列是 P2 位置
    c_col = df.columns[0]
    p2_col = df.columns[1]
    
    print(f"c_col={c_col}, p2_col={p2_col}")
    
    # 转换度分格式为十进制度数
    df['C_degree'] = df[c_col].apply(parse_degree_minute)
    df['P2_degree'] = df[p2_col].apply(parse_degree_minute)
    
    print(f"\nProcessed data preview:")
    print(df[['C_degree', 'P2_degree']])
    
    return df


def fit_and_plot(x, y, xlabel, ylabel, out_png, title=None):
    mask = (~np.isnan(x)) & (~np.isnan(y))
    xk = x[mask]
    yk = y[mask]
    
    print(f"\nFitting: {len(xk)} points")
    
    if len(xk) < 2:
        raise ValueError(f"Not enough data points: {len(xk)}")
    
    slope, intercept, r_value, p_value, std_err = stats.linregress(xk, yk)
    
    plt.figure(figsize=(7, 5))
    plt.scatter(xk, yk, label='data', color='C0', s=60, alpha=0.7)
    xs = np.linspace(np.min(xk), np.max(xk), 200)
    ys = slope * xs + intercept
    plt.plot(xs, ys, color='C2', linestyle='-', linewidth=2,
             label=f'fit: y={slope:.4f}x+{intercept:.4f}\nr={r_value:.4f}')
    plt.xlabel(xlabel, fontsize=11)
    plt.ylabel(ylabel, fontsize=11)
    if title:
        plt.title(title, fontsize=11)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()
    
    print(f"Saved: {out_png}")
    
    return slope, intercept, r_value


def main():
    base = Path(__file__).parent
    csv_path = base / '2.csv'
    
    df = load_and_prepare(csv_path)
    
    x = df['C_degree'].to_numpy(dtype=float)
    y = df['P2_degree'].to_numpy(dtype=float)
    
    slope, intercept, r_value = fit_and_plot(
        x, y, 
        xlabel='C position (degree)', 
        ylabel='P2 extinction position (degree)', 
        out_png=str(base / 'lambda_half_plate.png'),
        title='Verification of polarization direction change\nafter lambda/2 wave plate'
    )
    
    result = []
    result.append('='*70)
    result.append('Fitting Results for lambda/2 wave plate:')
    result.append('='*70)
    result.append(f'P2 = {slope:.6f} * C + {intercept:.6f}')
    result.append(f'Correlation coefficient r = {r_value:.6f}')
    result.append('')
    result.append(f'Theoretical expectation: slope = 2.0 (P2 = 2*C + constant)')
    result.append(f'Measured slope: {slope:.6f}')
    result.append(f'Relative error: {abs(slope - 2.0) / 2.0 * 100:.2f}%')
    result.append('='*70)
    
    output = '\n'.join(result)
    print('\n' + output)
    
    with open(base / 'fit_results.txt', 'w') as f:
        f.write(output)
    
    print(f"\nResults saved to: {base / 'fit_results.txt'}")


if __name__ == '__main__':
    main()
