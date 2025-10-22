import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats
from pathlib import Path


def load_and_prepare(csv_path):
    df = pd.read_csv(csv_path, encoding='utf-8')
    df.columns = [c.strip().rstrip(',') for c in df.columns]
    
    print(f"Columns: {df.columns.tolist()}")
    
    theta_col = None
    cos2_col = None
    left_col = None
    right_col = None
    
    for c in df.columns:
        # 先识别 cos^2 列（包含 cos 和 theta）
        if 'cos' in c.lower() and 'theta' in c.lower():
            cos2_col = c
        # 再识别 theta 列（只包含 theta 但不包含 cos）
        elif 'theta' in c.lower() or ('θ' in c and 'cos' not in c.lower()) or ('\\theta' in c and 'cos' not in c.lower()):
            theta_col = c
        
        if '左' in c:
            left_col = c
        if '右' in c:
            right_col = c
    
    if theta_col is None:
        raise ValueError(f'Cannot find theta column: {df.columns.tolist()}')
    
    print(f"theta_col={theta_col}, cos2_col={cos2_col}, left_col={left_col}, right_col={right_col}")
    
    theta_vals = pd.to_numeric(df[theta_col], errors='coerce')
    computed = np.cos(np.deg2rad(theta_vals)) ** 2
    
    if cos2_col is None:
        df['cos2theta'] = computed
        cos2_col = 'cos2theta'
    else:
        df[cos2_col] = pd.to_numeric(df[cos2_col], errors='coerce')
        mask = df[cos2_col].isna()
        df.loc[mask, cos2_col] = computed[mask]
    
    if left_col is None:
        raise ValueError(f'Cannot find left column: {df.columns.tolist()}')
    if right_col is None:
        raise ValueError(f'Cannot find right column: {df.columns.tolist()}')
    
    df[left_col] = pd.to_numeric(df[left_col].astype(str).str.strip(), errors='coerce')
    df[right_col] = pd.to_numeric(df[right_col].astype(str).str.strip(), errors='coerce')
    
    print(f"\nData preview:\n{df[[theta_col, cos2_col, left_col, right_col]].head(15)}")
    
    return df, theta_col, cos2_col, left_col, right_col


def fit_and_plot(x, y, xlabel, ylabel, out_png, label, color, title=None):
    mask = (~np.isnan(x)) & (~np.isnan(y))
    xk = x[mask]
    yk = y[mask]
    
    print(f"\nFitting {label}: {len(xk)} points")
    
    if len(xk) < 2:
        raise ValueError(f"Not enough data points: {len(xk)}")
    
    slope, intercept, r_value, p_value, std_err = stats.linregress(xk, yk)
    
    plt.figure(figsize=(6, 4))
    plt.scatter(xk, yk, label='data', color=color, alpha=0.7)
    xs = np.linspace(np.min(xk), np.max(xk), 200)
    ys = slope * xs + intercept
    plt.plot(xs, ys, color=color, linestyle='-', 
             label=f'fit: y={slope:.4f}x+{intercept:.4f}, r={r_value:.4f}')
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    if title:
        plt.title(title, fontsize=12)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()
    
    print(f"Saved: {out_png}")
    
    return slope, intercept, r_value


def main():
    base = Path(__file__).parent
    csv_path = base / '1.csv'
    
    df, theta_col, cos2_col, left_col, right_col = load_and_prepare(csv_path)
    
    x = df[cos2_col].to_numpy(dtype=float)
    y_left = df[left_col].to_numpy(dtype=float)
    y_right = df[right_col].to_numpy(dtype=float)
    
    left_slope, left_intercept, left_r = fit_and_plot(
        x, y_left, '(cos theta)^2', 'I (uW)', 
        str(base / 'left_fit.png'), 'left', 'C0',
        title='Relation between I and theta (Left)')
    
    right_slope, right_intercept, right_r = fit_and_plot(
        x, y_right, '(cos theta)^2', 'I (uW)', 
        str(base / 'right_fit.png'), 'right', 'C1',
        title='Relation between I and theta (Right)')
    
    plt.figure(figsize=(7, 5))
    maskL = (~np.isnan(x)) & (~np.isnan(y_left))
    maskR = (~np.isnan(x)) & (~np.isnan(y_right))
    
    plt.scatter(x[maskL], y_left[maskL], color='C0', label='left data', alpha=0.6)
    plt.scatter(x[maskR], y_right[maskR], color='C1', label='right data', alpha=0.6)
    
    xs = np.linspace(np.nanmin(x), np.nanmax(x), 200)
    plt.plot(xs, left_slope*xs + left_intercept, color='C0', linewidth=2,
             label=f'left: y={left_slope:.4f}x+{left_intercept:.4f}')
    plt.plot(xs, right_slope*xs + right_intercept, color='C1', linewidth=2,
             label=f'right: y={right_slope:.4f}x+{right_intercept:.4f}')
    
    plt.xlabel('(cos theta)^2')
    plt.ylabel('I (uW)')
    plt.title('Relation between I and theta (Both)', fontsize=12)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(str(base / 'both_fits.png'), dpi=200)
    plt.close()
    
    print(f"Saved: {base / 'both_fits.png'}")
    
    result = []
    result.append('='*60)
    result.append('Fitting Results:')
    result.append('='*60)
    result.append(f'Left:  I = {left_slope:.6f} * (cos theta)^2 + {left_intercept:.6f}')
    result.append(f'       r = {left_r:.6f}')
    result.append('')
    result.append(f'Right: I = {right_slope:.6f} * (cos theta)^2 + {right_intercept:.6f}')
    result.append(f'       r = {right_r:.6f}')
    result.append('='*60)
    
    output = '\n'.join(result)
    print('\n' + output)
    
    with open(base / 'fit_results.txt', 'w') as f:
        f.write(output)
    
    print(f"\nResults saved to: {base / 'fit_results.txt'}")


if __name__ == '__main__':
    main()
