"""
计算并绘图脚本

说明（对应原注释）:
U_s = 3.002 V, R_a = 100 Ω, R_b = 100 Ω, R_n = 3247.0 Ω, R' = R_a = 100 Ω
根据公式计算 Rx:
	R_x = R_n + ( (R'/(R_n+R')**2 * (U_s/U_0) - 1/(R_n+R')) )**(-1)
并补全表格中 T(K), T^-1, ln R_x 等列。
绘制三张图片并保存：
 - Rx_vs_T.png: Rx 与 T 的指数拟合（不使用中文）
 - Rx_vs_1overT.png: Rx 与 T^-1 的指数拟合（不使用中文）
 - lnRx_vs_1overT.png: ln(Rx) vs 1/T 线性拟合并输出斜率/截距/相关系数

输出：更新后的 CSV `2_results.csv`，以及三张 PNG 图像，和在控制台打印的拟合参数
"""

import csv
import math
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy import stats


def read_csv(path):
	with open(path, 'r', encoding='utf-8') as f:
		reader = csv.reader(f)
		rows = list(reader)
	header = rows[0]
	data = rows[1:]
	return header, data


def write_csv(path, header, rows):
	with open(path, 'w', newline='', encoding='utf-8') as f:
		writer = csv.writer(f)
		writer.writerow(header)
		writer.writerows(rows)


def exp_func(T, A, alpha):
	return A * np.exp(alpha * T)


def main():
	src = '2.csv'
	dst = '2_results.csv'
	header, data = read_csv(src)

	# constants
	U_s = 3.002  # V
	R_a = 100.0
	R_b = 100.0
	R_n = 3247.0
	R_p = R_a

	# prepare new header: keep original then fill columns
	new_header = header
	new_rows = []

	for row in data:
		# row example: t/(degree centigrade),U_0/(mV),R_x/(ohm),T(K),T^-1/(K^-1),ln R_x
		t_c = float(row[0])
		U0_mV = float(row[1])
		# convert units: U0 in mV -> V
		U0 = U0_mV / 1000.0

		# avoid division by zero: if U0 == 0, we cannot compute Rx from formula; keep as None
		if abs(U0) < 1e-12:
			Rx = float('nan')
		else:
			denom = (R_n + R_p)
			term = R_p / (denom ** 2) * (U_s / U0) - 1.0 / denom
			# if term is zero, set Rx to nan
			if abs(term) < 1e-15:
				Rx = float('nan')
			else:
				Rx = R_n + 1.0 / term

		T_K = t_c + 273.15
		invT = 1.0 / T_K
		lnRx = math.log(Rx) if Rx > 0 and not math.isnan(Rx) else float('nan')

		# build row matching original header length
		new_row = [
			f"{t_c}",
			f"{U0_mV}",
			f"{Rx}",
			f"{T_K}",
			f"{invT}",
			f"{lnRx}",
		]
		new_rows.append(new_row)

	# save results
	write_csv(dst, new_header, new_rows)

	# prepare arrays for fitting (exclude nan)
	T = np.array([float(r[3]) for r in new_rows])
	Rx_arr = np.array([float(r[2]) for r in new_rows])
	mask = np.isfinite(Rx_arr) & np.isfinite(T)
	T_fit = T[mask]
	Rx_fit = Rx_arr[mask]

	# 1) Exponential fit Rx = A * exp(alpha * T)
	try:
		popt, pcov = curve_fit(exp_func, T_fit, Rx_fit, p0=(1.0, -0.01), maxfev=10000)
		A, alpha = popt
		perr = np.sqrt(np.diag(pcov))
	except Exception as e:
		A, alpha = float('nan'), float('nan')
		perr = (float('nan'), float('nan'))

	# plot Rx vs T and fitted curve
	plt.figure(figsize=(6,4))
	plt.scatter(T_fit, Rx_fit, label='data')
	if not math.isnan(A):
		T_smooth = np.linspace(T_fit.min(), T_fit.max(), 200)
		plt.plot(T_smooth, exp_func(T_smooth, A, alpha), 'r-', label=f'R_x = {A:.3e} * exp({alpha:.3e} * T)')
	plt.xlabel('T (K)')
	plt.ylabel('R_x (Ohm)')
	plt.title('Exponential Fit: R_x vs T')
	plt.legend()
	plt.tight_layout()
	plt.savefig('Rx_vs_T.png', dpi=200)
	plt.close()

	# 2) Exponential fit Rx vs 1/T
	invT_fit = 1.0 / T_fit
	try:
		popt2, pcov2 = curve_fit(exp_func, invT_fit, Rx_fit, p0=(1.0, 1000.0), maxfev=10000)
		A2, alpha2 = popt2
		perr2 = np.sqrt(np.diag(pcov2))
	except Exception as e:
		A2, alpha2 = float('nan'), float('nan')
		perr2 = (float('nan'), float('nan'))

	# plot Rx vs T with fitted curve (using 1/T exponential model)
	plt.figure(figsize=(6,4))
	plt.scatter(T_fit, Rx_fit, label='data')
	if not math.isnan(A2):
		T_smooth = np.linspace(T_fit.min(), T_fit.max(), 200)
		invT_smooth = 1.0 / T_smooth
		plt.plot(T_smooth, exp_func(invT_smooth, A2, alpha2), 'r-', label=f'R_x = {A2:.3e} * exp({alpha2:.3e} / T)')
	plt.xlabel('T (K)')
	plt.ylabel('R_x (Ohm)')
	plt.title('Exponential Fit: R_x vs T (model: exp(alpha/T))')
	plt.legend()
	plt.tight_layout()
	plt.savefig('Rx_vs_1overT.png', dpi=200)
	plt.close()

	# 3) Linear fit ln(Rx) vs 1/T
	lnRx = np.array([float(r[5]) for r in new_rows])
	invT_arr = np.array([float(r[4]) for r in new_rows])
	mask2 = np.isfinite(lnRx) & np.isfinite(invT_arr)
	x = invT_arr[mask2]
	y = lnRx[mask2]

	if x.size >= 2:
		slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)
	else:
		slope = intercept = r_value = p_value = std_err = float('nan')

	# plot lnRx vs 1/T
	plt.figure(figsize=(6,4))
	plt.scatter(x, y, label='data')
	if x.size >= 2:
		plt.plot(x, intercept + slope * x, 'r-', label=f'ln(R_x) = {slope:.3e} * (1/T) + {intercept:.3e}\nr = {r_value:.4f}')
	plt.xlabel('1/T (K^-1)')
	plt.ylabel('ln(R_x)')
	plt.title('Linear Fit: ln(R_x) vs 1/T')
	plt.legend()
	plt.tight_layout()
	plt.savefig('lnRx_vs_1overT.png', dpi=200)
	plt.close()

	# print results
	print('Exponential fit Rx = A * exp(alpha * T):')
	print(f'  A = {A} +- {perr[0] if isinstance(perr, (list,tuple,np.ndarray)) else perr}')
	print(f'  alpha = {alpha} +- {perr[1] if isinstance(perr, (list,tuple,np.ndarray)) else perr}')
	print()
	print('Exponential fit Rx = A * exp(alpha / T):')
	print(f'  A = {A2} +- {perr2[0] if isinstance(perr2, (list,tuple,np.ndarray)) else perr2}')
	print(f'  alpha = {alpha2} +- {perr2[1] if isinstance(perr2, (list,tuple,np.ndarray)) else perr2}')
	print()
	print('Linear fit ln(Rx) = slope * (1/T) + intercept:')
	print(f'  slope = {slope}')
	print(f'  intercept = {intercept}')
	print(f'  r (correlation coefficient) = {r_value}')


if __name__ == '__main__':
	main()

