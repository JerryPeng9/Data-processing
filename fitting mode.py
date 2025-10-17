# -*- coding: utf-8 -*-
"""
轻量化动态混合拟合（三温批处理；锁定 t50；去掉 AIC/AICc 与 ±SE 展示）
模型： ŷ(t) = (1 - w(t)) * (s0 + r t) + w(t) * [ y_inf + B exp(-(t - t50)/tau) ]
权重： w(t) = 1 / (1 + exp(-(t - t50)/s_w))

要点：
- t50 固定为代表曲线（样品均值曲线，平滑后）的峰时刻（每样品单独估计，不参与拟合）
- y_inf ≥ 0，B ≥ 0，tau 有下界，r 默认 ≥ 0
- 先剔除异常像素，再算 mean/SD/SEM；拟合用 SEM 作为权重（可选早期降权）
- 图例和 CSV 默认只导出点估计（不显示/导出 ±SE）
"""

from __future__ import annotations
import re
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

mpl.rcParams['text.usetex'] = False
mpl.rcParams['mathtext.default'] = 'regular'

# ========= (1) 路径与基本配置 =========
FILE_40C = r"F:\data\8.20 IV 40C.xlsx"
FILE_60C = r"F:\data\8.26 IV 60C.xlsx"
FILE_80C = r"F:\data\8.21 IV 80C.xlsx"

OUT_ROOT = Path(r"F:\data\conductivity\9")
OUT_ROOT.mkdir(parents=True, exist_ok=True)

START_COL_AG = 32      # 首行从第 AG 列开始为电压轴（按你的表头调整）
V_TARGET     = 1.0     # 目标电压，自动就近匹配

# 每温度的异常 (substrate, pixel)
EXCLUDE_BY_TEMP = {
    40.0: [(5,6), (8,5), (9,4)],
    60.0: [(5,1), (5,6), (8,5), (9,4)],
    80.0: [(1,1), (5,3), (9,4)],
}

# ========= (2) 过渡宽度、权重与锁定策略 =========
# 统一 s_w 规则（建议三温一致）：s_w = kappa * span
KAPPA_BY_TEMP = {40.0: 0.12, 60.0: 0.12, 80.0: 0.12}
FREE_SW_BY_TEMP = {40.0: False, 60.0: False, 80.0: False}  # 不学习 s_w（固定）
LOCK_T50_BY_TEMP = {40.0: True, 60.0: True, 80.0: True}     # 三温均锁定 t50（峰时刻）

# 早期点处理
EARLY_DROP_H_BY_TEMP = {40.0: 0.0, 60.0: 0.0, 80.0: 0.0}    # 丢弃最早若干小时
WEAKEN_EARLY_WEIGHT_BY_TEMP = {40.0: 0.0, 60.0: 0.0, 80.0: 0.0}  # 早期降权窗口（小时）
EARLY_WEIGHT_SCALE = 4.0

# ========= (3) 画图样式 =========
DPI          = 220
FIGSIZE      = (9.6, 6.0)
LINEWIDTH    = 2.2
USE_SD_SHADE = True
PLOT_WEIGHT  = True

# ========= (4) 约束与导出显示 =========
USE_SEM_WEIGHT   = True
ALLOW_NEG_SLOPE  = False
MIN_TAU_FRAC     = 1/200

SHOW_SE_IN_LEGEND = False   # 图例不显示 ±SE
EXPORT_SE_IN_CSV  = False   # CSV 不导出 *_se 列

# ========= 小工具 =========
def slugify(s: str) -> str:
    s = re.sub(r"[^\w\-_.]+", "_", str(s).strip())
    return re.sub(r"_+", "_", s).strip("_")[:80] or "sample"

def _mm(y, w=5):
    if w <= 1: return y
    k = np.ones(w) / w
    return np.convolve(y, k, mode="same")

def find_split_time(t, y) -> float:
    """代表曲线峰时刻：对 mean 曲线做轻度平滑后取 argmax 的 t。"""
    t = np.asarray(t, float); y = np.asarray(y, float)
    w = max(3, int(len(y)*0.08))   # 平滑窗口 ~8%
    ys = _mm(y, w)
    idx = int(np.argmax(ys))
    if idx <= 1 or idx >= len(t)-2:
        return float(np.median(t))  # 极端情况：取中位时间
    return float(t[idx])

def f_linear(t, s0, r):
    t = np.asarray(t, float)
    return s0 + r*t

def f_exp_with_t50(t, t50, y_inf, B, tau):
    t = np.asarray(t, float)
    tau = max(float(tau), 1e-12)
    return y_inf + B*np.exp(-(t - t50)/tau)

def w_logistic(t, t50, s_w):
    t = np.asarray(t, float)
    s_w = max(float(s_w), 1e-12)
    return 1.0 / (1.0 + np.exp(-(t - t50)/s_w))

def _polyfit_lin(t, y):
    b1, b0 = np.polyfit(t, y, 1)
    r0 = float(b1) if ALLOW_NEG_SLOPE else max(0.0, float(b1))
    return float(b0), r0

def _exp_guess_from_tail(t, y):
    t = np.asarray(t, float); y = np.asarray(y, float)
    span = max(1e-6, t[-1]-t[0])
    y_end   = float(np.median(y[int(0.7*len(y)):])) if len(y) >= 10 else float(y[-1])
    y_start = float(np.median(y[:max(3, len(y)//10)]))
    y_inf0 = max(0.0, y_end)   # 约束非负
    B0     = max(0.0, y_start - y_end)
    tau0   = 0.3*span
    return y_inf0, B0, tau0

# ========= 数据读入 =========
def read_conductance_from_excel(path: str, start_col_ag: int, v_target: float):
    """返回逐像素明细 cur 和实际使用的电压 V_used；不在此处聚合。"""
    xls = pd.ExcelFile(path)
    df  = pd.read_excel(xls, sheet_name=xls.sheet_names[0], header=None)

    row0 = pd.to_numeric(df.iloc[0, start_col_ag:], errors='coerce').dropna()
    voltage_values = row0.to_numpy(float)
    voltage_cols   = row0.index.to_list()
    if len(voltage_values) == 0:
        raise ValueError("未从首行 AG 起读到电压值，检查 START_COL_AG。")

    # time, substrate, pixel, sample_name + 各电压列
    cur = df.iloc[2:, [3, 4, 5, 11] + voltage_cols].copy()
    cur.columns = ['time (h)', 'substrate', 'pixel', 'sample_name'] + list(voltage_values)
    cur['time (h)'] = pd.to_numeric(cur['time (h)'], errors='coerce')

    # 选最接近目标电压的一列，电导=列值/V_used（如原列已是电导，这里改为直接取值）
    vidx = int(np.argmin(np.abs(voltage_values - v_target)))
    V_used = float(voltage_values[vidx])
    cur['conductivity'] = pd.to_numeric(cur.iloc[:, 4 + vidx], errors='coerce') / V_used

    cur = cur.dropna(subset=['time (h)', 'conductivity']).sort_values('time (h)')
    cur['_substrate_num'] = pd.to_numeric(cur['substrate'], errors='coerce')
    return cur, V_used

# ========= 拟合（锁定 t50 版：5参或6参） =========
def fit_dynamic_mixture_light(t, y, sem=None, kappa_sw=0.12, free_sw=False, lock_t50=True):
    """
    lock_t50=True：t50 固定为代表曲线峰时刻（find_split_time）
    free_sw=False：拟合 s0, r, y_inf, B, tau； s_w 固定
    free_sw=True ：拟合 s0, r, y_inf, B, tau, s_w
    """
    t = np.asarray(t, float); y = np.asarray(y, float)
    span = max(1e-6, t[-1]-t[0])

    # —— 初值
    t50_0 = float(find_split_time(t, y))
    left  = t <= t50_0
    right = t >= t50_0

    if left.sum() >= 3:
        s0_0, r_0 = _polyfit_lin(t[left], y[left])
    else:
        s0_0, r_0 = float(y[0]), max(0.0, (y[min(2,len(y)-1)]-y[0]) / max(1e-6, t[min(2,len(t)-1)]-t[0]))

    if right.sum() >= 3:
        y_inf0, B0, tau0 = _exp_guess_from_tail(t[right], y[right])
    else:
        y_inf0, B0, tau0 = _exp_guess_from_tail(t, y)

    # —— s_w：固定或参与拟合
    s_w0 = float(kappa_sw) * span  # 此脚本固定使用常数比例规则

    # —— 边界
    amp = max(1e-9, np.ptp(y))
    ylo = y.min() - 2*amp; yhi = y.max() + 2*amp
    r_lo = -30.0*amp/span if ALLOW_NEG_SLOPE else 0.0
    tau_min = max(MIN_TAU_FRAC*span, 1e-6)

    yinf_lo = 0.0  # y_inf ≥ 0

    if lock_t50:
        if not free_sw:
            # 5 参数：s0, r, y_inf, B, tau（t50 & s_w 固定）
            lb = np.array([ylo, r_lo, yinf_lo, 0.0,       tau_min], float)
            ub = np.array([yhi, 30.0*amp/span, yhi, 6*amp, 10.0*span], float)
            def model(tt, s0, r, y_inf, B, tau):
                w = w_logistic(tt, t50_0, s_w0)
                return (1.0 - w)*f_linear(tt, s0, r) + w*f_exp_with_t50(tt, t50_0, y_inf, B, tau)
            p0 = np.array([s0_0, r_0, y_inf0, B0, tau0], float)
        else:
            # 6 参数：再学 s_w（一般不建议，除非确有需要）
            lb = np.array([ylo, r_lo, yinf_lo, 0.0,       tau_min, span/500], float)
            ub = np.array([yhi, 30.0*amp/span, yhi, 6*amp, 10.0*span, span/5], float)
            def model(tt, s0, r, y_inf, B, tau, s_w):
                w = w_logistic(tt, t50_0, s_w)
                return (1.0 - w)*f_linear(tt, s0, r) + w*f_exp_with_t50(tt, t50_0, y_inf, B, tau)
            p0 = np.array([s0_0, r_0, y_inf0, B0, tau0, s_w0], float)
    else:
        # 不锁 t50（一般用不到；留存）
        if not free_sw:
            lb = np.array([ylo, r_lo, yinf_lo, 0.0,       tau_min, t[0]-0.25*span], float)
            ub = np.array([yhi, 30.0*amp/span, yhi, 6*amp, 10.0*span, t[-1]+0.25*span], float)
            def model(tt, s0, r, y_inf, B, tau, t50):
                w = w_logistic(tt, t50, s_w0)
                return (1.0 - w)*f_linear(tt, s0, r) + w*f_exp_with_t50(tt, t50, y_inf, B, tau)
            p0 = np.array([s0_0, r_0, y_inf0, B0, tau0, t50_0], float)
        else:
            lb = np.array([ylo, r_lo, yinf_lo, 0.0,       tau_min, t[0]-0.25*span, span/500], float)
            ub = np.array([yhi, 30.0*amp/span, yhi, 6*amp, 10.0*span, t[-1]+0.25*span, span/5], float)
            def model(tt, s0, r, y_inf, B, tau, t50, s_w):
                w = w_logistic(tt, t50, s_w)
                return (1.0 - w)*f_linear(tt, s0, r) + w*f_exp_with_t50(tt, t50, y_inf, B, tau)
            p0 = np.array([s0_0, r_0, y_inf0, B0, tau0, t50_0, s_w0], float)

    sigma = np.maximum(sem, 1e-12) if sem is not None else None
    popt, pcov = curve_fit(model, t, y, p0=p0, bounds=(lb, ub),
                           sigma=sigma, absolute_sigma=False, maxfev=120000)
    yhat = model(t, *popt)
    se = np.sqrt(np.diag(pcov)) if pcov is not None else np.full(len(popt), np.nan)

    # 记录 s_w（若学习则为拟合值，否则为固定值）
    if lock_t50 and not free_sw:
        s_w_used = s_w0
    elif lock_t50 and free_sw:
        s_w_used = popt[-1]
    elif (not lock_t50) and free_sw:
        s_w_used = popt[-1]
    else:
        s_w_used = s_w0
    return popt, se, dict(s_w=s_w_used, t50=t50_0), yhat

# ========= 绘图 =========
def add_info_box(ax, params, se, stats, free_sw=False, locked=True):
    def fmt_val(v):
        try: return f"{float(v):.4g}"
        except Exception: return str(v)
    if locked:
        if not free_sw:
            (s0,r,yinf,B,tau) = params
            lines = [
                "Dynamic mix (5-param, t50 locked)",
                f"s0={fmt_val(s0)}, r={fmt_val(r)}",
                f"y_inf={fmt_val(yinf)}, B={fmt_val(B)}",
                f"tau={fmt_val(tau)}, t50={fmt_val(stats.get('t50', np.nan))}",
                f"s_w={fmt_val(stats.get('s_w', np.nan))}",
            ]
        else:
            (s0,r,yinf,B,tau,sw) = params
            lines = [
                "Dynamic mix (6-param, t50 locked, learn s_w)",
                f"s0={fmt_val(s0)}, r={fmt_val(r)}",
                f"y_inf={fmt_val(yinf)}, B={fmt_val(B)}",
                f"tau={fmt_val(tau)}, t50={fmt_val(stats.get('t50', np.nan))}",
                f"s_w={fmt_val(sw)}",
            ]
    else:
        if not free_sw:
            (s0,r,yinf,B,tau,t50) = params
            lines = [
                "Dynamic mix (6-param)",
                f"s0={fmt_val(s0)}, r={fmt_val(r)}",
                f"y_inf={fmt_val(yinf)}, B={fmt_val(B)}",
                f"tau={fmt_val(tau)}, t50={fmt_val(t50)}",
                f"s_w={fmt_val(stats.get('s_w', np.nan))}",
            ]
        else:
            (s0,r,yinf,B,tau,t50,sw) = params
            lines = [
                "Dynamic mix (7-param, learn s_w)",
                f"s0={fmt_val(s0)}, r={fmt_val(r)}",
                f"y_inf={fmt_val(yinf)}, B={fmt_val(B)}",
                f"tau={fmt_val(tau)}, t50={fmt_val(t50)}",
                f"s_w={fmt_val(sw)}",
            ]
    ax.text(0.02, 0.98, "\n".join(lines), transform=ax.transAxes, va="top", ha="left",
            fontsize=10, bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.85, edgecolor="0.6"))

def plot_and_save(sample, temp_C, V_used, g, popt, se, stats, out_dir, free_sw=False, locked=True):
    t_all = g['time (h)'].to_numpy(float)
    y_all = g['mean'].to_numpy(float)

    fig, ax = plt.subplots(figsize=FIGSIZE, dpi=DPI)

    # 主曲线（均值）
    ax.plot(t_all, y_all, lw=LINEWIDTH, label='mean of pixels')

    # 阴影（±1 SD）
    if USE_SD_SHADE:
        y1v = g['mean'] - g['std'].fillna(0)
        y2v = g['mean'] + g['std'].fillna(0)
        ax.fill_between(t_all, y1v, y2v, alpha=0.25, linewidth=0, label='±1 SD')

    # 拟合曲线
    tt = np.linspace(t_all.min(), t_all.max(), 900)
    t50 = stats.get('t50', float(find_split_time(t_all, y_all)))
    if locked:
        if not free_sw:
            s0,r,yinf,B,tau = popt
            s_w = stats.get('s_w', 0.0)
        else:
            s0,r,yinf,B,tau,s_w = popt
    else:
        if not free_sw:
            s0,r,yinf,B,tau,t50 = popt
            s_w = stats.get('s_w', 0.0)
        else:
            s0,r,yinf,B,tau,t50,s_w = popt

    y_lin = f_linear(tt, s0, r)
    y_exp = f_exp_with_t50(tt, t50, yinf, B, tau)
    w_full = w_logistic(tt, t50, s_w)
    y_mix  = (1.0 - w_full) * y_lin + w_full * y_exp

    ax.plot(tt, y_mix, lw=LINEWIDTH, alpha=0.95, label='Dynamic composite')
    # 可视化两段“裸曲线”
    ax.plot(tt, y_lin, linestyle='--', linewidth=1.6, alpha=0.9, label='Linear part')
    ax.plot(tt, y_exp, linestyle='--', linewidth=1.6, alpha=0.9, label='Exponential part')
    # 标出交接中心
    ax.axvline(t50, ls=':', lw=1.2, alpha=0.7, label='t50 (locked)')

    ax.set_title(f"{sample}  ({temp_C:g} °C)")
    ax.set_xlabel("Time (h)")
    ax.set_ylabel(f"Conductivity @ ~{V_used:.2f} V (S)")
    ax.grid(True, linestyle='--', alpha=0.4)

    # 权重曲线
    handles1, labels1 = ax.get_legend_handles_labels()
    if PLOT_WEIGHT:
        ax2 = ax.twinx()
        ax2.plot(tt, w_full, lw=1.8, alpha=0.7, linestyle='--', label='w(t)')
        ax2.set_ylim(-0.05, 1.05)
        ax2.set_ylabel('Weight w(t)')
        handles2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(handles1 + handles2, labels1 + labels2, loc='lower right')
    else:
        ax.legend(handles1, labels1, loc='lower right')

    add_info_box(ax, popt, se, stats, free_sw=free_sw, locked=locked)

    try:
        fig.tight_layout()
    except Exception:
        fig.subplots_adjust(left=0.12, right=0.88, top=0.88, bottom=0.12)

    out_png = out_dir / f"fit_mix_lockt50_{slugify(sample)}.png"
    fig.savefig(out_png, dpi=DPI, bbox_inches='tight'); plt.close(fig)
    print(f"[OK] 保存：{out_png}")

# ========= 主流程（单温度） =========
def run_one_temperature(file_path: str, temp_C: float, out_root: Path, exclude_pairs):
    out_dir = out_root / f"{int(temp_C)}C"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 读取逐像素明细
    cur, V_used = read_conductance_from_excel(file_path, START_COL_AG, V_TARGET)

    # 剔除异常像素（按 substrate, pixel）
    if exclude_pairs:
        _sub = pd.to_numeric(cur['substrate'], errors='coerce')
        _pix = pd.to_numeric(cur['pixel'],     errors='coerce')
        mask_keep = np.ones(len(cur), dtype=bool)
        for s, p in exclude_pairs:
            mask_keep &= ~((_sub == float(s)) & (_pix == float(p)))
        cur = cur[mask_keep].copy()

    # 剔除后重算代表曲线（均值/SD/n）
    agg = (cur.groupby(['sample_name', 'time (h)'])['conductivity']
             .agg(mean='mean', std='std', n='count')
             .reset_index()
             .sort_values(['sample_name', 'time (h)']))

    if agg.empty:
        print(f"[WARN] {temp_C:g}°C：剔除后无有效数据，跳过。")
        return

    # 样品顺序（以 substrate 中位数排序）
    cur['_substrate_num'] = pd.to_numeric(cur['substrate'], errors='coerce')
    order = (cur.groupby('sample_name')['_substrate_num'].median()
               .fillna(np.inf).sort_values(kind='mergesort'))
    samples = [s for s in order.index.to_list() if s in set(agg['sample_name'])]

    # 本温度策略
    kappa_mode = float(KAPPA_BY_TEMP.get(temp_C, 0.12))
    free_sw    = bool(FREE_SW_BY_TEMP.get(temp_C, False))
    lock_t50   = bool(LOCK_T50_BY_TEMP.get(temp_C, True))
    early_drop = float(EARLY_DROP_H_BY_TEMP.get(temp_C, 0.0))
    weaken_hrs = float(WEAKEN_EARLY_WEIGHT_BY_TEMP.get(temp_C, 0.0))

    rows = []
    for sample in samples:
        g = agg[agg['sample_name']==sample].sort_values('time (h)')
        if g.empty:
            continue

        # 丢弃最早若干小时
        if early_drop > 0:
            tmin = g['time (h)'].min()
            g = g[g['time (h)'] >= (tmin + early_drop)]
        if len(g) < 6 or (g['time (h)'].max() - g['time (h)'].min()) <= 0:
            print(f"[WARN] {sample}@{temp_C:g}°C: 点数不足/时间跨度为 0，跳过。")
            continue

        t_all = g['time (h)'].to_numpy(float)
        y_all = g['mean'].to_numpy(float)

        # 权重（SEM），可选早期降权
        if USE_SEM_WEIGHT:
            sem_all = (g['std'].fillna(0.0) / np.sqrt(g['n'].clip(lower=1))).to_numpy(float)
            if weaken_hrs > 0:
                t0 = t_all.min()
                early_mask = (t_all - t0) < weaken_hrs
                if early_mask.any():
                    sem_all = sem_all.copy()
                    sem_all[early_mask] *= max(1.0, float(EARLY_WEIGHT_SCALE))
        else:
            sem_all = None

        try:
            popt, se, stats, _ = fit_dynamic_mixture_light(
                t_all, y_all, sem=sem_all, kappa_sw=kappa_mode, free_sw=free_sw, lock_t50=lock_t50
            )
        except Exception as e:
            print(f"[WARN] {sample}@{temp_C:g}°C: 拟合失败：{e}")
            continue

        # 画图
        plot_and_save(sample, temp_C, V_used, g, popt, se, stats, out_dir,
                      free_sw=free_sw, locked=lock_t50)

        # 记录（按开关决定是否导出 *_se）
        if lock_t50 and not free_sw:
            (s0,r,yinf,B,tau) = popt
            (s0e,re,yie,Be,taue) = se if se is not None else (np.nan,)*5
            row = dict(
                sample_name=sample, temp_C=temp_C, V_used=V_used, n_pts=len(t_all),
                s0=s0, r=r, y_inf=yinf, B=B, tau=tau, t50=stats.get('t50', np.nan),
                s_w=stats.get('s_w', np.nan)
            )
            if EXPORT_SE_IN_CSV:
                row.update(dict(s0_se=s0e, r_se=re, y_inf_se=yie, B_se=Be, tau_se=taue))
            rows.append(row)
        elif lock_t50 and free_sw:
            (s0,r,yinf,B,tau,sw) = popt
            (s0e,re,yie,Be,taue,swe) = se if se is not None else (np.nan,)*6
            row = dict(
                sample_name=sample, temp_C=temp_C, V_used=V_used, n_pts=len(t_all),
                s0=s0, r=r, y_inf=yinf, B=B, tau=tau, t50=stats.get('t50', np.nan), s_w=sw
            )
            if EXPORT_SE_IN_CSV:
                row.update(dict(s0_se=s0e, r_se=re, y_inf_se=yie, B_se=Be, tau_se=taue, s_w_se=swe))
            rows.append(row)
        else:
            # 非锁定模式（备用）
            if not free_sw:
                (s0,r,yinf,B,tau,t50) = popt
                (s0e,re,yie,Be,taue,t50e) = se if se is not None else (np.nan,)*6
                row = dict(
                    sample_name=sample, temp_C=temp_C, V_used=V_used, n_pts=len(t_all),
                    s0=s0, r=r, y_inf=yinf, B=B, tau=tau, t50=t50, s_w=stats.get('s_w', np.nan)
                )
                if EXPORT_SE_IN_CSV:
                    row.update(dict(s0_se=s0e, r_se=re, y_inf_se=yie, B_se=Be, tau_se=taue, t50_se=t50e))
                rows.append(row)
            else:
                (s0,r,yinf,B,tau,t50,sw) = popt
                (s0e,re,yie,Be,taue,t50e,swe) = se if se is not None else (np.nan,)*7
                row = dict(
                    sample_name=sample, temp_C=temp_C, V_used=V_used, n_pts=len(t_all),
                    s0=s0, r=r, y_inf=yinf, B=B, tau=tau, t50=t50, s_w=sw
                )
                if EXPORT_SE_IN_CSV:
                    row.update(dict(s0_se=s0e, r_se=re, y_inf_se=yie, B_se=Be, tau_se=taue, t50_se=t50e, s_w_se=swe))
                rows.append(row)

    if rows:
        df_out = pd.DataFrame(rows)
        csv_path = out_dir / f'params_mix_lockt50_{int(temp_C)}C.csv'
        df_out.to_csv(csv_path, index=False, encoding='utf-8-sig')
        print(f"[OK] 导出参数：{csv_path}")
    else:
        print(f"[WARN] {int(temp_C)}°C：无成功拟合的样品。")

# ========= 批处理入口 =========
if __name__ == '__main__':
    CONFIGS = [
        (FILE_40C, 40.0, EXCLUDE_BY_TEMP.get(40.0, [])),
        (FILE_60C, 60.0, EXCLUDE_BY_TEMP.get(60.0, [])),
        (FILE_80C, 80.0, EXCLUDE_BY_TEMP.get(80.0, [])),
    ]
    for fp, tc, ex in CONFIGS:
        print(f"\n=== 处理 {tc:g} °C：{fp} ===")
        run_one_temperature(fp, tc, OUT_ROOT, ex)

    # 合并三个温度的参数
    all_csv = []
    for tc in (40, 60, 80):
        f = OUT_ROOT / f"{tc}C" / f"params_mix_lockt50_{tc}C.csv"
        if f.exists():
            all_csv.append(pd.read_csv(f))
    if all_csv:
        df_all = pd.concat(all_csv, ignore_index=True)
        merged_path = OUT_ROOT / "params_mix_lockt50_ALL.csv"
        df_all.to_csv(merged_path, index=False, encoding='utf-8-sig')
        print(f"[OK] 合并导出：{merged_path}")
