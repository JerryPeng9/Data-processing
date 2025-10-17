import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# =========================
# 0) 参数
# =========================
file_glv = r"F:\data\8.26 GLV 60C.xlsx"      # 恒电流（GLV）数据
file_iv  = r"F:\data\8.26 IV 60C.xlsx"       # IV 扫描数据

TIME_MAX_H   = 100          # 仅绘制前 100 小时
TARGET_V     = 1.0          # IV 扫描取 1V 计算 I/V
BASELINE_MODE= '1'   # 'N_POINTS' 或 'TIME_WINDOW'
GLV_BASELINE_K = 1   # 1=第1个有效点；2=第2个；3=第3个……

BASELINE_T_H = 0.5          # 若用时间窗：起始 0.5 小时内
EPS          = 1e-30        # 避免除零
IV_BASELINE_K = 1   # 1=第1个有效点；2=第2个；3=第3个……
MAX_PANELS   = 9            # 最多显示 9 个样品面板

# =========================
# 1) 一些小工具
def normalize_sigma_e(df, by=('test_type','sample_name','pixel')):
    """
    每条曲线（test_type × sample_name × pixel）内归一化：
      - IV ：基线 = 按 time_h 升序的第 K 个有效 σ_e（K=IV_BASELINE_K）
      - GLV：基线 = 按 time_h 升序的第 K 个有效 σ_e（K=GLV_BASELINE_K）
            （这里的 σ_e 已由 I / V_inf 计算，等价于“第一次稳态电压点”的电导）
      - 有效 = 非 NaN 且非无穷；若有效点数 < K，则回退到最后一个有效点
    """
    def _one(g):
        g = g.sort_values('time_h').copy()
        if len(g) == 0:
            g['σ_e_norm'] = np.nan
            return g

        s  = pd.to_numeric(g['σ_e'], errors='coerce').replace([np.inf, -np.inf], np.nan)
        tt = str(g['test_type'].iloc[0]).upper()

        s_valid = s.dropna().reset_index(drop=True)
        if len(s_valid) == 0:
            baseline = np.nan
        else:
            if tt == 'IV':
                k = max(1, int(IV_BASELINE_K))
            else:  # 'GLV' 或其他都按 GLV 处理
                k = max(1, int(GLV_BASELINE_K))
            idx = min(k - 1, len(s_valid) - 1)  # 不足K个回退到最后一个
            baseline = s_valid.iloc[idx]

        g['σ_e_norm'] = s / baseline if (np.isfinite(baseline) and abs(baseline) >= EPS) else np.nan
        return g

    return (df.groupby(list(by), sort=False, group_keys=False)
              .apply(_one)
              .reset_index(drop=True))

def drop_if_y_exceeds(df, y_col='σ_e_norm', limit=15.0, min_points=2, mode='all', use_abs=False):
    """
    剔除整条曲线的规则：
      - 分组键: (test_type, sample_name, pixel)
      - mode='any'：只要该组内有任意点 > limit 就剔除（默认）
      - mode='all'：该组内所有有效点都 > limit 才剔除
      - use_abs=True：用 |y| 与 limit 比较
      - min_points：至少有这么多有效点才参与判断
    """
    bad = []
    for keys, g in df.groupby(['test_type','sample_name','pixel'], sort=False):
        s = pd.to_numeric(g[y_col], errors='coerce').dropna()
        if len(s) < min_points:
            continue
        if use_abs:
            s = s.abs()
        cond = (s > limit)
        hit = cond.any() if mode == 'any' else cond.all()
        if hit:
            bad.append(keys)

    if not bad:
        return df

    keep_mask = pd.Series(True, index=df.index)
    for tt, sn, px in bad:
        keep_mask &= ~((df['test_type']==tt) & (df['sample_name']==sn) & (df['pixel']==px))
    return df[keep_mask].copy()

def drop_if_y_below(df, y_col='σ_e_norm', threshold=-10.0, min_points=2, mode='any', use_abs=False):
    """
    按组(test_type, sample_name, pixel)剔除整条曲线：
      - 条件：y<threshold（默认 0）
      - mode='any'：组内任意点满足条件就剔除；mode='all'：需全部点满足
      - use_abs=True：按 |y| 与阈值比较
      - min_points：有效点少于此值不参与判断
    """
    bad = []
    for keys, g in df.groupby(['test_type','sample_name','pixel'], sort=False):
        s = pd.to_numeric(g[y_col], errors='coerce').dropna()
        if len(s) < min_points:
            continue
        if use_abs:
            s = s.abs()
        cond = (s < threshold)
        hit = cond.any() if mode == 'any' else cond.all()
        if hit:
            bad.append(keys)

    if not bad:
        return df

    keep = pd.Series(True, index=df.index)
    for tt, sn, px in bad:
        keep &= ~((df['test_type']==tt) & (df['sample_name']==sn) & (df['pixel']==px))
    return df[keep].copy()

# =========================
# 2) 读取并处理 GLV（恒电流）为 σ_e
#    —— 这里复用你之前的列位与电流换算逻辑 —— 
# =========================
def load_glv_sigma_e(xlsx_path):
    df = pd.read_excel(xlsx_path, sheet_name=0, header=0)

    # 列与基础字段
    voltage_columns = df.columns[32:32+601]                 # 601 个电压点
    df['sample_name'] = df.iloc[:, 11].astype('string').str.strip()
    df['time_h']      = pd.to_numeric(df.iloc[:, 3],  errors='coerce')
    df['current_A']   = pd.to_numeric(df.iloc[:, 28], errors='coerce') * 1e-9
    if 'pixel' not in df.columns: df['pixel'] = 1

    # —— 从电压波形估计稳态电压 V_inf，然后 σ_e = I / V_inf ——
    # 轻量稳态估计：尾窗均值（避免把整套清洗函数都贴进来太臃肿）
    def _steady_voltage(vs, tail_win=30):
        v = pd.to_numeric(vs, errors='coerce').to_numpy(dtype=float)
        v = v[np.isfinite(v)]
        if v.size == 0:
            return np.nan
        if v.size <= tail_win:
            return float(np.nanmean(v))
        return float(np.nanmean(v[-tail_win:]))

    def _row_sigma_e(row):
        cur = row['current_A']
        if not np.isfinite(cur):
            return np.nan
        V_inf = _steady_voltage(row[voltage_columns])
        return cur / V_inf if (np.isfinite(V_inf) and abs(V_inf) > EPS) else np.nan

    df['σ_e'] = df.apply(_row_sigma_e, axis=1)

    out = df[['sample_name','pixel','time_h','σ_e']].copy()
    out['test_type'] = 'GLV'
    return out

df_glv = load_glv_sigma_e(file_glv)

# =========================
# 3) 读取并处理 IV 扫描为 σ_e
#    —— 取最接近 TARGET_V 的列，σ_e = I/V —— 
# =========================
def load_iv_sigma_e(xlsx_path, target_v=TARGET_V):
    xls = pd.ExcelFile(xlsx_path)
    df  = pd.read_excel(xls, sheet_name=xls.sheet_names[0], header=None)

    # 按你原脚本：第 33~133 列是 101 个电压点
    voltage_values = np.round(np.linspace(-2, 2, 101), 5)
    voltage_cols   = list(range(32, 32+len(voltage_values)))

    use_cols   = [3,4,5,11] + voltage_cols
    current_df = df.iloc[2:, use_cols].copy()
    column_names = ['time_h', 'substrate', 'pixel', 'sample_name'] + list(voltage_values)
    current_df.columns = column_names

    # 数值化
    current_df['time_h'] = pd.to_numeric(current_df['time_h'], errors='coerce')
    for v in voltage_values:
        current_df[v] = pd.to_numeric(current_df[v], errors='coerce')

    # 选择最接近的电压列并算 I/V
    v_idx = int(np.argmin(np.abs(voltage_values - target_v)))
    v_sel = float(voltage_values[v_idx])
    current_df['σ_e'] = current_df[v_sel] / v_sel

    out = current_df[['sample_name','pixel','time_h','σ_e']].copy()
    out['sample_name'] = out['sample_name'].astype('string').str.strip()
    out['test_type'] = 'IV'
    return out

df_iv = load_iv_sigma_e(file_iv, TARGET_V)

# =========================
# 4) 合并、限时、归一化
# =========================
df_all = pd.concat([df_glv, df_iv], ignore_index=True)
df_all = df_all[pd.to_numeric(df_all['time_h'], errors='coerce') <= TIME_MAX_H].copy()
df_all = normalize_sigma_e(df_all, by=('test_type','sample_name','pixel'))
df_all = drop_if_y_exceeds(df_all, y_col='σ_e_norm', limit=10.0, mode='any', use_abs=False)
df_all = drop_if_y_below(df_all, y_col='σ_e_norm', threshold=0.0, mode='any')
# =========================
# =========================
# 5) 绘图：每个样品一个面板，GLV 与 IV 同轴叠画（每个子图都显示刻度+各自图例）
# =========================
# 样品顺序：按出现顺序最多取 MAX_PANELS
sample_order_glv = df_glv['sample_name'].dropna().drop_duplicates().tolist()
sample_order_iv  = df_iv['sample_name'].dropna().drop_duplicates().tolist()
sample_names = []
for s in sample_order_glv + sample_order_iv:
    if s not in sample_names:
        sample_names.append(s)
sample_names = sample_names[:MAX_PANELS]
if len(sample_names) == 0:
    raise ValueError("没有可绘制的数据。")

# 颜色/标记
C_GLV, MK_GLV = 'tab:blue', 'o'
C_IV,  MK_IV  = 'tab:red',  's'

# 不共享坐标轴，确保所有子图都显示刻度数字
cols = 3
rows = 3
fig, axes = plt.subplots(rows, cols, figsize=(15, 12), dpi=150, sharex=False, sharey=False)
axes = axes.flatten()
fig.subplots_adjust(hspace=0.4, wspace=0.25)

for i, sample in enumerate(sample_names):
    ax = axes[i]
    data_s = df_all[df_all['sample_name'] == sample].copy().sort_values('time_h')

    glv_labeled = False
    iv_labeled  = False

    # GLV
    d_glv = data_s[data_s['test_type']=='GLV']
    for _, g in d_glv.groupby('pixel', sort=False):
        g = g.sort_values('time_h')
        ax.plot(g['time_h'], g['σ_e_norm'],
                color=C_GLV, marker=MK_GLV, linewidth=1, markersize=3, alpha=0.9,
                label=('GLV' if not glv_labeled else '_nolegend_'))
        glv_labeled = True

    # IV
    d_iv = data_s[data_s['test_type']=='IV']
    for _, g in d_iv.groupby('pixel', sort=False):
        g = g.sort_values('time_h')
        ax.plot(g['time_h'], g['σ_e_norm'],
                color=C_IV, marker=MK_IV, linewidth=1, markersize=3, alpha=0.9,
                label=('IV' if not iv_labeled else '_nolegend_'))
        iv_labeled = True

    ax.axhline(1.0, linestyle='--', color='gray', linewidth=0.8, alpha=0.6)
    ax.set_title(str(sample), fontsize=12)
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.set_xlim(0, TIME_MAX_H)

    # 确保每个子图都显示刻度数字
    ax.tick_params(labelsize=10, labelleft=True, labelbottom=True)

    # 每个子图自己的图例（仅 GLV/IV 两项；无边框）
    leg = ax.legend(loc='best', fontsize=8, frameon=False, ncol=2)
    if leg is not None:
        # 可选：进一步确保没有任何边框/底
        leg.get_frame().set_facecolor('none')
        leg.get_frame().set_edgecolor('none')

# 删除多余子图（如果不足 9 个）
for j in range(len(sample_names), len(axes)):
    fig.delaxes(axes[j])

# 全局轴标题（子图内不再 set_xlabel/set_ylabel）
fig.supxlabel("Time (h)", fontsize=16)
fig.suptitle(f"GLV vs IV — Normalized Electronic Conductance (baseline={BASELINE_MODE})",
             fontsize=12, fontweight='bold')
# 全局 Y 轴标签（左侧）
fig.supylabel("Normalized Electronic Conductance", fontsize=16)  # 可选: x=0.04 微调左右位置
fig.subplots_adjust(left=0.1)  # 如文字太靠边，可略微增大左边距
plt.show()