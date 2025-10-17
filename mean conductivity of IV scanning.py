import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

# ===== 导出代表曲线数据保存路径 =====
OUT_DIR = r"F:\data\conductivity\8.21 80C"   # 改成你的输出目录
os.makedirs(OUT_DIR, exist_ok=True)
REP_OUT_CSV = os.path.join(OUT_DIR, "rep_curve_mean_SD_25C.csv")

# ===== 手动剔除异常 pixel（按 substrate, pixel 成对）=====
exclude_pixels = [
    (1, 1),
    (5, 3),
    (9, 4),
    # 继续追加 ...
]

# ===== 1. 加载 Excel 文件 =====
file_path = r"F:\data\8.21 IV 80C.xlsx"  # 改成你的输入路径
xls = pd.ExcelFile(file_path)
sheet_name = xls.sheet_names[0]
df = pd.read_excel(xls, sheet_name=sheet_name, header=None)

# ===== 2. 从首行 AG 列开始读取电压轴（不再假设 -2~2V）=====
START_COL_AG = 32  # 'AG' 在 0 基下标中为 32
row0 = pd.to_numeric(df.iloc[0, START_COL_AG:], errors='coerce').dropna()
voltage_values = row0.to_numpy(dtype=float)    # 动态电压轴
voltage_columns = row0.index.to_list()         # 对应的数据列下标（0-based）
if len(voltage_values) == 0:
    raise ValueError("从首行 AG 列起未读取到任何电压值，请检查原始表头。")

# ===== 3. 提取数据列并命名 =====
# 你的文件：第 4/5/6/12 列分别是 time/substrate/pixel/sample_name（0-based: 3,4,5,11）
current_data = df.iloc[2:, [3, 4, 5, 11] + voltage_columns].copy()
column_names = ['time (h)', 'substrate', 'pixel', 'sample_name'] + list(voltage_values)
current_data.columns = column_names
current_data['time (h)'] = pd.to_numeric(current_data['time (h)'], errors='coerce')

# ===== 4. 计算电导率（就近 ~1V）=====
voltage_target = 1.0
voltage_idx = int(np.argmin(np.abs(voltage_values - voltage_target)))
V_used = float(voltage_values[voltage_idx])
current_data['conductivity'] = pd.to_numeric(current_data.iloc[:, 4 + voltage_idx], errors='coerce') / V_used
print(f"[INFO] 1V 就近匹配使用：{V_used:.2f} V")

# ===== 4.5 按 (substrate, pixel) 手动剔除整条像素曲线 =====
_sub_num = pd.to_numeric(current_data['substrate'], errors='coerce')
_pix_num = pd.to_numeric(current_data['pixel'], errors='coerce')

mask_keep = np.ones(len(current_data), dtype=bool)
removed_total = 0
for s, p in exclude_pixels:
    m = (_sub_num == float(s)) & (_pix_num == float(p))
    removed = int(m.sum())
    if removed > 0:
        mask_keep &= ~m
        removed_total += removed
        print(f"[INFO] 剔除 (substrate={s}, pixel={p})：{removed} 行")
current_data = current_data[mask_keep].copy()
print(f"[INFO] 按 (substrate,pixel) 共剔除 {removed_total} 行；剩余 {len(current_data)} 行")

# ===== 5. 不限制时长：全时长 + 排序 =====
filtered_data = (current_data
                 .dropna(subset=['time (h)', 'conductivity'])
                 .sort_values('time (h)'))

# ===== 5.1 为排序准备一个数值版的 substrate =====
filtered_data['_substrate_num'] = pd.to_numeric(filtered_data['substrate'], errors='coerce')

# ===== 6. 获取样品列表 —— 按样品编号排序（不在标题里展示编号）=====
order_series = (filtered_data
                .groupby('sample_name')['_substrate_num']
                .median()
                .fillna(np.inf)               # 无法转数值的样品排在最后
                .sort_values(kind='mergesort'))
ordered_samples = order_series.index.to_list()[:9]  # 最多 9 个样品
n_rows, n_cols = 3, 3

# ===== 7–10. 每 3 个样品一张图：按各自数据自动定范围，避免裁剪 =====
# ===== 7–10. 每 3 个样品一张图：宽画布 + 统一比例(每页) + 不重叠 =====
SAVE_PNG = True
FIGNAME_PREFIX = "Conductivity_vs_Time_60C_part"
FIGSIZE = (21, 6)   # 更宽的画布，比例更自然
DPI = 200

rep_records = []
chunks = [ordered_samples[i:i+3] for i in range(0, len(ordered_samples), 3)]

# 全局 x 范围（时间轴通常一致）
X_MIN = float(np.nanmin(filtered_data['time (h)']))
X_MAX = float(np.nanmax(filtered_data['time (h)']))
X_PAD = (X_MAX - X_MIN) * 0.03

for fig_idx, chunk in enumerate(chunks, start=1):
    # 计算本页(3个样品)的 y 范围：使用 mean±SD 的联合范围并留 12% 边距
    page_ymin, page_ymax = np.inf, -np.inf
    prepared = []
    for sample in chunk:
        sd = filtered_data[filtered_data['sample_name'] == sample]
        agg = (sd.groupby('time (h)')['conductivity']
                 .agg(mean='mean', std='std', n='count')
                 .reset_index()
                 .sort_values('time (h)'))
        y1 = agg['mean'] - agg['std'].fillna(0)
        y2 = agg['mean'] + agg['std'].fillna(0)
        if len(agg):
            page_ymin = min(page_ymin, float(np.nanmin(y1)))
            page_ymax = max(page_ymax, float(np.nanmax(y2)))
        prepared.append((sample, agg, y1, y2))

    # 边距，防止裁剪
    if np.isfinite(page_ymin) and np.isfinite(page_ymax):
        ypad = (page_ymax - page_ymin) * 0.12
        Y_MIN, Y_MAX = page_ymin - ypad, page_ymax + ypad
    else:
        Y_MIN, Y_MAX = None, None

    # 画布：关闭 constrained_layout，自己控制顶部/底部留白
    fig, axes = plt.subplots(1, 3, figsize=FIGSIZE, dpi=DPI, sharex=True, sharey=False)  # ← 改这里
    axes = np.ravel(axes)

    for ax_idx, (sample, agg, y1, y2) in enumerate(prepared):
        ax = axes[ax_idx]
        ax.plot(agg['time (h)'], agg['mean'], linewidth=2, label='mean of pixels')
        ax.fill_between(agg['time (h)'], y1, y2, alpha=0.25, linewidth=0, label='±1 SD')
        ylo  = float(np.nanmin(y1))
        yhi  = float(np.nanmax(y2))
        ypad = (yhi - ylo) * 0.12
        ax.set_ylim(ylo - ypad, yhi + ypad)
        # 统一坐标范围（同一页对齐，比例一致）
        ax.set_xlim(X_MIN - X_PAD, X_MAX + X_PAD)
        # if Y_MIN is not None and Y_MAX is not None:
           #  ax.set_ylim(Y_MIN, Y_MAX)

        # 样式
        ax.set_title(sample, fontsize=11)          # 子图标题小一点
        ax.set_xlabel("Time (h)", fontsize=10)
        if ax_idx == 0:
            ax.set_ylabel("Conductivity", fontsize=10)
        else:
            ax.set_ylabel("")

        ax.tick_params(labelsize=9)
        ax.grid(True, linestyle='--', alpha=0.4)
        ax.legend(fontsize=9, loc='lower right', frameon=True, framealpha=0.85)

        # 导出代表曲线
        tmp = agg.copy(); tmp.insert(0, 'sample_name', sample)
        rep_records.append(tmp)

    # 删除空轴
    for j in range(len(prepared), 3):
        fig.delaxes(axes[j])

    # 顶部标题与布局：先设 suptitle，再用 tight_layout 预留空间避免重叠
    # fig.suptitle(f"Conductivity vs. Time | 80 °C", fontsize=13, y=0.98)
    fig.tight_layout(pad=0.6, w_pad=0.6, h_pad=0.6)   # ← 新

if SAVE_PNG:
    fig_path = os.path.join(OUT_DIR, f"{FIGNAME_PREFIX}{fig_idx}.png")
    fig.savefig(fig_path, dpi=DPI, bbox_inches='tight', pad_inches=0.02)  
    plt.show()

# ===== 11. 导出代表曲线数据（mean / SD / SEM / n）=====
if rep_records:
    rep_df = pd.concat(rep_records, ignore_index=True)
    rep_df.rename(columns={
        'time (h)': 'time_h',
        'mean': 'sigma_mean',
        'std':  'sigma_std',
        'n':    'n_pixels'
    }, inplace=True)
    # 标准误（便于后续画误差棒）
    rep_df['sigma_sem'] = rep_df['sigma_std'] / np.sqrt(rep_df['n_pixels'].clip(lower=1))
    rep_df.to_csv(REP_OUT_CSV, index=False, encoding='utf-8-sig')
    print(f"[OK] 已导出代表曲线：{REP_OUT_CSV}")
else:
    print("[WARN] 没有可导出的代表曲线数据")
