import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ========= 基本配置 =========
file_path = r"F:\data\8.26 IV 60C.xlsx"
experiment_date = "26-8-2025"
aging_condition = "illumination"

# 仅导出 PNG 到这个目录
SAVE_ROOT = r"F:\data\8.26 IV"
os.makedirs(SAVE_ROOT, exist_ok=True)

EXCLUDE_PAIRS = set()

MANUAL_TEMP_TEXT_GLOBAL = "60.0 °C"
MANUAL_TEMP_BY_SUBSTRATE = {}

# ========= 读入 =========
xls = pd.ExcelFile(file_path)
df  = pd.read_excel(xls, sheet_name=xls.sheet_names[0], header=None)

# 电压轴：第 0 行、从第 32 列起
voltage_values = pd.to_numeric(df.iloc[0, 32:], errors='coerce').astype(float).values
current_columns = list(voltage_values)

# 规范表
df_data = df.copy()
df_data.columns = df_data.iloc[0]
df_data = df_data.drop(index=0).reset_index(drop=True)

# 关键列 + 电流列
df_curr = df_data.loc[:, ['time (s)', 'substr.', 'pixel'] + list(df_data.columns[32:])].copy()
df_curr.columns = ['time_h', 'substrate', 'pixel'] + current_columns

# 样品名（原表第 12 列，索引 11）
df_curr['sample_name'] = df.iloc[1:, 11].reset_index(drop=True)

# 仅保留有效时间
df_curr['time_h'] = pd.to_numeric(df_curr['time_h'], errors='coerce')
df_curr = df_curr[df_curr['time_h'].notna()].reset_index(drop=True)

# 剔除异常对
if EXCLUDE_PAIRS:
    df_curr = df_curr[~df_curr.apply(lambda r: (int(r['substrate']), int(r['pixel'])) in EXCLUDE_PAIRS, axis=1)]

# —— 时间着色：浅色=初始，深色=后期（viridis_r），颜色条自下而上 ——
cmap = plt.cm.viridis_r
tmin, tmax = float(df_curr['time_h'].min()), float(df_curr['time_h'].max())
norm = plt.Normalize(tmin, tmax) if tmax != tmin else plt.Normalize(tmin - 0.5, tmax + 0.5)

# ========= 每个 substrate 一张 2×3 大图（右侧留出颜色条专栏） =========
substrates = sorted(df_curr['substrate'].dropna().astype(int).unique().tolist())

for sub in substrates:
    g_sub = df_curr[df_curr['substrate'] == sub].copy()
    if g_sub.empty:
        continue

    sample_name = (
        g_sub['sample_name'].dropna().astype(str).mode().iloc[0]
        if not g_sub['sample_name'].dropna().empty else f"Sample_{sub}"
    )
    temp_text = MANUAL_TEMP_BY_SUBSTRATE.get(sub, MANUAL_TEMP_TEXT_GLOBAL)

    pixels = sorted(g_sub['pixel'].dropna().astype(int).unique().tolist())[:6]

    # —— 子图变小：用 3 列数据 + 1 列窄色条；同时整体 figsize 稍小 ——
    fig = plt.figure(figsize=(16, 10))  # 想更小可调成 (14, 9) 或 (12, 8)
    gs = fig.add_gridspec(
        nrows=2, ncols=4,
        width_ratios=[1, 1, 1, 0.05],   # 最后一列是颜色条专用列（不会重叠）
        left=0.06, right=0.96, bottom=0.10, top=0.88,
        wspace=0.35, hspace=0.35        # 加大间距让子图更“显小”
    )

    # 创建 2×3 的六个子图（第 4 列留给颜色条）
    axes = []
    for r in range(2):
        for c in range(3):
            axes.append(fig.add_subplot(gs[r, c]))

    for i in range(6):
        ax = axes[i]
        if i < len(pixels):
            px = pixels[i]
            g_px = g_sub[g_sub['pixel'] == px]
            for _, row in g_px.iterrows():
                color = cmap(norm(float(row['time_h'])))
                yvals = pd.to_numeric(row[current_columns], errors='coerce').values
                if yvals.size == voltage_values.size:
                    ax.plot(voltage_values, yvals, color=color, alpha=0.95, linewidth=1.0)

            ax.set_title(f"Pixel {px}", fontsize=18, pad=6)
            ax.set_ylabel("J (mA/cm²)", fontsize=16, labelpad=12)  # 原来没写 labelpad 或者是 2 → 12
# 如果已经有：ax.yaxis.labelpad = 2，把它改成：
            ax.grid(True, alpha=0.30)
            if i // 3 == 1:
                ax.set_xlabel("Voltage (V)", fontsize=16)
            else:
                ax.set_xticklabels([])
            ax.tick_params(labelsize=9)
            ax.ticklabel_format(style='plain', axis='y')
        else:
            ax.set_visible(False)

    # —— 颜色条：专用轴，不与子图重叠 ——
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cax = fig.add_subplot(gs[:, 3])  # 第 4 列（跨两行）
    cbar = fig.colorbar(sm, cax=cax, orientation='vertical')
    cbar.set_label("Time(h)", fontsize=13)
    cbar.ax.tick_params(labelsize=10)

    fig.suptitle(
        f"{sample_name}| T = {temp_text}\n"
        f"Experiment Date: {experiment_date}|Aging: {aging_condition}",
        fontsize=20, fontweight='bold'
    )

    safe_name = "".join(ch if ch.isalnum() or ch in "-_ " else "_" for ch in str(sample_name))
    out_png = os.path.join(SAVE_ROOT, f"{safe_name}_Sub{sub}.png")
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    print(f"[Saved] {out_png}")

print("完成：子图缩小，颜色条独立一列，绝不与子图重叠；仅导出 PNG。")
