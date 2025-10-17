# -*- coding: utf-8 -*-
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ========= 基本配置 =========
file_path = r"F:\data\8.20 IV 40C.xlsx"
experiment_date = "20-8-2025"
aging_condition = "illumination"

# 仅导出 PNG 到这个目录
SAVE_ROOT = r"F:\data\8.20 IV"
os.makedirs(SAVE_ROOT, exist_ok=True)

# 剔除的 (substrate, pixel) 对
EXCLUDE_PAIRS = set()

# 温度文本（全局/按 substrate 单独覆盖）
MANUAL_TEMP_TEXT_GLOBAL = "40.0 °C"
MANUAL_TEMP_BY_SUBSTRATE = {
    # 例如：5: "40.0 °C"
}

# ========= 读入 & 整理 =========
xls = pd.ExcelFile(file_path)
df  = pd.read_excel(xls, sheet_name=xls.sheet_names[0], header=None)

# 电压轴：第 0 行、从第 32 列起
voltage_values = pd.to_numeric(df.iloc[0, 32:], errors='coerce').astype(float).values
current_columns = list(voltage_values)  # 用浮点电压值作为列名

# 规范表头
df_data = df.copy()
df_data.columns = df_data.iloc[0]
df_data = df_data.drop(index=0).reset_index(drop=True)

# 关键列 + 电流列拼接
df_curr = df_data.loc[:, ['time (s)', 'substr.', 'pixel'] + list(df_data.columns[32:])].copy()
df_curr.columns = ['time_h', 'substrate', 'pixel'] + current_columns  # 注意：此处时间列虽叫 (s)，但本数据已是“小时”
df_curr['sample_name'] = df.iloc[1:, 11].reset_index(drop=True)

# 清洗：仅保留有效时间
df_curr['time_h'] = pd.to_numeric(df_curr['time_h'], errors='coerce')
df_curr = df_curr[df_curr['time_h'].notna()].reset_index(drop=True)

# 剔除异常对
if EXCLUDE_PAIRS:
    df_curr = df_curr[~df_curr.apply(lambda r: (int(r['substrate']), int(r['pixel'])) in EXCLUDE_PAIRS, axis=1)]

# ========= 工具函数 =========
def _safe_name(s: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_ " else "_" for ch in str(s))

def _get_sample_name(group: pd.DataFrame, fallback: str) -> str:
    ser = group['sample_name'].dropna().astype(str)
    return (ser.mode().iloc[0] if not ser.empty else fallback)

def _pick_row_by_time(g_px: pd.DataFrame, time_target=1, scan_index=None):
    """
    从某个像素的多次扫描中，挑选一条：
    - 若给定 time_target（小时），返回与其“最接近”的一次；
    - 否则按时间排序后，使用 scan_index（默认 -1，即最新一次；支持负索引）。
    返回：(row_series, chosen_time_h, idx_in_group)
    """
    g_px = g_px.copy()
    g_px = g_px.sort_values(by='time_h', kind='mergesort').reset_index(drop=True)

    if time_target is not None:
        # 选最近的一次
        diffs = (g_px['time_h'].astype(float) - float(time_target)).abs()
        idx = int(diffs.idxmin())
    else:
        # 默认取最新一次
        if scan_index is None:
            scan_index = -1
        idx = int(np.arange(len(g_px))[scan_index])

    row = g_px.iloc[idx]
    return row, float(row['time_h']), idx

# ========= 主函数：单次 IV 扫描（单个 substrate & pixel） =========
def plot_single_iv_scan(
    substrate: int,
    pixel: int,
    time_target: float | None = None,   # 指定小时；若提供，将选择“最接近”的一次
    scan_index: int | None = None,      # 不指定 time_target 时生效；按时间排序后的序号，默认 -1（最新）
    line_width: float = 1.4,
    alpha: float = 0.98,
    show_points: bool = False,
) -> str:
    """
    返回导出的 PNG 文件路径（若失败则抛出异常）。
    """
    # 过滤到指定 substrate & pixel
    g_sub = df_curr[df_curr['substrate'].astype(float) == float(substrate)]
    if g_sub.empty:
        raise ValueError(f"找不到 substrate={substrate} 的数据。")

    g_px = g_sub[g_sub['pixel'].astype(float) == float(pixel)]
    if g_px.empty:
        raise ValueError(f"在 substrate={substrate} 中找不到 pixel={pixel} 的数据。")

    # 选择一条扫描
    row, chosen_t, idx = _pick_row_by_time(g_px, time_target=time_target, scan_index=scan_index)

    # 取样品名与温度文本
    sample_name = _get_sample_name(g_sub, fallback=f"Sample_{substrate}")
    temp_text   = MANUAL_TEMP_BY_SUBSTRATE.get(int(substrate), MANUAL_TEMP_TEXT_GLOBAL)

    # Y 值（电流密度）
    yvals = pd.to_numeric(row[current_columns], errors='coerce').values
    xvals = voltage_values
    if yvals.size != xvals.size:
        raise RuntimeError("电压列与电流列长度不一致，无法绘图。")

    # 绘图
    fig, ax = plt.subplots(figsize=(6.4, 4.8))  # 小而清晰
    ax.plot(xvals, yvals, linewidth=line_width, alpha=alpha)
    if show_points:
        ax.scatter(xvals, yvals, s=10, zorder=3)

    ax.set_xlabel("Voltage (V)", fontsize=11)
    ax.set_ylabel("J (mA/cm²)", fontsize=11)
    ax.grid(True, alpha=0.35)
    ax.tick_params(labelsize=10)
    ax.ticklabel_format(style='plain', axis='y')

    title_main = f"{sample_name} | T = {temp_text}"
    title_sub  = f"Aging: {aging_condition}"
    info_line  = f"Substrate {substrate}|Pixel{pixel}"
    fig.suptitle(f"{title_main}\n{title_sub}\n{info_line}", fontsize=13.5, fontweight='bold', y=0.98)

    fig.tight_layout(rect=[0, 0, 1, 0.90])

    # 保存
    safe = _safe_name(sample_name)
    out_png = os.path.join(
        SAVE_ROOT,
        f"{safe}_Sub{int(substrate)}_P{int(pixel)}_{chosen_t:.2f}h.png"
    )
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    print(f"[Saved] {out_png}")
    return out_png

# ========= 使用示例 =========
if __name__ == "__main__":
    # 例 1：指定“最近”时间（小时），自动匹配最近的一次
    # plot_single_iv_scan(substrate=5, pixel=3, time_target=0.00)

    # 例 2：不指定时间，默认取最新一次（scan_index=-1）
    plot_single_iv_scan(substrate=5, pixel=3)

    # 例 3：取第 1 次（按时间排序后的第 0 次）
    # plot_single_iv_scan(substrate=5, pixel=3, scan_index=0)

    print("完成：已导出单次 IV 扫描（单个样品像素）的 PNG。")
