# -*- coding: utf-8 -*-
import re
from typing import List, Tuple, Union, Optional, Iterable
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from pathlib import Path
from math import ceil

# ========= 0) 配置：三个温度文件 =========
TEMP_FILES = {
    "40C": r"F:\data\8.20 GLV 40C.xlsx",
    "60C": r"F:\data\8.26 GLV 60C.xlsx",
    "80C": r"F:\data\8.21 GLV 80C.xlsx",
}
SHEET = 0                 # 第 1 个工作表；也可填表名
DURATION_S = 100.0        # 整个过程 100 s（横轴）
FIGSIZE = (16, 10)        # 每个样品一张图
DPI = 150
OUT_ROOT = Path(r"F:\data\New GLV")  # 总输出目录

# 可能的列名候选；也可直接用列号（0 基）替代下面的 None
SUBSTRATE_CANDS = ["substr.", "substrate", "Substr.", "SUBSTR."]
PIXEL_CANDS     = ["pixel", "Pixel", "PIXEL"]
TEST_TIME_COL: Optional[Union[str, int]]   = 3     # 若没有可设 None
SAMPLE_NAME_COL: Optional[Union[str, int]] = 11    # 若没有可设 None

# ========= 1) 工具函数 =========
def pick_col(df: pd.DataFrame, name_or_idx: Optional[Union[str, int]],
             fallback: Optional[List[str]] = None) -> Optional[str]:
    if isinstance(name_or_idx, int):
        return df.columns[name_or_idx] if 0 <= name_or_idx < df.shape[1] else None
    if isinstance(name_or_idx, str) and name_or_idx in df.columns:
        return name_or_idx
    if fallback:
        for nm in fallback:
            if nm in df.columns:
                return nm
    return None

def parse_time_header_strict(c) -> Optional[float]:
    """只接受 纯数字 + 可选单位(ms|s|sec|min|h)。返回秒；否则 None。"""
    if isinstance(c, (int, float, np.integer, np.floating)) and np.isfinite(c):
        return float(c)
    if not isinstance(c, str):
        return None
    s = c.strip().lower().replace(",", ".")
    m = re.fullmatch(r'[-+]?\d*\.?\d+(?:e[-+]?\d+)?\s*(ms|s|sec|min|h)?', s)
    if not m:
        return None
    num = float(re.match(r'[-+]?\d*\.?\d+(?:e[-+]?\d+)?', s).group(0))
    unit = m.group(1)
    if unit == "ms":     num /= 1000.0
    elif unit in ("s", "sec", None):  pass
    elif unit == "min":  num *= 60.0
    elif unit == "h":    num *= 3600.0
    return num

def detect_timepoint_columns_strict(columns: Iterable) -> List[Tuple[float, str]]:
    out = []
    for c in columns:
        v = parse_time_header_strict(c)
        if v is not None:
            out.append((float(v), c))
    out.sort(key=lambda x: x[0])
    return out if len(out) >= 5 else []  # 至少 5 个点才当作时间轴

def normalize_substrate(s: pd.Series) -> pd.Series:
    def _one(x):
        if pd.isna(x): return x
        if isinstance(x, (int, float)) and np.isfinite(x): return int(x)
        m = re.search(r"\d+", str(x))
        return int(m.group(0)) if m else str(x)
    return s.apply(_one)

def chunked(iterable, n):
    """把可迭代对象按 n 个一组分块"""
    lst = list(iterable)
    for i in range(0, len(lst), n):
        yield lst[i:i+n]

# ========= 2) 核心绘图（每个样品一张 2×3 图；像素>6 自动分页） =========
def plot_one_sample(fig_data: pd.DataFrame,
                    voltage_columns: List[str],
                    x_sec: np.ndarray,
                    sample_id,
                    temp_label: str,
                    out_dir: Path,
                    title_prefix: str = "",
                    cmap=cm.viridis_r,
                    dpi=DPI):
    """
    fig_data: 仅包含该样品的行
    voltage_columns: 时间轴列（按时间升序）
    x_sec: 0~100 s 的横坐标
    sample_id: 样品编号（substrate）
    temp_label: '25C'/'40C'/...
    """
    # 当前样品包含的像素列表
    pixels = list(fig_data["pixel"].astype(str).unique())
    pages = list(chunked(sorted(pixels), 6)) or [[]]

    has_time_color = fig_data["test_time_h"].notna().any()
    if has_time_color:
        tmin = float(fig_data["test_time_h"].min())
        tmax = float(fig_data["test_time_h"].max())
        has_time_color = np.isfinite(tmin) and np.isfinite(tmax) and (tmax > tmin)
        if has_time_color:
            norm = plt.Normalize(tmin, tmax)

    # 每页最多 6 个像素（2x3）
    for page_idx, pixel_page in enumerate(pages, start=1):
        fig, axes = plt.subplots(2, 3, figsize=FIGSIZE, dpi=dpi)
        axes = axes.flatten()

        # 画每个像素
        for ax, px in zip(axes, pixel_page):
            grp = fig_data[fig_data["pixel"].astype(str) == px]
            curves = []
            for _, row in grp.iterrows():
                y = pd.to_numeric(row[voltage_columns], errors="coerce").values
                curves.append(y)
            # y 轴：按该像素所有曲线的最小/最大设定，避免裁剪
            if curves:
                y_all = np.concatenate([c[np.isfinite(c)] for c in curves if c is not None])
                if y_all.size:
                    y_min, y_max = float(np.min(y_all)), float(np.max(y_all))
                    if np.isfinite(y_min) and np.isfinite(y_max):
                        pad = (y_max - y_min) * 0.05 if y_max > y_min else max(0.05, abs(y_max)*0.05)
                        ax.set_ylim(y_min - pad, y_max + pad)

            # 曲线绘制
            for _, row in grp.iterrows():
                y = pd.to_numeric(row[voltage_columns], errors="coerce").values
                if has_time_color:
                    ax.plot(x_sec, y, linewidth=1.0, color=cmap(norm(row["test_time_h"])))
                else:
                    ax.plot(x_sec, y, linewidth=1.0)

            ax.set_title(f"Pixel {px}", fontsize=8)
            ax.grid(True, linestyle="--", alpha=0.3)
            ax.tick_params(axis="both", labelsize=8)

        # 删除空轴
        for j in range(len(pixel_page), len(axes)):
            fig.delaxes(axes[j])

        # 统一坐标标签
        for i, ax in enumerate(axes[:len(pixel_page)]):
            if i % 3 == 0:
                ax.set_ylabel("Voltage (V)", fontsize=9)
            if i >= 3:
                ax.set_xlabel("Time (s)", fontsize=9)

        # 颜色条
        if has_time_color:
            cbar_ax = fig.add_axes([0.92, 0.3, 0.015, 0.4])
            sm = cm.ScalarMappable(cmap=cmap, norm=norm)
            cbar = plt.colorbar(sm, cax=cbar_ax)
            cbar.set_label("Test Time (h)", fontsize=9)
            cbar.ax.tick_params(labelsize=8)

        # 标题 & 保存
        page_suffix = f"_p{page_idx}" if len(pages) > 1 else ""
        fig.suptitle(
            f"{title_prefix} {temp_label}".strip(),
            fontsize=14, fontweight="bold", y=0.98
        )
        fig.tight_layout(rect=[0, 0, 0.91 if has_time_color else 1.0, 0.94])

        out_path = out_dir / f"{temp_label}_Sample_{sample_id}{page_suffix}.png"
        fig.savefig(out_path, dpi=dpi)
        plt.close(fig)
        print(f"[SAVE] {out_path}")

# ========= 3) 处理一个温度文件 =========
def process_temperature(temp_label: str, file_path: str):
    out_dir = OUT_ROOT / temp_label
    out_dir.mkdir(parents=True, exist_ok=True)

    xls = pd.ExcelFile(file_path)
    df  = pd.read_excel(xls, sheet_name=SHEET)

    # 关键列
    substrate_col = pick_col(df, None, fallback=SUBSTRATE_CANDS)
    pixel_col     = pick_col(df, None, fallback=PIXEL_CANDS)
    if substrate_col is None or pixel_col is None:
        raise KeyError(f"[{temp_label}] 未找到 substrate/pixel 列。")

    test_time_nm  = pick_col(df, TEST_TIME_COL) if TEST_TIME_COL is not None else None
    sample_nm     = pick_col(df, SAMPLE_NAME_COL) if SAMPLE_NAME_COL is not None else None

    work = df.copy()
    work["substrate"]   = normalize_substrate(work[substrate_col])
    work["pixel"]       = work[pixel_col].astype(str)
    work["test_time_h"] = pd.to_numeric(work[test_time_nm], errors="coerce") if test_time_nm else np.nan
    work["sample_name"] = work[sample_nm].astype(str) if sample_nm else work["substrate"].astype(str)

    # 时间点列
    tp_cols = detect_timepoint_columns_strict(list(work.columns))
    if not tp_cols:
        raise RuntimeError(f"[{temp_label}] 未识别到时间点列。请检查列头是否为数字/数字+单位。")
    voltage_columns = [c for _, c in tp_cols]

    # 横轴 0~100 s
    N = len(voltage_columns)
    x_sec = np.linspace(0.0, DURATION_S, N)

    # 每个样品一张图（2×3），像素>6 自动分页
    for sample_id, df_sample in work.groupby("substrate", sort=True):
        # 可选：从该样品的 sample_name 中取一个做标题前缀
        title_prefix = str(df_sample["sample_name"].mode().iat[0]) if "sample_name" in df_sample else ""
        plot_one_sample(
            fig_data=df_sample,
            voltage_columns=voltage_columns,
            x_sec=x_sec,
            sample_id=sample_id,
            temp_label=temp_label,
            out_dir=out_dir,
            title_prefix=title_prefix
        )

# ========= 4) 执行：三个温度分别输出到独立文件夹 =========
if __name__ == "__main__":
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    for t, fp in TEMP_FILES.items():
        print(f"\n=== Processing {t} ===")
        process_temperature(t, fp)
    print(f"\nAll done. Check: {OUT_ROOT.resolve()}")
