# -*- coding: utf-8 -*-
import re
from typing import List, Tuple, Union, Optional, Iterable
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# ========= 0) 配置 =========
TEMP_FILES = {
    "40C": r"F:\data\8.20 GLV 40C.xlsx",
    "60C": r"F:\data\8.26 GLV 60C.xlsx",
    "80C": r"F:\data\8.21 GLV 80C.xlsx",
}
SHEET = 0
OUT_ROOT = Path(r"F:\data\New GLV")
FIGSIZE = (16, 10)
DPI = 150

# —— 按温度剔除异常 (substrate, pixel) ——
EXCLUDE_BY_TEMP = {
    40.0: [(5, 6), (8, 5), (9, 4)],
    60.0: [(5, 1), (5, 6), (8, 5), (9, 4)],
    80.0: [(1, 1), (5, 3), (9, 4)],
}

# —— 电流列（单位 nA）。可写 Excel 字母列（如 "AC"），或真实列名，或 0 基索引
CURRENT_COL: Union[str, int] = "AC"

# —— 子图横轴：优先 test_time_h（小时），否则用测量序号
X_LABEL_TIME = "Test Time (h)"
X_LABEL_INDEX = "Measurement #"

# —— 关键列候选（可按需改成具体索引/列名）
SUBSTRATE_CANDS = ["substr.", "substrate", "Substr.", "SUBSTR."]
PIXEL_CANDS     = ["pixel", "Pixel", "PIXEL"]
TEST_TIME_COL: Optional[Union[str, int]]   = 3     # 若没有可设 None
SAMPLE_NAME_COL: Optional[Union[str, int]] = 11    # 若没有可设 None

# —— 调试开关：打印每个样品剩余像素数
DEBUG_SUMMARY = True

# ========= V0 / Vss 估计（恒电流专用）=========
# 模式：只看尾段估计稳态；V0 为首点但带跳点保护
V_EST_MODE = "tail_only"

# 尾段稳态参数
VSS_TAIL_FRAC    = 0.20       # 最后 20% 的点用于稳态估计
VSS_TAIL_MINPTS  = 10         # 尾段最少点数
VSS_HAMPEL_KMAD  = 3.5        # Hampel 去极值阈值（倍数×MAD）

# 首点跳动保护（与头段参考中位数比较）
V0_HEAD_FRAC     = 0.05       # 参考窗口：最前 5% 的点
V0_HEAD_MINPTS   = 5          # 至少 5 点
V0_REL_TOL       = 0.004      # 相对容差（~0.4%）
V0_ABS_TOL       = 1e-3       # 绝对容差 1 mV
V0_KMAD          = 4.0        # 超过 4×MAD 判为跳点

# ========= 1) 工具 =========
def excel_col_letter_to_pos(letter: str) -> int:
    """把 Excel 列字母（如 'AC'）转成 0 基位置（A->0, AC->28）"""
    s = str(letter).strip().upper()
    if not re.fullmatch(r"[A-Z]+", s):
        raise ValueError(f"非法列字母: {letter}")
    val = 0
    for ch in s:
        val = val * 26 + (ord(ch) - ord('A') + 1)
    return val - 1

def resolve_current_col(df: pd.DataFrame, spec: Union[str, int]) -> str:
    """把 CURRENT_COL 解析成 df 的实际列名"""
    if isinstance(spec, int):
        return df.columns[int(spec)]
    if isinstance(spec, str):
        if re.fullmatch(r"[A-Za-z]+", spec):          # Excel 字母列
            pos = excel_col_letter_to_pos(spec)
            return df.columns[pos]
        if spec in df.columns:                         # 真列名
            return spec
        for c in df.columns:                           # 忽略大小写
            if str(c).strip().lower() == spec.strip().lower():
                return c
    raise KeyError(f"无法在表头中定位电流列: {spec}")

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
    """识别‘数字 + 可选单位(ms|s|sec|min|h)’的列名，返回秒；否则 None。"""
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
    """从列名里找‘时间点列’，返回 [(秒, 列名)] 按升序。至少 5 列才算有效。"""
    out = []
    for c in columns:
        v = parse_time_header_strict(c)
        if v is not None:
            out.append((float(v), c))
    out.sort(key=lambda x: x[0])
    return out if len(out) >= 5 else []

def normalize_substrate(s: pd.Series) -> pd.Series:
    def _one(x):
        if pd.isna(x): return x
        if isinstance(x, (int, float)) and np.isfinite(x): return int(x)
        m = re.search(r"\d+", str(x))
        return int(m.group(0)) if m else str(x)
    return s.apply(_one)

def normalize_pixel(s: pd.Series) -> pd.Series:
    """像素标准化：优先提取数字作为 ID；没有数字则保留原文本"""
    def _one(x):
        if pd.isna(x): return np.nan
        st = str(x).strip()
        m = re.search(r"\d+", st)
        return int(m.group(0)) if m else st
    return s.apply(_one)

def chunked(iterable, n):
    lst = list(iterable)
    for i in range(0, len(lst), n):
        yield lst[i:i+n]

def sort_pixel_ids(vals: Iterable) -> List[str]:
    """数值像素优先排序，再是字符串；返回字符串形式用于标题"""
    ints = [v for v in vals if isinstance(v, (int, np.integer))]
    strs = [v for v in vals if not isinstance(v, (int, np.integer))]
    return [str(v) for v in sorted(ints)] + [str(v) for v in sorted(strs, key=lambda z: str(z))]

# ========= 2) 统计小工具（MAD/Hampel）=========
def _mad(x: np.ndarray) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if x.size == 0: return np.nan
    med = np.nanmedian(x)
    return float(np.nanmedian(np.abs(x - med)))

def _hampel_mask(x: np.ndarray, kmad: float) -> np.ndarray:
    """True=保留，False=极值"""
    x = np.asarray(x, float)
    med = np.nanmedian(x)
    mad = _mad(x)
    if not np.isfinite(mad) or mad == 0:
        return np.isfinite(x)
    return np.isfinite(x) & (np.abs(x - med) <= kmad * mad)

# ========= 3) V0 / Vss 估计 =========
def estimate_v0_vss(y: np.ndarray,
                    n_head: int = 5, n_tail: int = 5) -> Tuple[float, float]:
    """
    V0/Vss 估计：
      - tail_only：V0=首点(带跳点保护)；Vss=尾段鲁棒中位数（Hampel 去极值）
      - 其他：回退到 head_tail（前/后窗口平均）
    """
    y = np.asarray(y, float)
    y = y[np.isfinite(y)]
    n = y.size
    if n == 0:
        return np.nan, np.nan

    if V_EST_MODE == "tail_only":
        # --- V0：首点 + 跳点保护 ---
        win = max(V0_HEAD_MINPTS, int(round(n * V0_HEAD_FRAC)))
        win = min(win, n)
        ref_seg = y[:win]
        ref_med = float(np.nanmedian(ref_seg))
        ref_mad = _mad(ref_seg)
        thr = max(V0_ABS_TOL,
                  abs(ref_med) * V0_REL_TOL,
                  (V0_KMAD * ref_mad if np.isfinite(ref_mad) else 0.0))
        y0 = float(y[0])
        v0 = ref_med if (not np.isfinite(y0) or abs(y0 - ref_med) > thr) else y0

        # --- Vss：尾段鲁棒中位数 ---
        tail_n = max(VSS_TAIL_MINPTS, int(round(n * VSS_TAIL_FRAC)))
        tail_n = min(tail_n, n)
        tail = y[-tail_n:]
        keep = _hampel_mask(tail, VSS_HAMPEL_KMAD)
        tail_clean = tail[keep] if keep.any() else tail
        vss = float(np.nanmedian(tail_clean)) if tail_clean.size else float(np.nanmedian(tail))
        return v0, vss

    # —— 回退：前/后窗口平均（兼容旧逻辑）——
    nh = int(np.clip(n_head, 1, max(1, n // 2)))
    nt = int(np.clip(n_tail, 1, max(1, n // 2)))
    v0  = float(np.nanmean(y[:nh]))
    vss = float(np.nanmean(y[-nt:]))
    return v0, vss

# ========= 4) 单行曲线 → 电导率 =========
def compute_conductances_for_row(row: pd.Series,
                                 voltage_columns: List[str],
                                 current_col: str) -> dict:
    """对一条曲线计算 I、V0、Vss、σ_tot/σ_e/σ_i（nS）"""
    I_nA = pd.to_numeric(row[current_col], errors="coerce")
    I_nA = float(I_nA) if np.isfinite(I_nA) else np.nan

    y = pd.to_numeric(row[voltage_columns], errors="coerce").values
    v0, vss = estimate_v0_vss(y)

    def safe_div(i_nA, V):
        if not np.isfinite(i_nA) or not np.isfinite(V) or V == 0:
            return np.nan
        return i_nA / V  # nS

    sigma_tot_nS = safe_div(I_nA, v0)
    sigma_e_nS   = safe_div(I_nA, vss)
    sigma_i_nS   = (sigma_tot_nS - sigma_e_nS
                    if (np.isfinite(sigma_tot_nS) and np.isfinite(sigma_e_nS))
                    else np.nan)

    return {
        "I_nA": I_nA, "V0": v0, "Vss": vss,
        "sigma_tot_nS": sigma_tot_nS,
        "sigma_e_nS": sigma_e_nS,
        "sigma_i_nS": sigma_i_nS,
    }

# ========= 5) 画图（每样品一页 2×3）=========
def plot_conductivity_one_sample(fig_data: pd.DataFrame,
                                 sample_id,
                                 temp_label: str,
                                 out_dir: Path,
                                 title_prefix: str = ""):
    """
    每个像素一个子图：横轴 test_time_h（若无则序号 1..N），纵轴画 σ_tot/σ_e/σ_i（nS）
    """
    pixels = sort_pixel_ids(fig_data["pixel_id"].unique())
    pages = list(chunked(pixels, 6)) or [[]]

    # 本样品像素数（用于标题标注）
    npix = int(pd.Series(fig_data["pixel_id"]).nunique(dropna=True))

    for page_idx, pixel_page in enumerate(pages, start=1):
        fig, axes = plt.subplots(2, 3, figsize=FIGSIZE, dpi=DPI)
        axes = axes.flatten()

        for ax, px in zip(axes, pixel_page):
            g = fig_data[fig_data["pixel"].astype(str) == px].copy()

            # 横轴
            if g["test_time_h"].notna().any():
                g = g.sort_values("test_time_h")
                x = pd.to_numeric(g["test_time_h"], errors="coerce").values
                xlab = X_LABEL_TIME
            else:
                g = g.sort_values(["substrate", "pixel"]).reset_index(drop=True)
                x = np.arange(1, len(g) + 1, dtype=float)
                xlab = X_LABEL_INDEX

            # 三条曲线（区分线型以避免重合时看不清）
            ax.plot(x, g["sigma_tot_nS"].values, marker="o", lw=1.2, linestyle="-", label="σ_tot (nS)")
            ax.plot(x, g["sigma_e_nS"].values,   marker="s", lw=1.2, linestyle="--", label="σ_e (nS)")
            ax.plot(x, g["sigma_i_nS"].values,   marker="^", lw=1.2, linestyle=":", label="σ_i (nS)")

            ax.set_title(f"Pixel {px}", fontsize=9)
            ax.grid(True, linestyle="--", alpha=0.3)
            ax.tick_params(axis="both", labelsize=8)

        # 删除空轴
        for j in range(len(pixel_page), len(axes)):
            fig.delaxes(axes[j])

        # 统一坐标标签
        for i, ax in enumerate(axes[:len(pixel_page)]):
            col = i % 3
            row = i // 3
            if col == 0:
                ax.set_ylabel("Conductance (nS)", fontsize=9)
            if row == 1:
                ax.set_xlabel(xlab, fontsize=9)

        # 整页图例
        handles, labels = axes[0].get_legend_handles_labels()
        if handles:
            fig.legend(handles, labels, loc="upper right", fontsize=9)

        # 标题 & 保存
        page_suffix = f"_p{page_idx}" if len(pages) > 1 else ""
        title_main = (f"{title_prefix} {temp_label}".strip()
                      if title_prefix else f"{temp_label} Sample {sample_id}")
        fig.suptitle(f"{title_main}  |  pixels n={npix}", fontsize=14, fontweight="bold", y=0.98)
        fig.tight_layout(rect=[0, 0, 0.88, 0.94])

        out_path = out_dir / f"{temp_label}_Sample_{sample_id}{page_suffix}_conductance.png"
        fig.savefig(out_path, dpi=DPI)
        plt.close(fig)
        print(f"[SAVE] {out_path}")

# ========= 6) 处理一个温度：剔除 + 计算 + CSV + 画图 =========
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
    current_col   = resolve_current_col(df, CURRENT_COL)

    work = df.copy()
    work["substrate"]   = normalize_substrate(work[substrate_col])
    work["pixel_raw"]   = work[pixel_col].astype(str).str.strip()
    work["pixel_id"]    = normalize_pixel(work[pixel_col])       # 数值化像素ID（优先提取数字）
    work["pixel"]       = work["pixel_id"].astype(str)           # 作为绘图/分组的标签字段
    work["test_time_h"] = pd.to_numeric(work[test_time_nm], errors="coerce") if test_time_nm else np.nan
    work["sample_name"] = (work[sample_nm].astype(str) if sample_nm and sample_nm in work.columns
                           else work["substrate"].astype(str))

    # —— 按温度剔除异常 (substrate, pixel) ——
    m = re.search(r"(\d+(\.\d+)?)", str(temp_label))
    temp_num = float(m.group(1)) if m else None
    exclude_pairs = set(EXCLUDE_BY_TEMP.get(temp_num, []))

    if exclude_pairs:
        before = len(work)
        # 统一成 (substrate:int, pixel:int) 再比对
        work["_sub_int"] = pd.to_numeric(work["substrate"], errors="coerce").astype("Int64")
        work["_px_int"]  = pd.to_numeric(work["pixel_id"], errors="coerce").astype("Int64")
        ex_mask = work.apply(lambda r: (int(r["_sub_int"]) if pd.notna(r["_sub_int"]) else None,
                                        int(r["_px_int"])  if pd.notna(r["_px_int"])  else None) in exclude_pairs, axis=1)
        work = work.loc[~ex_mask].drop(columns=["_sub_int","_px_int"])
        removed = before - len(work)
        print(f"[INFO] {temp_label} 剔除 {removed} 行：{sorted(exclude_pairs)}")

    # 调试：每个样品剩余像素数
    if DEBUG_SUMMARY:
        px_count = (work.groupby("substrate")["pixel_id"]
                        .nunique(dropna=True)
                        .rename("n_pixels"))
        print(f"[DEBUG] {temp_label} 每个样品剩余像素数：")
        print(px_count.sort_index().to_string())

    # 识别“电压时间点列”
    tp_cols = detect_timepoint_columns_strict(list(work.columns))
    if not tp_cols:
        raise RuntimeError(f"[{temp_label}] 未识别到电压时间点列。请检查列头是否为数字/数字+单位。")
    voltage_columns = [c for _, c in tp_cols]

    # 计算 tidy
    recs = []
    for _, row in work.iterrows():
        vals = compute_conductances_for_row(row, voltage_columns, current_col)
        recs.append({
            "temp": temp_label,
            "substrate": row["substrate"],
            "pixel_id": row["pixel_id"],
            "pixel": row["pixel"],
            "pixel_raw": row["pixel_raw"],
            "sample_name": row.get("sample_name", ""),
            "test_time_h": row.get("test_time_h", np.nan),
            "I_nA": vals["I_nA"],
            "V0": vals["V0"],
            "Vss": vals["Vss"],
            "sigma_tot_nS": vals["sigma_tot_nS"],
            "sigma_e_nS": vals["sigma_e_nS"],
            "sigma_i_nS": vals["sigma_i_nS"],
        })
    tidy = pd.DataFrame.from_records(recs)

    # 保存 CSV
    csv_path = out_dir / f"{temp_label}_conductance_tidy.csv"
    tidy.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"[SAVE] {csv_path}")

    # 画每个样品
    for sample_id, df_sample in tidy.groupby("substrate", sort=True):
        title_prefix = ""
        try:
            title_prefix = str(df_sample["sample_name"].mode().iat[0])
        except Exception:
            pass
        plot_conductivity_one_sample(
            fig_data=df_sample,
            sample_id=sample_id,
            temp_label=temp_label,
            out_dir=out_dir,
            title_prefix=title_prefix
        )

# ========= 7) 主程序 =========
if __name__ == "__main__":
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    for t, fp in TEMP_FILES.items():
        print(f"\n=== Processing {t} ===")
        process_temperature(t, fp)
    print(f"\nAll done. Check: {OUT_ROOT.resolve()}")
