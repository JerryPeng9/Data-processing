# -*- coding: utf-8 -*-
"""
Single GLV test plotter (PNG only) — use explicit sample-name column
- 强制第4列为测试时间（小时）
- 时间解析更健壮（支持 '10', '10 h', '30 min', '10小时' 等）
- Pixel 值标准化，避免 '1' vs '1.0' 误匹配
- 只有真实按时间筛中时才显示标题 '@ xx h'
- 若 near_test_time_h 指定但未按时间筛中（或仅一个时间值），直接报错
"""

import re, hashlib
from pathlib import Path
from typing import Optional, Union, List, Tuple
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import transforms

# ===================== 配置区 =====================
file_path: str = r"F:\data\8.20 GLV 40C.xlsx"
sheet_index_or_name: Union[int, str] = 0

# 选择“一次测试”
sample_id: Optional[Union[int, str]] = 6
pixel_id:  Optional[Union[int, str]] = 2
near_test_time_h: Optional[float] = 0.0   # 目标测试时间（小时）
row_index: Optional[int] = None            # 强制用行号挑选（优先级最高），否则按时间最近挑

# 横轴
use_real_time_axis: bool = False
duration_total_s: float = 100.0

# 标题里的温度标签
temp_label: str = "40C"

# 输出目录（用短路径，避免 Windows 长路径限制）
out_dir = Path(r"F:\data\single GLV"); out_dir.mkdir(parents=True, exist_ok=True)

# ——样品名称来源（优先级：force > 指定列 > 兜底算法）——
force_sample_name: Optional[str] = None
sample_name_col: Optional[Union[int, str]] = 11   # 0基索引或列名，如 "sample_name"

# ★★ 明确指定“测试时间”列（0基：第4列即 3；也可用列名）
force_test_time_col: Optional[Union[int, str]] = 3

# 初始/稳态窗口（更靠近 0 s，且更强鲁棒）
init_skip_s   = 0.00
init_window_s = 0.00
steady_window_s = 10.0
trim_frac = 0.20

# 外观
dpi, figsize, marker_size = 200, (10, 7.5), 60

# ===================== 工具函数 =====================
MATERIAL_HINTS = ["ITO","PVK","FTO","PEDOT","Al2O3","Al₂O₃","MeO","2PACz","MeO-2PACz",
                  "MoO3","NiO","ZnO","ETL","HTL","EEL","EIL","Ag","Au","Cu"]
NAME_CANDIDATES = ["structure","stack","device","sample","sample_name","name","composition",
                   "arch","architecture","layer","recipe","substrate_name","substrate_type"]

def normalize_substrate_value(x):
    if pd.isna(x): return x
    if isinstance(x,(int,float)) and np.isfinite(x): return int(x)
    m=re.search(r"\d+",str(x)); return int(m.group(0)) if m else str(x)

def normalize_pixel_value(x):
    """把 pixel 统一成无小数的字符串：1, '1', 1.0, '1.0' -> '1'；其它保持可读字符串。"""
    if pd.isna(x): 
        return np.nan
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    if isinstance(x, (float, np.floating)) and np.isfinite(x):
        return str(int(x)) if abs(x - int(x)) < 1e-9 else str(x).strip()
    s = str(x).strip()
    m = re.search(r"\d+", s)
    return str(int(m.group(0))) if m else s

def pick_col(df, name_or_idx, fallbacks: Optional[List[str]]=None) -> Optional[str]:
    if isinstance(name_or_idx,int) and 0<=name_or_idx<df.shape[1]: return df.columns[name_or_idx]
    if isinstance(name_or_idx,str) and name_or_idx in df.columns:  return name_or_idx
    if fallbacks:
        low={c.lower():c for c in df.columns if isinstance(c,str)}
        for nm in fallbacks:
            if nm.lower() in low: return low[nm.lower()]
    return None

def parse_time_header_strict(c)->Optional[float]:
    if isinstance(c,(int,float,np.integer,np.floating)) and np.isfinite(c): return float(c)
    if not isinstance(c,str): return None
    s=c.strip().lower().replace(",",".")
    m=re.fullmatch(r'[-+]?\d*\.?\d+(?:e[-+]?\d+)?\s*(ms|s|sec|min|h)?',s)
    if not m: return None
    num=float(re.match(r'[-+]?\d*\.?\d+(?:e[-+]?\d+)?',s).group(0)); u=m.group(1)
    return num/1000 if u=="ms" else num*(60 if u=="min" else 3600 if u=="h" else 1)

def detect_timepoint_columns(columns)->List[Tuple[float,str]]:
    out=[]
    [out.append((v,c)) for c in columns if (v:=parse_time_header_strict(c)) is not None]
    out.sort(key=lambda x:x[0]); return out

def find_long_time_and_voltage_cols(df):
    time_col = pick_col(df,None,[c for c in df.columns if isinstance(c,str) and "time" in c.lower()])
    volt_col = pick_col(df,None,[c for c in df.columns if isinstance(c,str) and any(k in c.lower() for k in["voc","volt","potential"])])
    return time_col, volt_col

def short_slug(s:str, max_len:int=80)->str:
    slug=re.sub(r"[^\w\-]+","_",s).strip("_")
    if len(slug)<=max_len: return slug
    h=hashlib.md5(slug.encode("utf-8")).hexdigest()[:8]
    return f"{slug[:max_len-9]}_{h}"

def trimmed_median(vals:np.ndarray, trim:float)->float:
    if len(vals)==0: return np.nan
    lo,hi=np.nanpercentile(vals,100*trim),np.nanpercentile(vals,100*(1-trim))
    sel=vals[(vals>=lo)&(vals<=hi)];  sel = sel if len(sel) else vals
    return float(np.nanmedian(sel))

def median_in_window(x,y,left,right,trim=0.0)->float:
    m=(x>=left)&(x<=right)
    return trimmed_median(y[m],trim) if np.any(m) else float(y[np.argmin(np.abs(x-left))])

def compute_init_steady(x,y,init_skip_s,init_win_s,steady_win_s,trim):
    x0,x1=float(np.min(x)),float(np.max(x))
    l1,r1=min(x0+init_skip_s,x1),min(x0+init_skip_s+init_win_s,x1)
    V0  = median_in_window(x,y,l1,r1,trim=trim)
    l2  = max(x0, x1-steady_win_s)
    Vss = median_in_window(x,y,l2,x1,trim=trim)
    return 0.5*(l1+r1), V0, 0.5*(l2+x1), Vss

def resolve_sample_name_from_column(df, row_or_df, col_spec) -> Optional[str]:
    if col_spec is None: return None
    col = df.columns[col_spec] if isinstance(col_spec,int) and 0<=col_spec<df.shape[1] else col_spec
    if col not in df.columns:
        print(f"[WARN] 指定样品名列不存在：{col_spec}")
        return None
    if isinstance(row_or_df, pd.Series):
        val = row_or_df.get(col, "")
    else:
        ser = row_or_df[col].dropna().astype(str)
        val = ser.mode().iloc[0] if not ser.empty else ""
    val = str(val).strip()
    return val if val and val.lower()!="nan" else None

def smart_fallback_name(df, row_or_df) -> str:
    def score(s:str)->float:
        if not s or s.lower()=="nan": return -1
        sc  = 3.0*s.count("/")
        sc += sum(h.lower() in s.lower() for h in MATERIAL_HINTS)
        if 3<=len(s)<=64: sc += 0.5
        if sum(ch.isdigit() or ch in "_- " for ch in s)/max(1,len(s))>0.7: sc -= 3.0
        return sc
    if isinstance(row_or_df, pd.Series):
        cand=[]
        for c in df.columns:
            if df[c].dtype==object:
                v=str(row_or_df.get(c,"")).strip()
                cand.append((score(v), v))
        cand.sort(reverse=True)
        if cand and cand[0][0]>0: return cand[0][1]
    best,best_sc=None,-1
    for c in df.columns:
        if df[c].dtype==object and df[c].dropna().size:
            s=str(df[c].dropna().astype(str).mode().iloc[0]).strip()
            sc=score(s)
            if sc>best_sc: best,best_sc=s,sc
    return best if best_sc>0 else "Sample"

# === 时间解析与列访问 ===
def to_hours(val):
    """统一转小时：10, '10', '10 h', '30 min', '10小时' -> 10 / 0.5 / 10"""
    if pd.isna(val): return np.nan
    if isinstance(val, (int, float, np.integer, np.floating)) and np.isfinite(val):
        return float(val)
    s = str(val).strip().lower()
    m = re.search(r'([-+]?\d*\.?\d+(?:e[-+]?\d+)?)\s*(h|hr|hrs|hour|hours|min|m|分钟|分|小时|时)?', s)
    if not m: return np.nan
    num = float(m.group(1)); unit = m.group(2) or 'h'
    return num/60 if unit in {'min','m','分钟','分'} else num

def series_by_colspec(_df, colspec):
    """colspec 可为列名或0基索引，返回该列Series"""
    if colspec is None: return pd.Series(index=_df.index, dtype=float)
    return _df.iloc[:, colspec] if isinstance(colspec, int) else _df[colspec]

# ============ 选行：宽表 ============
def pick_one_wide(df, sample_id, pixel_id, near_test_time_h, row_index=None, verbose=True):
    """返回 (row, used_time_filter)。row_index 优先；_test_time_h 数值存在时 near_test_time_h 才生效。"""
    mask=pd.Series(True,index=df.index)
    if sample_id is not None: mask &= (df["_substrate_std"]==normalize_substrate_value(sample_id))
    if pixel_id  is not None: mask &= (df["_pixel_std"]==normalize_pixel_value(pixel_id))
    sub=df[mask].copy()

    if len(sub)==0:
        print("[WARN] 未匹配到指定 substrate/pixel，回退更宽条件。")
        if sample_id is not None:
            sub = df[df["_substrate_std"]==normalize_substrate_value(sample_id)].copy()
        if len(sub)==0 and pixel_id is not None:
            sub = df[df["_pixel_std"]==normalize_pixel_value(pixel_id)].copy()
        if len(sub)==0:
            sub = df.copy()

    # 诊断：像素全集 & 当前子集可用时间
    if verbose:
        all_pix = sorted([p for p in pd.Series(df["_pixel_std"]).dropna().unique().tolist()])
        print(f"[DEBUG] 全表像素（标准化）: {all_pix}")
    tt_sub = pd.to_numeric(sub.get("_test_time_h", pd.Series(index=sub.index, dtype=float)), errors="coerce")
    unique_times = sorted(tt_sub.dropna().unique().tolist())
    if verbose:
        print(f"[INFO] 本样品/像素候选行数={len(sub)}；可用 test_time_h={unique_times}")

    # 优先 row_index
    if (row_index is not None) and (0 <= row_index < len(sub)):
        row = sub.iloc[row_index]
        used_time=False
        if verbose:
            print(f"[INFO] 使用 row_index={row_index}（忽略 near_test_time_h）")
        return row, used_time

    # 其次 near_test_time_h
    if (near_test_time_h is not None) and tt_sub.notna().any():
        idx = (tt_sub - float(near_test_time_h)).abs().idxmin()
        row = sub.loc[idx]
        used_time=True
    else:
        row = sub.iloc[0]
        used_time=False

    if verbose:
        print(f"[INFO] 选择 index={row.name}, test_time_h={row.get('_test_time_h')}; 按时间筛选={'是' if used_time else '否'}")
    return row, used_time

# ============ 选组：长表 ============
def pick_group_long(df, sample_id, pixel_id, near_test_time_h, verbose=True):
    """返回 (sub_df, used_time_filter)。当有 _test_time_h 且 near_test_time_h 提供时，仅返回最接近那一刻的记录。"""
    mask=pd.Series(True,index=df.index)
    if sample_id is not None: mask&=(df["_substrate_std"]==normalize_substrate_value(sample_id))
    if pixel_id  is not None: mask&=(df["_pixel_std"]==normalize_pixel_value(pixel_id))
    sub=df[mask].copy()

    if len(sub)==0:
        print("[WARN] 未匹配到指定 substrate/pixel，回退更宽条件。")
        if sample_id is not None: sub=df[df["_substrate_std"]==normalize_substrate_value(sample_id)].copy()
        if len(sub)==0 and pixel_id is not None: sub=df[df["_pixel_std"]==normalize_pixel_value(pixel_id)].copy()
        if len(sub)==0: sub=df.copy()

    if verbose:
        all_pix = sorted([p for p in pd.Series(df["_pixel_std"]).dropna().unique().tolist()])
        print(f"[DEBUG] 全表像素（标准化）: {all_pix}")

    tt = pd.to_numeric(sub.get("_test_time_h", pd.Series(index=sub.index, dtype=float)), errors="coerce")
    used_time=False
    if (near_test_time_h is not None) and tt.notna().any():
        idx = (tt - float(near_test_time_h)).abs().idxmin()
        chosen_h=float(tt.loc[idx])
        sub=sub[tt==chosen_h].copy()
        used_time=True

    if verbose:
        print(f"[INFO] 匹配到 {len(sub)} 行（长表模式）；按时间筛选={'是' if used_time else '否'}；"
              f"全局可用 test_time_h 值="
              f"{sorted(pd.to_numeric(df.get('_test_time_h', pd.Series(dtype=float)), errors='coerce').dropna().unique().tolist())}")
    return sub, used_time

# ===================== 读取 & 判别结构 =====================
xls=pd.ExcelFile(file_path)
df = pd.read_excel(xls, sheet_name=sheet_index_or_name)

substrate_col = pick_col(df,None,["substr.","substrate","Substr.","SUBSTR."])
pixel_col     = pick_col(df,None,["pixel","Pixel","PIXEL"])
# 优先使用强制列；否则才尝试猜测
test_time_col = force_test_time_col if force_test_time_col is not None else \
                pick_col(df,None,["test_time_h","Test_time_h","test time (h)","test_time","aging_h","hour","hours","hrs"])

tp_cols = detect_timepoint_columns(df.columns)
is_wide = len(tp_cols) >= 5

# 规范化辅助列（注意：pixel 用 normalize_pixel_value；时间用 to_hours）
df["_substrate_std"]=df[substrate_col].apply(normalize_substrate_value) if substrate_col else np.nan
df["_pixel_std"]    =df[pixel_col].apply(normalize_pixel_value) if pixel_col else np.nan
df["_test_time_h"]  =series_by_colspec(df, test_time_col).apply(to_hours) if test_time_col is not None else np.nan

# ===================== 选行前自检（可见所有可用时间） =====================
mask = pd.Series(True, index=df.index)
if sample_id is not None: mask &= (df["_substrate_std"]==normalize_substrate_value(sample_id))
if pixel_id  is not None: mask &= (df["_pixel_std"]==normalize_pixel_value(pixel_id))
cand = df[mask]
print("[CHECK] 该样品/像素可用 test_time_h：", 
      sorted(pd.to_numeric(cand["_test_time_h"], errors="coerce").dropna().unique().tolist())[:50])

# ===================== 选数据行/组 + 取样品名 =====================
if is_wide:
    if (row_index is not None) and not (0<=row_index<len(df)):
        print(f"[WARN] 提供的 row_index={row_index} 超界，已忽略。")
        row_index = None

    row, used_time_filter = pick_one_wide(df, sample_id, pixel_id, near_test_time_h, row_index=row_index, verbose=True)

    # 如果要求按时间筛选，但没有成功（或候选只有一个时间点），给出硬错误提醒
    if near_test_time_h is not None:
        # 统计该样品/像素下的唯一时间数
        tt_unique = sorted(pd.to_numeric(cand["_test_time_h"], errors="coerce").dropna().unique().tolist())
        if (not used_time_filter) or (len(tt_unique) <= 1):
            raise RuntimeError("按时间筛选未生效：请确认第4列已作为小时解析，且该样品/像素至少有两个不同时间点；"
                               "或暂时使用 row_index 精确选行。")

    time_points=[v for v,_ in tp_cols]; voltage_cols=[c for _,c in tp_cols]; N=len(voltage_cols)
    x = np.array(time_points)-min(time_points) if use_real_time_axis else np.linspace(0.0,duration_total_s,N)
    y = pd.to_numeric(row[voltage_cols], errors="coerce").values

    # 样品名
    if force_sample_name:
        sample_name = force_sample_name
    else:
        name_from_col = resolve_sample_name_from_column(df, row, sample_name_col)
        sample_name = name_from_col if name_from_col else smart_fallback_name(df, row)
        if not name_from_col:
            print("[WARN] 指定列没有取到样品名，已退回智能识别。")

    # 标题时间（仅当确实按时间筛过且该值非空）
    test_time_for_title = float(row["_test_time_h"]) if (used_time_filter and pd.notna(row.get("_test_time_h", np.nan))) else None

else:
    time_col, volt_col = find_long_time_and_voltage_cols(df)
    if not time_col or not volt_col:
        raise RuntimeError(f"未找到时间/电压列。time_col={time_col}, volt_col={volt_col}")

    chosen, used_time_filter = pick_group_long(df, sample_id, pixel_id, near_test_time_h, verbose=True)

    if near_test_time_h is not None:
        tt_unique = sorted(pd.to_numeric(cand["_test_time_h"], errors="coerce").dropna().unique().tolist())
        if (not used_time_filter) or (len(tt_unique) <= 1):
            raise RuntimeError("按时间筛选未生效（长表）：请确认第4列已被解析为小时，且该样品/像素至少有两个不同时间点；"
                               "或暂时使用 row_index 精确选行。")

    t = pd.to_numeric(chosen[time_col], errors="coerce").values
    v = pd.to_numeric(chosen[volt_col], errors="coerce").values
    m=np.isfinite(t)&np.isfinite(v); t,v=t[m],v[m]; order=np.argsort(t); t,v=t[order],v[order]
    x = (t - t.min()) if use_real_time_axis else ((t-t.min())/(t.max()-t.min())*duration_total_s if t.max()>t.min() else np.zeros_like(t))
    y = v

    # 样品名
    if force_sample_name:
        sample_name = force_sample_name
    else:
        name_from_col = resolve_sample_name_from_column(df, chosen, sample_name_col)
        sample_name = name_from_col if name_from_col else smart_fallback_name(df, chosen)
        if not name_from_col:
            print("[WARN] 指定列没有取到样品名，已退回智能识别。")

    # 标题时间（仅当确实按时间筛过）
    if used_time_filter and "_test_time_h" in chosen.columns:
        ser_tt = pd.to_numeric(chosen["_test_time_h"], errors="coerce")
        test_time_for_title = float(ser_tt.iloc[0]) if ser_tt.notna().any() else None
    else:
        test_time_for_title = None

# ===== 计算 V(t≈0)/V(t=a) =====
t_init, V_init, t_ss, V_ss = compute_init_steady(x,y,init_skip_s,init_window_s,steady_window_s,trim_frac)
print(f"[INFO] V(t≈0) ≈ {V_init:.4f} V,  V(t=a) ≈ {V_ss:.4f} V")
print(f"[INFO] 样品名用于标题：{sample_name}")

# ===================== 绘图 =====================
title = f"{sample_name} {temp_label}".strip()
if test_time_for_title is not None:
    title += f" @ {test_time_for_title:g} h"

fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
(line_main,) = ax.plot(x, y, linewidth=1.4); color_main = line_main.get_color()

# 从 y 轴延伸的虚线
ax.relim(); ax.autoscale_view()
xr=ax.get_xlim()
def xfrac(xd): return (xd - xr[0])/(xr[1]-xr[0])
trans = transforms.blended_transform_factory(ax.transAxes, ax.transData)
ax.plot([0,xfrac(t_init)],[V_init,V_init],ls='--',lw=1.2,alpha=0.9,color=color_main,transform=trans,clip_on=False)
ax.plot([0,xfrac(t_ss)],[V_ss,V_ss],ls='--',lw=1.2,alpha=0.9,color=color_main,transform=trans,clip_on=False)

# 标记点
ax.scatter([t_init],[V_init],s=marker_size,marker="o",edgecolor="k",zorder=5)
ax.scatter([t_ss],[V_ss],s=marker_size,marker="s",edgecolor="k",zorder=5)

# y 轴标注
# === 左轴：两位小数 + 避免重叠的刻度，并在曲线上标注具体数值 ===
# === 1) 左轴：仅显示数值（两位小数）；与 V_init/V_ss 过近的默认刻度删掉 ===
yr0, yr1 = ax.get_ylim()
tol = 0.02 * (yr1 - yr0) if yr1 > yr0 else 1e-6

default_ticks = list(ax.get_yticks())
base_ticks = [t for t in default_ticks if (abs(t - V_init) >= tol and abs(t - V_ss) >= tol)]
final_ticks = sorted(base_ticks + [V_init, V_ss])

ax.set_yticks(final_ticks)
ax.set_yticklabels([f"{t:.2f}" for t in final_ticks])  # 两位小数
ax.margins(y=0.08)
ax.tick_params(axis="y", pad=6)


# 在曲线标注具体数值（两位小数）
# === 2) 曲线文字标注：只写标签，不带数值；修复 ∞ 的显示 ===
ax.annotate("V(t≈0)",
            xy=(t_init, V_init), xytext=(8, 10), textcoords="offset points",
            fontsize=10, ha="left", va="bottom",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.7, lw=0))

ax.annotate(r"$V(t=\infty)$",
            xy=(t_ss, V_ss), xytext=(8, -14), textcoords="offset points",
            fontsize=10, ha="left", va="top",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.7, lw=0))


ax.set_xlabel("Time (s)"); ax.set_ylabel("Voltage (V)"); ax.set_title(title)
ax.grid(True, linestyle="--", alpha=0.3)
fig.tight_layout()

# 保存（短安全文件名）
base = short_slug(sample_name, max_len=80)
png_path = out_dir / f"{base}_{temp_label}_with_marks.png"
fig.savefig(png_path, dpi=dpi); plt.show()
print(f"[SAVED] {png_path}")
