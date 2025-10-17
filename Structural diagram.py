import os
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon

# ================== User settings ==================
OUT_DIR = r"F:\data\overview 2.0"     # ← 改成你的输出路径
FIGSIZE = (9.6, 6.2); DPI = 320
FONT = "DejaVu Serif"; EDGE_LW = 1.15

# 层厚（仅视觉，不按比例）
TH  = {"Glass": 0.50, "ITO": 0.50, "NiOx": 0.30, "Al2O3": 0.30, "SAM": 0.45, "PVK": 0.50}
GAP = 0.16

# IDE 窗口（= 上方各层 footprint）
STACK_W = 5.6         # 窗口宽
DEPTH   = 1.25        # 顶面“深度”（往后）

# 玻璃 & ITO 为整片（比窗口更大）
GLASS_EXTRA_W = 1.2
GLASS_EXTRA_D = 0.45

# 颜色
COL = {"PVK": "#EAD0D2", "SAM": "#F5E8C8", "Al2O3": "#ECEDEF",
       "NiOx": "#D9E3EE", "ITO_F": "#C7D3DF", "ITO_T": "#DEE6EE",
       "ITO_R": "#B9C7D6", "GLASS": "#E6E7EB"}

# 顶面光影
AO_STRIP = (0, 0, 0, 0.07)   # 前沿 AO
SPECULAR = (1, 1, 1, 0.16)   # 斜向高光

# ============ ITO 上的 IDE（cut-through） ============
PAIRS = 18            # 指齿对数 → 总周期 2*PAIRS
DUTY  = 0.58          # 导体宽 / 半节距
ALT_TOP_FIRST = True  # True: 偶数根在后侧断开；False: 在前侧
TIP_FRAC = 0.11       # 指尖短槽长度（相对指齿长度）
# 顶面沟槽内壁带宽（相对局部）
WALL_V = 0.05         # 前/后沿（v方向）带宽
WALL_U = 0.020        # 左/右侧壁（u方向）带宽
# 正面开口的边缘阴影（增强“挖穿”感觉）
FR_EDGE_W  = 0.010
FR_EDGE_SH = (0, 0, 0, 0.12)

# 左右保留给整片 ITO 的连通边（不是汇流条，只是窗口内缩）
IDE_EDGE_LEFT  = 0.10
IDE_EDGE_RIGHT = 0.10
# 指齿在顶面方向的长度（相对窗口深度 vB）
IDE_V_LEN_FR   = 0.84

# 标签样式
LBL_BOX  = dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.95)
plt.rcParams["font.family"] = FONT
plt.rcParams["axes.linewidth"] = EDGE_LW

# ----------------- 基础函数 -----------------
def iso_block(ax, x, y, w, h, d, fc_front, fc_top, fc_right, z=2.0):
    """画等距视角方块，返回 front_patch、top_patch、top_pts。"""
    front = Rectangle((x, y), w, h, facecolor=fc_front, edgecolor="black",
                      linewidth=EDGE_LW, zorder=z); ax.add_patch(front)
    p0=(x,y+h); p1=(x+d,y+h+d*0.5); p2=(x+w+d,y+h+d*0.5); p3=(x+w,y+h)
    top  = Polygon([p0,p1,p2,p3], closed=True, facecolor=fc_top, edgecolor="black",
                   linewidth=EDGE_LW, zorder=z); ax.add_patch(top)
    r0=(x+w,y); r1=(x+w+d,y+d*0.5); r2=(x+w+d,y+h+d*0.5); r3=(x+w,y+h)
    right= Polygon([r0,r1,r2,r3], closed=True, facecolor=fc_right, edgecolor="black",
                   linewidth=EDGE_LW, zorder=z); ax.add_patch(right)
    return front, top, (p0,p1,p2,p3)

def map_top(p0,p1,p2,p3,u,v):
    a=1-u; b=u
    x=a*(p0[0]+v*(p1[0]-p0[0]))+b*(p3[0]+v*(p2[0]-p3[0]))
    y=a*(p0[1]+v*(p1[1]-p0[1]))+b*(p3[1]+v*(p2[1]-p3[1]))
    return (x,y)

def top_quad(ax, top_pts, u0,u1, v0,v1, fc, clip, z):
    p0,p1,p2,p3=top_pts
    A=map_top(p0,p1,p2,p3,u0,v0); B=map_top(p0,p1,p2,p3,u1,v0)
    C=map_top(p0,p1,p2,p3,u1,v1); D=map_top(p0,p1,p2,p3,u0,v1)
    poly=Polygon([A,B,C,D], closed=True, facecolor=fc, edgecolor="none", zorder=z)
    poly.set_clip_path(clip); ax.add_patch(poly)

def trench_top(ax, top_pts, clip, u0,u1, v0,v1, z=3.0):
    """顶面凹槽：白色沟底 + 前沿暗带 + 后沿浅高光 + 侧壁阴影。"""
    top_quad(ax, top_pts, u0,u1, v0,v1, (1,1,1,1), clip, z)
    dv = WALL_V*(v1-v0); du = WALL_U*(u1-u0) if (u1-u0)>0 else WALL_U*0.02
    top_quad(ax, top_pts, u0,u1, v0, v0+dv, AO_STRIP, clip, z+0.03)         # 前沿暗带
    top_quad(ax, top_pts, u0,u1, v1-dv, v1, (1,1,1,0.35), clip, z+0.02)     # 后沿高光
    top_quad(ax, top_pts, u0, u0+du, v0, v1, (0,0,0,0.10), clip, z+0.01)    # 左侧壁
    top_quad(ax, top_pts, u1-du, u1, v0, v1, (0,0,0,0.10), clip, z+0.01)    # 右侧壁

def trench_front(ax, front_patch, gx, gy, gw, gh, u0,u1, z=2.9):
    """把沟槽挖穿到正面：正面开口 + 两侧窄阴影带。"""
    xL = gx + gw*u0; xR = gx + gw*u1
    hole = Rectangle((xL, gy), xR-xL, gh, facecolor=(1,1,1,1), edgecolor="none", zorder=z)
    hole.set_clip_path(front_patch); ax.add_patch(hole)
    t = FR_EDGE_W*gw
    left  = Rectangle((xL - t, gy), t, gh, facecolor=FR_EDGE_SH, edgecolor="none", zorder=z-0.01)
    right = Rectangle((xR,     gy), t, gh, facecolor=FR_EDGE_SH, edgecolor="none", zorder=z-0.01)
    left.set_clip_path(front_patch); right.set_clip_path(front_patch)
    ax.add_patch(left); ax.add_patch(right)

# ----------------- 主渲染 -----------------
def render():
    os.makedirs(OUT_DIR, exist_ok=True)

    # 画布
    fig, ax = plt.subplots(figsize=FIGSIZE, dpi=DPI)
    ax.set_xlim(0, 12); ax.set_ylim(0, 8); ax.set_aspect("equal"); ax.axis("off")

    # 上层窗口（== IDE 区域）
    sx, sy = 2.2, 1.55
    sw, d  = STACK_W, DEPTH

    # 整片玻璃/ITO 尺寸
    gw = sw + GLASS_EXTRA_W
    gd = d  + GLASS_EXTRA_D
    gx = sx - (gw - sw)/2.0

    # 1) Glass
    y = sy
    front_g, top_g, _ = iso_block(ax, gx, y, gw, TH["Glass"], gd, COL["GLASS"], COL["GLASS"], COL["GLASS"], z=1.0)

    # 2) ITO（整片）
    y += TH["Glass"] + GAP
    front_i, top_i, top_pts_i = iso_block(ax, gx, y, gw, TH["ITO"], gd, COL["ITO_F"], COL["ITO_T"], COL["ITO_R"], z=2.0)

    # 顶面光影（增强立体）
    top_quad(ax, top_pts_i, 0.00, 1.00, 0.00, 0.05, AO_STRIP, top_i, z=2.7)
    top_quad(ax, top_pts_i, 0.30, 0.95, 0.22, 0.38, SPECULAR, top_i, z=2.8)

    # IDE 窗口（与上层一致）
    uL_glob = (sx - gx)/gw
    uR_glob = (sx + sw - gx)/gw
    vB      = d/gd

    u0 = uL_glob + IDE_EDGE_LEFT  * (uR_glob - uL_glob)   # 左连通边后内缩
    uE = uR_glob - IDE_EDGE_RIGHT * (uR_glob - uL_glob)   # 右连通边后内缩
    v1 = IDE_V_LEN_FR * vB

    # 横向参数
    region = (uE - u0)
    half_pitch = region / (2*PAIRS)
    cond_u = DUTY * half_pitch
    tip_v  = TIP_FRAC * v1

    # 挖穿的“主竖槽” + 顶面指尖短槽（交替）
    u = u0
    for k in range(2*PAIRS):
        g0, g1 = u + cond_u, u + half_pitch             # 主竖槽：挖穿
        trench_top(ax,   top_pts_i, top_i, g0, g1, 0.0, v1, z=3.0)
        trench_front(ax, front_i, gx, y, gw, TH["ITO"], g0, g1,  z=2.9)

        # 指尖短槽：只在顶面（不触及正面）
        f0, f1 = u, u + cond_u
        if (k % 2 == 0) == ALT_TOP_FIRST:
            trench_top(ax, top_pts_i, top_i, f0, f1, v1 - tip_v, v1, z=3.05)  # 后侧断开
        else:
            trench_top(ax, top_pts_i, top_i, f0, f1, 0.0, tip_v,      z=3.05)  # 前侧断开
        u += half_pitch

    # 3) 上方各层 footprint = IDE 窗口（与要求一致）
    sx_eff = gx + gw*u0
    sw_eff = gw*(uE - u0)
    d_top  = IDE_V_LEN_FR * d

    y += TH["ITO"] + GAP
    front_n, top_n, _ = iso_block(ax, sx_eff, y, sw_eff, TH["NiOx"],  d_top, COL["NiOx"],  COL["NiOx"],  COL["NiOx"],  z=4.0)
    y += TH["NiOx"] + GAP
    front_a, top_a, _ = iso_block(ax, sx_eff, y, sw_eff, TH["Al2O3"], d_top, COL["Al2O3"], COL["Al2O3"], COL["Al2O3"], z=4.0)
    y += TH["Al2O3"] + GAP
    front_s, top_s, _ = iso_block(ax, sx_eff, y, sw_eff, TH["SAM"],   d_top, COL["SAM"],   COL["SAM"],   COL["SAM"],   z=4.0)
    y += TH["SAM"] + GAP
    front_p, top_p, _ = iso_block(ax, sx_eff, y, sw_eff, TH["PVK"],   d_top, COL["PVK"],   COL["PVK"],   COL["PVK"],   z=4.0)

    # 标签
    def lbl(text, patch):
        cx = patch.get_x() + patch.get_width()/2.0
        cy = patch.get_y() + patch.get_height()/2.0
        ax.text(cx, cy, text, ha="center", va="center", bbox=LBL_BOX, zorder=10)

    lbl("PVK",   front_p); lbl("SAM",   front_s); lbl("(Al2O3)", front_a)
    lbl("(NiOx)", front_n); lbl("ITO (IDE)", front_i); lbl("Glass", front_g)

    # 导出
    os.makedirs(OUT_DIR, exist_ok=True)
    png = os.path.join(OUT_DIR, "perovskite_stack_isometric_IDE_cutThrough.png")
    svg = os.path.join(OUT_DIR, "perovskite_stack_isometric_IDE_cutThrough.svg")
    plt.savefig(png, bbox_inches="tight"); plt.savefig(svg, bbox_inches="tight")
    print("Saved:\n -", png, "\n -", svg)

if __name__ == "__main__":
    render()
