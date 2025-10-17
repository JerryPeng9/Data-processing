import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# === 1. 加载 Excel 文件 ===
file_path = r"F:\data\8.26 IV 60C.xlsx"
xls = pd.ExcelFile(file_path)
df = pd.read_excel(xls, sheet_name=xls.sheet_names[0], header=None)

# === 2. 构造电压列 ===
voltage_values = np.round(np.arange(-2, 2.04, 0.04), 5)
voltage_columns = list(range(32, 133))  # 101 列对应电压点

# === 3. 提取有效数据 ===
current_data = df.iloc[2:, [3, 4, 5, 11] + voltage_columns].copy()
column_names = ['time (h)', 'substrate', 'pixel', 'sample_name'] + list(voltage_values)
current_data.columns = column_names
current_data['time (h)'] = pd.to_numeric(current_data['time (h)'], errors='coerce')

# === 4. 时间筛选（≤ 100 小时）===
current_data = current_data[current_data['time (h)'] <= 100]

# === 5. 计算电导率（1V）===
voltage_target = 1.0
voltage_idx = np.argmin(np.abs(voltage_values - voltage_target))
current_data['conductivity'] = current_data.iloc[:, 4 + voltage_idx].astype(float) / voltage_target

# === 6. 自动归一化（以每个 pixel 最早时间点为基准）===
normalized_conductivity = []
for (sample, pixel), group in current_data.groupby(['sample_name', 'pixel'], sort=False):
    group = group.copy()
    group = group.sort_values('time (h)')
    initial_cond = group.iloc[0]['conductivity']  # 最早时间点为基准
    
    if not np.isnan(initial_cond) and initial_cond != 0:
        group['normalized_conductivity'] = group['conductivity'] / initial_cond
    else:
        group['normalized_conductivity'] = np.nan
    
    normalized_conductivity.append(group)

# 合并归一化结果
current_data = pd.concat(normalized_conductivity).dropna(subset=['normalized_conductivity'])

# === 7. 准备绘图 ===
sample_names = current_data['sample_name'].unique().tolist()
colors = plt.cm.get_cmap("tab10", len(sample_names))
sample_color_map = {sample: colors(i) for i, sample in enumerate(sample_names)}
min_time = current_data['time (h)'].min()

# 自动子图布局（最多 3x3）
rows, cols = 3, 3
num_samples = len(sample_names)
num_rows = min(rows, -(-num_samples // cols))  # 向上取整
fig, axes = plt.subplots(num_rows, cols, figsize=(5, 3 * num_rows), dpi=200)
axes = axes.flatten()

# 总标题
fig.suptitle("Normalized Conductivity|Date:26-8-25",
             fontsize=6, fontweight='bold', y=1.00)

# === 8. 绘图循环 ===
for i, sample in enumerate(sample_names):
    ax = axes[i]
    sample_data = current_data[current_data['sample_name'] == sample]
    color = sample_color_map[sample]
    
    for pixel in sample_data['pixel'].unique():
        pixel_data = sample_data[sample_data['pixel'] == pixel]
        ax.scatter(pixel_data['time (h)'], pixel_data['normalized_conductivity'], 
                   color=color, alpha=0.7, s=40)
    
    ax.set_title(f"{sample}", fontsize=5, pad=3)
    ax.set_xlim(min_time, None)
    ax.set_ylim(0, 8)
    ax.tick_params(axis='both', labelsize=5)
    ax.grid(True, linestyle='--', alpha=0.5)

# 清理空白子图
for i in range(num_samples, len(axes)):
    fig.delaxes(axes[i])

plt.tight_layout()
plt.show()
