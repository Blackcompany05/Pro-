import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.ticker as ticker
from scipy.interpolate import PchipInterpolator
import matplotlib.colors as mcolors

# =========================
# Load Data
# =========================
# อ่านไฟล์ txt
df = pd.read_csv(
    "2025.txt",
    sep=r"\t+",
    skiprows=2,
    header=None,
    engine="python"
)

# ดึงเฉพาะคอลัมน์ที่เกี่ยวข้องและเปลี่ยนชื่อ (0=Date, 1=Time, 7=Wind Speed, 8=Wind Dir)
df.rename(columns={0: "Date", 1: "Time", 7: "wind_speed", 8: "wind_dir"}, inplace=True)

# คลีนข้อมูลเวลา
time_cleaned = df["Time"].astype(str).str.replace(' a', ' AM').str.replace(' p', ' PM')
df["datetime"] = pd.to_datetime(df["Date"].astype(str) + " " + time_cleaned, format="%d-%m-%y %I:%M %p", errors="coerce")

# Dictionary แปลงตัวอักษรทิศทางลมเป็นองศา
dir_map = {
    'N': 0, 'NNE': 22.5, 'NE': 45, 'ENE': 67.5,
    'E': 90, 'ESE': 112.5, 'SE': 135, 'SSE': 157.5,
    'S': 180, 'SSW': 202.5, 'SW': 225, 'WSW': 247.5,
    'W': 270, 'WNW': 292.5, 'NW': 315, 'NNW': 337.5,
    '---': np.nan
}

df["wind_dir"] = df["wind_dir"].astype(str).str.strip().map(dir_map)
df["wind_speed"] = pd.to_numeric(df["wind_speed"], errors="coerce")

df = df.dropna(subset=["datetime", "wind_dir", "wind_speed"])
df = df[df["datetime"].dt.year == 2025]

# =========================
# Variable
# =========================
label = "Wind Direction"

df["month"] = df["datetime"].dt.month
df["half"] = np.where(df["datetime"].dt.day <= 15, 1, 2)
df["hour"] = df["datetime"].dt.hour
df["time_idx"] = (df["month"] - 1) * 2 + df["half" ] - 1

# =========================
# Statistics (Circular Mean สำหรับองศา)
# =========================
def circ_mean(x):
    valid_x = x.dropna()
    if len(valid_x) == 0:
        return np.nan
    rad = np.radians(valid_x)
    s = np.sin(rad).mean()
    c = np.cos(rad).mean()
    return np.degrees(np.arctan2(s, c)) % 360

pivot_dir = df.pivot_table(values="wind_dir", index="hour", columns="time_idx", aggfunc=circ_mean).reindex(index=range(24), columns=range(24))
pivot_speed = df.pivot_table(values="wind_speed", index="hour", columns="time_idx", aggfunc="mean").reindex(index=range(24), columns=range(24))

bimonth = df.groupby("time_idx")["wind_dir"].agg(circ_mean).reindex(range(24))
hourly = df.groupby("hour")["wind_dir"].agg(circ_mean).reindex(range(24))

vmin = 0.0
vmax = 360.0

# =========================
# Time Axis Setup
# =========================
year = 2025
x_edges = [pd.Timestamp(year, m, d) for m in range(1, 13) for d in (1, 16)]
x_edges.append(pd.Timestamp(year + 1, 1, 1))
x_centers = [x_edges[i] + (x_edges[i+1] - x_edges[i]) / 2 for i in range(24)]
widths = [(x_edges[i+1] - x_edges[i]).days for i in range(24)]
y_edges = np.arange(25)

# =========================
# Figure Layout
# =========================
fig = plt.figure(figsize=(10,10))
d = 0.035
Z = 0.15
X = 0.60
Y = 0.60
CB = 0.025
left = 0.12
bottom = 0.1

ax_left = fig.add_axes([left, bottom+CB+d, Z, Y])
ax_main = fig.add_axes([left+Z+d, bottom+CB+d, X, Y])
ax_top = fig.add_axes([left+Z+d, bottom+CB+d+Y+d, X, Z], sharex=ax_main)

# =========================
# Heatmap (Panel 1) Custom RGBA
# =========================
# คำนวณสี HSV
H = pivot_dir.values / 360.0
max_speed = np.nanmax(pivot_speed.values)
if np.isnan(max_speed) or max_speed == 0:
    max_speed = 1.0

S = pivot_speed.values / max_speed  # ความเร็วเป็นตัวกำหนดความอิ่มตัว (Saturation)
V = np.ones_like(H)                 # ค่าความสว่าง

# ตั้งค่า NaN ให้โปร่งใส หรือ เป็นสีขาว
nan_mask = np.isnan(H) | np.isnan(S)
H[nan_mask] = 0
S[nan_mask] = 0
V[nan_mask] = 1

HSV = np.dstack((H, S, V))
RGB = mcolors.hsv_to_rgb(HSV)

# ใช้ Rectangle พล็อตลงบนตารางเพื่อความแม่นยำและรองรับการแมปสีแบบ HSV
for i in range(24):
    for j in range(24):
        width = mdates.date2num(x_edges[j+1]) - mdates.date2num(x_edges[j])
        ax_main.add_patch(plt.Rectangle(
            (mdates.date2num(x_edges[j]), y_edges[i]),
            width, 1,
            facecolor=RGB[i, j], edgecolor='none'
        ))

ax_main.set_xlim([pd.Timestamp(year, 1, 1), pd.Timestamp(year + 1, 1, 1)])
ax_main.set_ylim(0, 24)
ax_main.set_yticks(np.arange(0, 25, 2))
ax_main.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, pos: '0' if x == 24 else f'{int(x)}'))

ax_main.set_ylabel("Time of Day (Hours)", fontsize=12)
ax_main.yaxis.set_label_position("right")
ax_main.tick_params(axis='y', which='both', left=True, right=True, labelleft=True, labelright=True, direction='in', labelsize=12)

ax_main.xaxis.set_major_locator(mdates.MonthLocator())
ax_main.xaxis.set_major_formatter(plt.NullFormatter())
ax_main.xaxis.set_minor_locator(mdates.MonthLocator(bymonthday=15))
months = list("JFMAMJJASOND")
ax_main.xaxis.set_minor_formatter(ticker.FuncFormatter(lambda x, pos: months[mdates.num2date(x).month - 1]))
ax_main.tick_params(axis='x', which='minor', length=0, labelsize=12)
ax_main.set_xlabel("Month", fontsize=12, labelpad=5)

ax_main.grid(axis="x", which="major", color='black', alpha=0.3)
ax_main.grid(axis="y", linestyle="--", alpha=0.5)

# ALIGNMENT
fig.canvas.draw()
m_pos = ax_main.get_position()
t_pos = ax_top.get_position()
ax_top.set_position([m_pos.x0, t_pos.y0, m_pos.width, t_pos.height])

# =========================
# Shared Ticks Setup (สำหรับกราฟ 2 และ 3)
# =========================
tick_positions = [0, 90, 180, 270, 360]
tick_labels = ['N', 'E', 'S', 'W', 'N']

common_locator = ticker.FixedLocator(tick_positions)
common_formatter = ticker.FixedFormatter(tick_labels)

# =========================
# Top Panel (Panel 2)
# =========================
ax_top.bar(x_centers, bimonth, width=widths, color="lightgray", edgecolor="white", zorder=1)

valid = bimonth.dropna()
if len(valid) > 2:
    x_num = mdates.date2num(x_centers)
    unwrapped_y = np.degrees(np.unwrap(np.radians(valid.values)))
    interp = PchipInterpolator(np.array(x_num)[valid.index], unwrapped_y)
    xs = np.linspace(x_num[valid.index].min(), x_num[valid.index].max(), 100)
    ys = interp(xs) % 360
    ys[np.abs(np.diff(ys, prepend=ys[0])) > 180] = np.nan
    ax_top.plot(mdates.num2date(xs), ys, "g-", lw=2.5, zorder=2)

ax_top.plot(x_centers, bimonth, "ko", ms=3, zorder=3)

ax_top.set_ylabel(label, fontsize=12)
ax_top.set_title("Annual Cycle", fontsize=12)
ax_top.set_ylim(vmin, vmax)
ax_top.margins(y=0)

ax_top.yaxis.set_major_locator(common_locator)
ax_top.yaxis.set_major_formatter(common_formatter)
ax_top.tick_params(axis='y', labelsize=12)
ax_top.tick_params(axis='x', labelbottom=False, direction='in')
ax_top.grid(True, linestyle="--", alpha=0.5)

# =========================
# Left Panel (Panel 3)
# =========================
y_vals = np.arange(0.5, 24.5)
ax_left.barh(y_vals, hourly, height=1, color="lightgray", edgecolor="white", zorder=1)

valid = hourly.dropna()
if len(valid) > 1:
    ys = np.linspace(0.5, 23.5, 100)
    unwrapped_x = np.degrees(np.unwrap(np.radians(valid.values)))
    interp = PchipInterpolator(valid.index + 0.5, unwrapped_x)
    xs = interp(ys) % 360
    xs[np.abs(np.diff(xs, prepend=xs[0])) > 180] = np.nan
    ax_left.plot(xs, ys, "g-", lw=2.5, zorder=2)

ax_left.plot(hourly, y_vals, "ko", ms=4, zorder=3)

ax_left.set_xlim(vmax, vmin)
ax_left.set_ylim(0, 24)
ax_left.margins(y=0)

ax_left.xaxis.set_major_locator(common_locator)
ax_left.xaxis.set_major_formatter(common_formatter)
ax_left.tick_params(axis='y', labelsize=12, left=False, labelleft=False)
ax_left.tick_params(axis='x', labelsize=11, rotation=0)

ax_left.set_xlabel(label, fontsize=12)
ax_left.set_ylabel("Diurnal Cycle", fontsize=12)
ax_left.grid(True, linestyle="--", alpha=0.5)

# =========================
# Colorbar
# =========================
curr_pos = ax_main.get_position()
cax = fig.add_axes([curr_pos.x0, bottom - 0.03, curr_pos.width, CB])

# สร้าง Colorbar จำลองสำหรับแกนโทนสี hsv (0-360)
cmap = plt.get_cmap("hsv").copy()
norm = mcolors.Normalize(vmin=0, vmax=360)
sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
sm.set_array([])

# ตั้งค่า Ticks เฉพาะสำหรับ Colorbar (รวมทิศหลักและทิศย่อย 8 ทิศ)
cbar_ticks = [0, 45, 90, 135, 180, 225, 270, 315, 360]
cbar_labels = ['N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW', 'N']

cbar = fig.colorbar(sm, cax=cax, orientation="horizontal", ticks=cbar_ticks)
cbar.ax.set_xticklabels(cbar_labels)

# อธิบายว่าความเข้มสีหมายถึงอะไร
cbar.set_label("Wind Direction (Hue) & Speed (Saturation)", fontsize=12)
cbar.ax.tick_params(labelsize=12)

# =========================
# Labels
# =========================
bbox_style = dict(boxstyle="square,pad=0.2", fc="black", ec="none")
ax_main.text(0.01, 0.99, "1", transform=ax_main.transAxes, ha="left", va="top", fontsize=16, fontweight="bold", color="white", bbox=bbox_style, zorder=10)
ax_top.text(0.01, 0.96, "2", transform=ax_top.transAxes, ha="left", va="top", fontsize=16, fontweight="bold", color="white", bbox=bbox_style, zorder=10)
ax_left.text(0.01, 0.99, "3", transform=ax_left.transAxes, ha="left", va="top", fontsize=16, fontweight="bold", color="white", bbox=bbox_style, zorder=10)

for ax in (ax_main, ax_top, ax_left):
    for s in ax.spines.values():
        s.set_edgecolor('black')
        s.set_linewidth(1.2)

plt.show()