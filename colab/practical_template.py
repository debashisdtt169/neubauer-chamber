# %% [markdown]
# # 🔬 Neubauer Chamber Practical — blood cell counting in Python
# **How a haemocytometer turns a few counted cells into cells per mm³ of blood.**
#
# The improved Neubauer chamber is a thick glass slide with a ruled 3 mm × 3 mm grid and a
# coverslip held **0.1 mm** above it. Diluted blood fills the gap, so every square of the grid
# holds a known volume. Count the cells in some squares, then scale up:
#
# $$\text{Cells/mm}^3 = \frac{N \times \text{dilution}}{\text{area counted (mm}^2) \times \text{depth (mm)}}$$
#
# | | WBC | RBC |
# |---|---|---|
# | Pipette / dilution | WBC pipette, 1 : 20 (Türk's fluid) | RBC pipette, 1 : 200 (Hayem's fluid) |
# | Squares counted | 4 corner large squares (1 mm² each) | 5 medium squares in the centre (0.04 mm² each) |
# | Volume counted | 4 × 1 × 0.1 = 0.4 mm³ | 5 × 0.04 × 0.1 = 0.02 mm³ |
# | Formula | **N × 50** | **N × 10,000** |
#
# This notebook draws the chamber, fills it with simulated cells, counts them with the **L-rule**,
# calculates WBC and RBC counts for eight patients, shows why counting more cells is more accurate,
# and ends by building the **phone app** and a **Mac app**.
#
# ▶ **Runtime → Run all**, or run each cell from top to bottom (Shift + Enter).

# %%
# ── Cell 1: Setup ─────────────────────────────────────────────
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import pandas as pd
from IPython.display import display, HTML

plt.rcParams.update({"figure.dpi": 110, "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False})
INK, WBC_C, RBC_C, OK, NO = "#1d3557", "#6a4c93", "#d62828", "#2a9d8f", "#adb5bd"
rng = np.random.default_rng(7)          # change 7 for a different "slide"
print("✅ Libraries loaded. Ready for the Neubauer chamber practical.")

# %%
# ── Cell 2: The chamber — draw the improved Neubauer ruling ──────────
DEPTH = 0.1                      # mm, gap under the coverslip
WBC_SQUARES = [(0, 2), (2, 2), (0, 0), (2, 0)]          # corner 1 mm squares (x0, y0)
RBC_SQUARES = [(1.0, 1.8), (1.8, 1.8), (1.4, 1.4), (1.0, 1.0), (1.8, 1.0)]  # 0.2 mm squares

def draw_ruling(ax, lw=1.0):
    """Improved Neubauer ruling: 9 large squares; centre one split 5×5 (and 20×20 tiny)."""
    for i in range(4):                                   # large 1 mm lines
        ax.plot([i, i], [0, 3], color=INK, lw=lw * 1.6)
        ax.plot([0, 3], [i, i], color=INK, lw=lw * 1.6)
    for x0, y0 in WBC_SQUARES:                           # corner squares: 4×4 of 0.25 mm
        for k in (0.25, 0.5, 0.75):
            ax.plot([x0 + k] * 2, [y0, y0 + 1], color=INK, lw=lw * 0.5)
            ax.plot([x0, x0 + 1], [y0 + k] * 2, color=INK, lw=lw * 0.5)
    for k in np.arange(1, 2.001, 0.2):                   # centre square: 5×5 of 0.2 mm (triple lines)
        for d in (-0.007, 0, 0.007):
            ax.plot([k + d] * 2, [1, 2], color=INK, lw=lw * 0.45)
            ax.plot([1, 2], [k + d] * 2, color=INK, lw=lw * 0.45)
    for k in np.arange(1, 2.001, 0.05):                  # 20×20 tiny squares of 0.05 mm
        ax.plot([k, k], [1, 2], color=INK, lw=lw * 0.15)
        ax.plot([1, 2], [k, k], color=INK, lw=lw * 0.15)

fig, ax = plt.subplots(figsize=(6.4, 6.4))
draw_ruling(ax)
for x0, y0 in WBC_SQUARES:
    ax.add_patch(mpatches.Rectangle((x0, y0), 1, 1, fc=WBC_C, alpha=0.15))
for x0, y0 in RBC_SQUARES:
    ax.add_patch(mpatches.Rectangle((x0, y0), 0.2, 0.2, fc=RBC_C, alpha=0.35))
ax.set_xlim(-0.05, 3.05); ax.set_ylim(-0.05, 3.05); ax.set_aspect("equal"); ax.axis("off")
ax.set_title("Improved Neubauer ruling (3 × 3 mm)\npurple = WBC squares · red = RBC squares",
             fontsize=11)
plt.show()
print(f"WBC volume counted = 4 × 1 mm² × {DEPTH} mm = {4*1*DEPTH:.2f} mm³")
print(f"RBC volume counted = 5 × 0.04 mm² × {DEPTH} mm = {5*0.04*DEPTH:.3f} mm³")

# %%
# ── Cell 3: Fill a square with cells and count with the L-rule ─────────
# Cells sit at random (Poisson). A cell touching the TOP or LEFT border is counted,
# one touching the BOTTOM or RIGHT border is not, so no cell is counted twice.

def scatter_cells(true_per_mm3, dilution, region, radius, rng):
    """Random cell centres over region (x0, y0, x1, y1) in mm, including a border margin."""
    x0, y0, x1, y1 = region
    area = (x1 - x0 + 2 * radius) * (y1 - y0 + 2 * radius)
    n = rng.poisson(true_per_mm3 / dilution * DEPTH * area)
    xs = rng.uniform(x0 - radius, x1 + radius, n)
    ys = rng.uniform(y0 - radius, y1 + radius, n)
    return xs, ys

def l_rule(xs, ys, sq, radius):
    """Return boolean array: True = count this cell in square sq = (x0, y0, size)."""
    x0, y0, s = sq
    x1, y1 = x0 + s, y0 + s
    touches = (xs > x0 - radius) & (xs < x1 + radius) & (ys > y0 - radius) & (ys < y1 + radius)
    # exclude cells touching the right or bottom line (y is up in our plots → bottom = y0)
    on_right = np.abs(xs - x1) < radius
    on_bottom = np.abs(ys - y0) < radius
    return touches & ~on_right & ~on_bottom

def show_square(ax, xs, ys, sq, radius, color, title):
    x0, y0, s = sq
    counted = l_rule(xs, ys, sq, radius)
    sub = s / 4
    for k in np.arange(x0, x0 + s + 1e-9, sub):
        ax.plot([k, k], [y0, y0 + s], color=INK, lw=0.6)
    for k in np.arange(y0, y0 + s + 1e-9, sub):
        ax.plot([x0, x0 + s], [k, k], color=INK, lw=0.6)
    ax.plot([x0, x0, x0 + s], [y0, y0 + s, y0 + s], color=OK, lw=3)        # count these lines
    ax.plot([x0, x0 + s, x0 + s], [y0, y0, y0 + s], color=RBC_C, lw=3, ls="--")  # not these
    near = (xs > x0 - 2 * radius) & (xs < x0 + s + 2 * radius) & (ys > y0 - 2 * radius) & (ys < y0 + s + 2 * radius)
    for x, y, c in zip(xs[near], ys[near], counted[near]):
        ax.add_patch(plt.Circle((x, y), radius, fc=color if c else "none",
                                ec=color if c else NO, lw=1.2, alpha=0.9 if c else 0.8))
    pad = s * 0.08
    ax.set_xlim(x0 - pad, x0 + s + pad); ax.set_ylim(y0 - pad, y0 + s + pad)
    ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(f"{title}\ncounted N = {counted.sum()}", fontsize=10)
    return counted.sum()

# A normal adult: WBC 7,500 /mm³, RBC 5.0 million /mm³
wx, wy = scatter_cells(7500, 20, (0, 0, 3, 3), 0.007, rng)
rx, ry = scatter_cells(5.0e6, 200, (1, 1, 2, 2), 0.0035, rng)

fig, axes = plt.subplots(1, 2, figsize=(11, 5.4))
show_square(axes[0], wx, wy, (0, 2, 1), 0.007, WBC_C, "One WBC square (1 mm², top-left corner)")
show_square(axes[1], rx, ry, (1.0, 1.8, 0.2), 0.0035, RBC_C, "One RBC square (0.2 mm, centre top-left)")
fig.text(0.5, 0.01, "Solid green border = count cells touching it · dashed red border = don't count · "
         "grey outline = not counted", ha="center", fontsize=9)
plt.show()

# %%
# ── Cell 4: Count all squares and calculate ───────────────────────────
def count_wbc(true, rng, show=False):
    xs, ys = scatter_cells(true, 20, (0, 0, 3, 3), 0.007, rng)
    per_sq = [int(l_rule(xs, ys, (x0, y0, 1), 0.007).sum()) for x0, y0 in WBC_SQUARES]
    return per_sq, sum(per_sq) * 20 / (4 * 1 * DEPTH)            # = N × 50

def count_rbc(true, rng):
    xs, ys = scatter_cells(true, 200, (1, 1, 2, 2), 0.0035, rng)
    per_sq = [int(l_rule(xs, ys, (x0, y0, 0.2), 0.0035).sum()) for x0, y0 in RBC_SQUARES]
    return per_sq, sum(per_sq) * 200 / (5 * 0.04 * DEPTH)        # = N × 10,000

w_sq, wbc = count_wbc(7500, rng)
r_sq, rbc = count_rbc(5.0e6, rng)
print("WBC — cells in the 4 corner squares:", w_sq, "→ N =", sum(w_sq))
print(f"      WBC = N × 20 / 0.4 = N × 50 = {sum(w_sq)} × 50 = {wbc:,.0f} cells/mm³   (true 7,500)")
print("RBC — cells in the 5 centre squares:", r_sq, "→ N =", sum(r_sq))
print(f"      RBC = N × 200 / 0.02 = N × 10,000 = {sum(r_sq)} × 10,000 = {rbc/1e6:.2f} million/mm³   (true 5.00)")

# %%
# ── Cell 5: Observation table — eight patients ───────────────────────
NORMAL = {"WBC": (4000, 11000), "RBC_M": (4.5e6, 5.9e6), "RBC_F": (3.8e6, 5.2e6)}
PATIENTS = [  # name, sex, true WBC /mm³, true RBC /mm³
    ("Healthy man",            "M",  7_500, 5.2e6),
    ("Healthy woman",          "F",  6_800, 4.5e6),
    ("Iron-deficiency anaemia","F",  6_500, 3.1e6),
    ("Polycythaemia vera",     "M", 12_500, 7.2e6),
    ("Bacterial infection",    "M", 18_000, 5.0e6),
    ("Leukaemia (CML)",        "M", 85_000, 3.6e6),
    ("Leukopenia (chemo)",     "F",  2_200, 3.9e6),
    ("High-altitude resident", "M",  7_000, 6.4e6),
]
def judge(value, lo, hi, low_word, high_word):
    return "Normal" if lo <= value <= hi else (low_word if value < lo else high_word)

rows = []
for name, sex, tw, tr in PATIENTS:
    w_sq, w = count_wbc(tw, rng)
    r_sq, r = count_rbc(tr, rng)
    lo, hi = NORMAL["RBC_" + sex]
    rows.append({"Subject": name, "Sex": sex,
                 "WBC N (4 sq)": sum(w_sq), "WBC /mm³": int(w),
                 "WBC result": judge(w, *NORMAL["WBC"], "Leukopenia", "Leukocytosis"),
                 "RBC N (5 sq)": sum(r_sq), "RBC million/mm³": round(r / 1e6, 2),
                 "RBC result": judge(r, lo, hi, "Low (anaemia)", "High (polycythaemia)")})
table = pd.DataFrame(rows)
display(table.style.apply(lambda col: ["color:#d62828;font-weight:bold" if v not in ("Normal",) and
                                        isinstance(v, str) and col.name.endswith("result") else ""
                                        for v in col], axis=0).hide(axis="index"))
table.to_csv("neubauer_observations.csv", index=False)
print("Normal: WBC 4,000–11,000 /mm³ · RBC men 4.5–5.9, women 3.8–5.2 million/mm³")
print("💡 With 85,000 WBC the corner squares are crowded: in the lab you would use a higher dilution (1:200).")

# %%
# ── Cell 6: Why count more cells? Poisson counting error ──────────────
# Count the same blood 1,000 times. More cells counted → smaller spread.
reps = 1000
wbc_reps = [count_wbc(7500, rng)[1] for _ in range(reps)]
one_sq = [l_rule(*scatter_cells(7500, 20, (0, 0, 1, 1), 0.007, rng), (0, 0, 1), 0.007).sum()
          * 20 / (1 * DEPTH) for _ in range(reps)]

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
bins = np.arange(2900, 12100, 200)   # matches the 200-cell steps of a 1-square count
axes[0].hist(one_sq, bins, color=NO, alpha=0.8, label="1 square counted")
axes[0].hist(wbc_reps, bins, color=WBC_C, alpha=0.75, label="4 squares counted")
axes[0].axvline(7500, color="k", ls="--", lw=1)
axes[0].set_xlabel("WBC count (/mm³)"); axes[0].set_ylabel("how often"); axes[0].legend()
axes[0].set_title("Same blood, 1,000 counts")
N = np.arange(10, 1001)
axes[1].plot(N, 100 / np.sqrt(N), color=INK, lw=2)
for n, lab in ((150, "WBC: ~150 cells"), (500, "RBC: ~500 cells")):
    axes[1].plot(n, 100 / np.sqrt(n), "o", color=RBC_C)
    axes[1].annotate(f"{lab}\n±{100/np.sqrt(n):.1f}%", (n, 100 / np.sqrt(n)),
                     (n + 60, 100 / np.sqrt(n) + 4), fontsize=9)
axes[1].set_xlabel("cells counted (N)"); axes[1].set_ylabel("counting error, CV %")
axes[1].set_title("Poisson error = 1/√N")
plt.tight_layout(); plt.savefig("neubauer_results.png", dpi=160, bbox_inches="tight"); plt.show()
print(f"1 square: CV = {np.std(one_sq)/np.mean(one_sq)*100:.1f}%   4 squares: CV = "
      f"{np.std(wbc_reps)/np.mean(wbc_reps)*100:.1f}%")

# %%
# ── Cell 7: Try it yourself — sliders ────────────────────────────────
try:
    import ipywidgets as W
    def explore(cell="WBC", true_count=7500, dilution=20, seed=1):
        r = np.random.default_rng(seed)
        if cell == "WBC":
            xs, ys = scatter_cells(true_count, dilution, (0, 0, 3, 3), 0.007, r)
            N = sum(int(l_rule(xs, ys, (x0, y0, 1), 0.007).sum()) for x0, y0 in WBC_SQUARES)
            vol, unit = 0.4, "/mm³"
            fig, ax = plt.subplots(figsize=(5, 5))
            show_square(ax, xs, ys, (0, 2, 1), 0.007, WBC_C, "Top-left WBC square")
        else:
            xs, ys = scatter_cells(true_count, dilution, (1, 1, 2, 2), 0.0035, r)
            N = sum(int(l_rule(xs, ys, (x0, y0, 0.2), 0.0035).sum()) for x0, y0 in RBC_SQUARES)
            vol, unit = 0.02, "/mm³"
            fig, ax = plt.subplots(figsize=(5, 5))
            show_square(ax, xs, ys, (1.0, 1.8, 0.2), 0.0035, RBC_C, "Top-left RBC square")
        plt.show()
        result = N * dilution / vol
        print(f"N = {N} cells · factor = {dilution}/{vol} = {dilution/vol:,.0f} · "
              f"count = {result:,.0f}{unit}  (true {true_count:,.0f}) · error ±{100/np.sqrt(max(N,1)):.0f}%")
    W.interact(explore, cell=["WBC", "RBC"],
               true_count=W.IntSlider(7500, 1000, 6_000_000, 500, continuous_update=False),
               dilution=W.Dropdown(options=[10, 20, 100, 200], value=20),
               seed=W.IntSlider(1, 1, 50))
    print("Tip: RBC → set true_count to ~5,000,000 and dilution to 200.")
except ImportError:
    print("ipywidgets not available here; the sliders work in Google Colab.")

# %% [markdown]
# ## 🎓 Viva questions (click to reveal)
# <details><summary>1. What is the depth of the counting chamber?</summary>0.1 mm, set by the raised platforms that hold the coverslip.</details>
# <details><summary>2. Why is the WBC factor 50?</summary>Dilution 20 ÷ volume 0.4 mm³ (4 squares × 1 mm² × 0.1 mm) = 50.</details>
# <details><summary>3. Why is the RBC factor 10,000?</summary>Dilution 200 ÷ volume 0.02 mm³ (5 squares × 0.04 mm² × 0.1 mm) = 10,000.</details>
# <details><summary>4. What is the L-rule?</summary>Count cells touching two borders (top and left) and ignore cells touching the other two (bottom and right), so a cell on a line is counted exactly once.</details>
# <details><summary>5. What does Türk's fluid do?</summary>Glacial acetic acid lyses RBCs; gentian violet stains WBC nuclei so they are easy to see.</details>
# <details><summary>6. Why is Hayem's fluid isotonic?</summary>So RBCs do not swell or shrink (NaCl + Na₂SO₄ keep tonicity; HgCl₂ prevents fungal growth).</details>
# <details><summary>7. Why discard the first few drops from the pipette?</summary>The stem holds only diluting fluid, which would dilute the chamber further and give a falsely low count.</details>
# <details><summary>8. Name four sources of error.</summary>Wrong dilution (bubbles in pipette, not sucking exactly to the mark), overfilling or underfilling the chamber, cells not settled, clumping, dirty chamber, Poisson counting error with too few cells.</details>
# <details><summary>9. Why are nucleated RBCs a problem in WBC counts?</summary>Türk's fluid lyses RBCs but not nucleated RBCs, so they are counted as WBCs; correct with: true WBC = total × 100 / (100 + nRBC per 100 WBC).</details>

# %%
# ── Cell 8: Save the phone app + graphs ──────────────────────────────
import base64, gzip, os
APP_HTML = gzip.decompress(base64.b64decode(APP_B64)).decode("utf-8")
with open("neubauer_chamber_app.html", "w", encoding="utf-8") as f:
    f.write(APP_HTML)
print(f"✅ neubauer_chamber_app.html ({len(APP_HTML)/1024:.0f} KB): the 12-slide animated lesson, works offline.")
print("   Saved too: neubauer_observations.csv, neubauer_results.png")
display(HTML('<iframe width="900" height="560" style="border:1px solid #ccc;border-radius:12px" '
             'src="data:text/html;base64,' + base64.b64encode(APP_HTML.encode()).decode() + '"></iframe>'))

# %% [markdown]
# ## 💻 Get the app on your MacBook
# Run the next cell. It builds **Neubauer Chamber.app** with its own icon and downloads
# **Neubauer_Chamber_Mac.zip** (plus the phone app, the CSV table and the graph).
#
# **On your Mac:**
# 1. Double-click the zip in Downloads → **Neubauer Chamber.app** appears.
# 2. Drag it into **Applications** (optional: then onto the Dock).
# 3. First launch only: macOS says it "can't be verified", so click **Done**, then
#    **System Settings → Privacy & Security** → scroll down → **Open Anyway**.
#    *(Or paste into Terminal once:* `xattr -dr com.apple.quarantine "/Applications/Neubauer Chamber.app"` *)*
#
# It opens in its own window (Chrome app mode, or Safari if Chrome isn't installed) and works offline.

# %%
# ── Cell 9: Build the Mac app (.app) and download everything ─────────
import io, struct, time, zipfile
NOW = time.localtime()[:6]
APP = "Neubauer Chamber.app"

def icon_png(size):
    fig = plt.figure(figsize=(1, 1), dpi=size)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.add_patch(mpatches.FancyBboxPatch((0.06, 0.06), 0.88, 0.88,
                 boxstyle="round,pad=0,rounding_size=0.2", fc="#f4f1ea", ec="#1d3557", lw=2.5))
    g0, g1 = 0.2, 0.8
    for k in np.linspace(g0, g1, 4):
        ax.plot([k, k], [g0, g1], color="#1d3557", lw=2.2)
        ax.plot([g0, g1], [k, k], color="#1d3557", lw=2.2)
    for k in np.linspace(0.4, 0.6, 6):
        ax.plot([k, k], [0.4, 0.6], color="#1d3557", lw=0.6)
        ax.plot([0.4, 0.6], [k, k], color="#1d3557", lw=0.6)
    r = np.random.default_rng(3)
    for x, y in r.uniform(0.22, 0.78, (14, 2)):
        ax.add_patch(plt.Circle((x, y), 0.022, color="#d62828", alpha=0.85))
    for x, y in ((0.3, 0.7), (0.7, 0.3), (0.28, 0.3)):
        ax.add_patch(plt.Circle((x, y), 0.035, color="#6a4c93"))
    buf = io.BytesIO(); fig.savefig(buf, format="png", transparent=True); plt.close(fig)
    return buf.getvalue()

icns_body = b""
for code, px in ((b"ic07", 128), (b"ic08", 256), (b"ic09", 512), (b"ic10", 1024)):
    png = icon_png(px)
    icns_body += code + struct.pack(">I", len(png) + 8) + png
ICNS = b"icns" + struct.pack(">I", len(icns_body) + 8) + icns_body

PLIST = """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>CFBundleName</key><string>Neubauer Chamber</string>
  <key>CFBundleDisplayName</key><string>Neubauer Chamber</string>
  <key>CFBundleIdentifier</key><string>lab.virtual.neubauerchamber</string>
  <key>CFBundleVersion</key><string>1.0</string>
  <key>CFBundleShortVersionString</key><string>1.0</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleExecutable</key><string>NeubauerChamber</string>
  <key>CFBundleIconFile</key><string>AppIcon</string>
  <key>LSMinimumSystemVersion</key><string>10.13</string>
  <key>NSHighResolutionCapable</key><true/>
</dict></plist>
"""

LAUNCHER = r"""#!/bin/bash
RES="$(cd "$(dirname "$0")/../Resources" && pwd)"
URL="file://${RES// /%20}/index.html"
CHROME="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
if [ -x "$CHROME" ]; then
  exec "$CHROME" --app="$URL" --user-data-dir="$HOME/Library/Application Support/NeubauerChamber" \
       --window-size=1280,820 --no-first-run --no-default-browser-check
else
  open -a Safari "$URL"
fi
"""

def add(z, path, data, mode=0o644):
    info = zipfile.ZipInfo(path, NOW); info.create_system = 3
    info.external_attr = (0o100000 | mode) << 16; info.compress_type = zipfile.ZIP_DEFLATED
    z.writestr(info, data)

zip_name = "Neubauer_Chamber_Mac.zip"
with zipfile.ZipFile(zip_name, "w") as z:
    for d in ("", "Contents/", "Contents/MacOS/", "Contents/Resources/"):
        info = zipfile.ZipInfo(f"{APP}/{d}", NOW); info.create_system = 3
        info.external_attr = (0o040755 << 16) | 0x10; z.writestr(info, b"")
    add(z, f"{APP}/Contents/Info.plist", PLIST)
    add(z, f"{APP}/Contents/PkgInfo", "APPL????")
    add(z, f"{APP}/Contents/MacOS/NeubauerChamber", LAUNCHER, 0o755)
    add(z, f"{APP}/Contents/Resources/index.html", APP_HTML)
    add(z, f"{APP}/Contents/Resources/AppIcon.icns", ICNS)

display(HTML(f'<img src="data:image/png;base64,{base64.b64encode(icon_png(256)).decode()}" width=128>'))
print(f"✅ Built {zip_name} ({os.path.getsize(zip_name)/1024:.0f} KB) — your Mac app with its icon above.")
try:
    from google.colab import files
    for f in (zip_name, "neubauer_chamber_app.html", "neubauer_observations.csv", "neubauer_results.png"):
        files.download(f)
    print("⬇️  Downloading 4 files (Chrome may ask 'Allow multiple downloads?' → Allow).")
except ImportError:
    print("Not in Colab — the files are saved next to this notebook.")
