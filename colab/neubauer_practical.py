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
APP_B64 = """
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
4QsBAA==
"""
APP_HTML = gzip.decompress(base64.b64decode(APP_B64.replace("\n", ""))).decode("utf-8")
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
