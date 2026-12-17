# 重畫 (d)(e) 與第二層對照圖：同一套樣式、依海報實際尺寸出圖，字級一致
# 用法：python scripts/figures/make_charts.py zh|en
# 數值取自專題報告 Table 7、Table 12 與第 6.1 節；輸出到 docs/figures/
import os
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

LANG = sys.argv[1]
for f in ("C:/Windows/Fonts/msjh.ttc", "C:/Windows/Fonts/msjhbd.ttc"):   # 中文字型（Windows）
    if os.path.exists(f):
        fm.fontManager.addfont(f)
OUT = os.path.join(os.path.dirname(__file__), "..", "..", "docs", "figures")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({
    "font.family": ["Calibri", "Microsoft JhengHei"],
    "font.size": 15, "axes.titlesize": 16, "axes.labelsize": 15,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#555555", "axes.linewidth": 1.0,
    "xtick.color": "#333333", "ytick.color": "#333333",
    "savefig.dpi": 300, "axes.axisbelow": True,
})
NEG, POS, REC, GRID = "#D55E00", "#0072B2", "#8FB8DE", "#DDDDDD"
zh = LANG == "zh"
YL = "相對 BN-Adapt (個百分點)" if zh else "vs BN-Adapt (pp)"
fmt = lambda v, sign=True: (f"{v:+.2f}" if sign else f"{v:.2f}").replace("-", "−")


def bars(ax, labels, vals, errs=None):
    cols = [POS if v > 0 else NEG for v in vals]
    ax.bar(range(len(vals)), vals, 0.62, color=cols, yerr=errs, capsize=5,
           error_kw=dict(ecolor="#444444", lw=1.2), zorder=3)
    ax.axhline(0, color="#222222", lw=1.2, zorder=4)
    ax.set_xticks(range(len(vals)), labels)
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_ylabel(YL)
    for i, v in enumerate(vals):
        if v == 0:
            continue
        off = (errs[i] if errs else 0) + 0.35
        ax.text(i, v + off if v > 0 else v - off, fmt(v), ha="center",
                va="bottom" if v > 0 else "top", fontsize=15, fontweight="bold",
                color=POS if v > 0 else NEG)


# (e) 因果干預：logit 偏移
fig, ax = plt.subplots(figsize=(5.0, 3.5))
lab = (["BN-Adapt\n（基準）", "TENT", "TENT＋\n無標籤\n偏移", "TENT＋\noracle\n偏移"] if zh else
       ["BN-Adapt\n(baseline)", "TENT", "TENT +\nlabel-free\noffset", "TENT +\noracle\noffset"])
bars(ax, lab, [0, -5.16, -1.64, 3.14])
ax.set_ylim(-7, 5); ax.set_yticks(range(-6, 5, 2))
fig.tight_layout(); fig.savefig(f"{OUT}/causal_{LANG}.png"); plt.close(fig)

# (f) 五種適應訊號
fig, ax = plt.subplots(figsize=(5.0, 3.5))
lab = (["不篩選", "硬篩選\n單側", "硬篩選\n雙側", "軟加權", "原型"] if zh else
       ["no\nfilter", "hard\n1-sided", "hard\n2-sided", "soft\nweight", "proto-\ntype"])
bars(ax, lab, [-5.16, -9.63, -3.62, -14.30, 2.86], [0.57, 1.07, 0.31, 1.05, 0.37])
ax.set_ylim(-18, 6)
fig.tight_layout(); fig.savefig(f"{OUT}/signals_{LANG}.png"); plt.close(fig)

# (c) 第二層：同翻轉率 40% 下，非互惠 vs 互惠
fig, ax = plt.subplots(figsize=(5.0, 3.5))
grp = ["severity 5", "乾淨影像" if zh else "clean (severity 0)"]
nr, nre = [-20.27, -19.90], [0.95, 4.20]
rc, rce = [-9.29, -1.88], [1.34, 1.13]
w = 0.36
x = [0, 1]
ax.bar([i - w / 2 for i in x], nr, w, yerr=nre, color=NEG, capsize=5,
       error_kw=dict(ecolor="#444444", lw=1.2), label="非互惠（A→B）" if zh else "non-reciprocal (A→B)", zorder=3)
ax.bar([i + w / 2 for i in x], rc, w, yerr=rce, color=REC, capsize=5,
       error_kw=dict(ecolor="#444444", lw=1.2), label="互惠（A↔B）" if zh else "reciprocal (A↔B)", zorder=3)
ax.axhline(0, color="#222222", lw=1.2, zorder=4)
for i in x:
    ax.text(i - w / 2, nr[i] - nre[i] - 0.6, fmt(nr[i], False), ha="center", va="top", fontsize=14, fontweight="bold", color=NEG)
    ax.text(i + w / 2, rc[i] - rce[i] - 0.6, fmt(rc[i], False), ha="center", va="top", fontsize=14, fontweight="bold", color="#3C6E9E")
for i, r in zip(x, ["2.2×", "10.6×"]):
    ax.text(i, 3.2, r, ha="center", va="center", fontsize=17, fontweight="bold", color="#1B3A7A")
ax.set_xticks(x, grp); ax.tick_params(axis="x", length=0)
ax.set_ylim(-28, 6); ax.set_yticks([0, -10, -20]); ax.grid(axis="y", color=GRID, lw=0.8); ax.set_ylabel(YL)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=13, frameon=False, ncol=2,
          handlelength=1.2, columnspacing=1.0)
fig.tight_layout(); fig.savefig(f"{OUT}/layer2_{LANG}.png"); plt.close(fig)
print("ok", LANG)

