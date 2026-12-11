"""生成扩展版任务5报告新增的 7 组蓝橙配色深度分析图表与人像跨范式拼图（图 12–18）。

全部基于 outputs/ 下真实产物及像素统计，同时输出 report/portrait_stats.json 供报告精确引用。
"""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "outputs" / ".mpl"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
from PIL import Image

OUT_DIR = ROOT / "report" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

NAVY = "#1B4F72"
STEEL = "#2874A6"
SKY = "#5DADE2"
ICE = "#AED6F1"
PEACH = "#F8C471"
AMBER = "#E67E22"
ORANGE = "#D35400"
DEEP_ORANGE = "#A04000"
SLATE = "#566573"

CMAP_B2O_LIGHT = LinearSegmentedColormap.from_list(
    "blue_to_orange_light",
    ["#F4F8FB", "#AED6F1", "#5DADE2", "#2874A6", "#E67E22", "#D35400"],
)
CMAP_B2O_DIV = LinearSegmentedColormap.from_list(
    "blue_to_orange_div",
    ["#154360", "#2874A6", "#85C1E9", "#F7F9F9", "#F5B041", "#D35400", "#873600"],
)

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "SimSun", "DejaVu Sans"],
    "font.serif": ["Times New Roman", "SimSun"],
    "axes.unicode_minus": False,
    "axes.edgecolor": "#34495E",
    "axes.linewidth": 0.8,
    "axes.grid": True,
    "grid.color": "#D5DBDB",
    "grid.linestyle": "--",
    "grid.linewidth": 0.55,
    "grid.alpha": 0.75,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.labelsize": 10,
    "axes.titlesize": 10.5,
    "legend.fontsize": 8.4,
    "figure.dpi": 240,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def read_json(rel: str):
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


# ==================== 图 12：0–9 类别覆盖分布 + 类内 RMS 多样性 ====================
def plot_class_dist_and_diversity():
    m_v = read_json("outputs/vanilla/metrics.json")["predicted_counts"]
    m_d = read_json("outputs/dcgan/metrics.json")["predicted_counts"]
    m_c = read_json("outputs/cgan/metrics.json")["predicted_counts"]

    div = read_json("outputs/extensions_v1/diagnostics/diversity.json")
    digits = np.arange(10)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.4))
    w = 0.27
    ax1.bar(digits - w, m_v, w, color=ORANGE, edgecolor=DEEP_ORANGE, lw=0.7, label="Vanilla GAN (熵 2.268)")
    ax1.bar(digits,     m_d, w, color=STEEL,  edgecolor=NAVY, lw=0.7, label="DCGAN (熵 2.280)")
    ax1.bar(digits + w, m_c, w, color=NAVY,   edgecolor="#0E2F44", lw=0.7, label="cGAN (熵 2.302)")
    ax1.axhline(500, color=SLATE, ls="--", lw=1.1, label="理想均衡线 (500 张/类)")
    ax1.set_xticks(digits)
    ax1.set_ylim(0, 860)
    ax1.set_xlabel("评测器 A 预测数字类别 (0–9)")
    ax1.set_ylabel("5,000 张生成样本中的预测计数")
    ax1.set_title("(a) 三类 GAN 预测类别覆盖分布（seed=42）", fontweight="bold", color=NAVY)
    ax1.legend(frameon=True, facecolor="white", ncol=2, loc="upper right", fontsize=7.8)
    style_ax(ax1)

    # (b) 逐类 RMS / 真实集比值热力图（3 行 × 10 列）
    mat = np.zeros((3, 10))
    for r_idx, key in enumerate(["vanilla", "dcgan", "cgan"]):
        for item in div[key]["per_predicted_class"]:
            d = int(item["digit"])
            mat[r_idx, d] = item["feature_pairwise_rms_distance"] / item["real_test_pairwise_rms_distance"]

    im = ax2.imshow(mat, cmap=CMAP_B2O_DIV, vmin=0.75, vmax=1.42, aspect="auto")
    ax2.set_xticks(digits)
    ax2.set_yticks([0, 1, 2])
    ax2.set_yticklabels(["Vanilla GAN", "DCGAN", "cGAN"])
    ax2.set_xlabel("数字类别 (0–9)")
    ax2.set_title("(b) 逐类特征 RMS 多样性相对真实集比值（1.0=与真实持平）", fontweight="bold", color=NAVY)
    ax2.grid(False)
    for i in range(3):
        for j in range(10):
            v = mat[i, j]
            col = "white" if (v > 1.25 or v < 0.85) else "#1C2833"
            ax2.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8.0, color=col, fontweight="bold")
    cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.03)
    cbar.set_label("RMS / 真实比值")

    fig.tight_layout(w_pad=2.0)
    fig.savefig(OUT_DIR / "12_class_dist_and_diversity.pdf")
    fig.savefig(OUT_DIR / "12_class_dist_and_diversity.png")
    plt.close(fig)


# ==================== 图 13：配对消融（标签平滑 + EMA）与 DCGAN 学习率曲线 ====================
def plot_paired_ablations_and_lr():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.4))

    # (a) 3 种子配对差值：DCGAN 平滑、Vanilla EMA(A/B)、DCGAN EMA(A/B)、cGAN EMA(A/B)
    labels = ["DCGAN\n平滑 0.9 (A)", "Vanilla\nEMA (A)", "Vanilla\nEMA (B)", "DCGAN\nEMA (A)", "DCGAN\nEMA (B)", "cGAN\nEMA (A)", "cGAN\nEMA (B)"]
    means = [0.198, -21.043, -45.034, 0.609, -0.187, -0.466, 0.553]
    sds   = [3.050,  20.017,  18.728, 1.146,  1.116,  1.261, 2.184]
    colors = [SKY, NAVY, STEEL, AMBER, ICE, NAVY, ORANGE]
    x = np.arange(len(labels))
    bars = ax1.bar(x, means, width=0.58, yerr=sds, capsize=3.5, color=colors, edgecolor="#1C2833", lw=0.75)
    ax1.axhline(0.0, color="#1C2833", lw=1.0)
    for bar, mv, sv in zip(bars, means, sds):
        if mv < 0:
            ax1.text(bar.get_x() + bar.get_width() / 2, mv - sv - 1.5, f"{mv:+.1f}", ha="center", va="top", fontsize=7.8, color=NAVY, fontweight="bold")
        else:
            ax1.text(bar.get_x() + bar.get_width() / 2, mv + sv + 1.2, f"{mv:+.2f}", ha="center", va="bottom", fontsize=7.8, color=DEEP_ORANGE, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.8)
    ax1.set_ylim(-73, 14)
    ax1.set_ylabel("配对 MNIST-FD 差值（处理 − 基准，负值更优）")
    ax1.set_title("(a) 单侧标签平滑与 EMA 的三随机种子配对效应", fontweight="bold", color=NAVY)
    style_ax(ax1)

    # (b) DCGAN lr_D 三档在评测器 A 与 B 下（普通/原BN、普通/校准BN、EMA/校准BN）
    lrs = ["1e-4", "2e-4 (基准)", "4e-4"]
    lx = np.arange(3)
    a_raw = [48.302, 44.987, 44.345]
    a_cal = [48.284, 44.920, 44.270]
    a_ema = [48.904, 45.529, 45.230]
    b_raw = [71.980, 68.925, 69.808]
    b_cal = [71.942, 68.766, 69.651]
    b_ema = [72.476, 68.579, 69.732]

    ax2.plot(lx, a_raw, color=NAVY, lw=2.0, marker="o", ms=6, label="A 空间：普通/原 BN")
    ax2.plot(lx, a_cal, color=STEEL, lw=1.7, ls="--", marker="s", ms=5.5, label="A 空间：普通/校准 BN")
    ax2.plot(lx, a_ema, color=SKY, lw=1.7, ls=":", marker="^", ms=6, label="A 空间：EMA/校准 BN")
    ax2.plot(lx, b_raw, color=DEEP_ORANGE, lw=2.0, marker="o", ms=6, label="B 空间：普通/原 BN")
    ax2.plot(lx, b_cal, color=ORANGE, lw=1.7, ls="--", marker="s", ms=5.5, label="B 空间：普通/校准 BN")
    ax2.plot(lx, b_ema, color=PEACH, lw=1.9, ls=":", marker="^", ms=6, label="B 空间：EMA/校准 BN")
    ax2.set_xticks(lx)
    ax2.set_xticklabels(lrs)
    ax2.set_ylim(40, 77)
    ax2.set_xlabel("DCGAN 判别器学习率 $lr_D$（固定 $lr_G=2\\times 10^{-4}$）")
    ax2.set_ylabel("MNIST-FD ↓（三种子均值）")
    ax2.set_title("(b) DCGAN 学习率、BN 校准与 EMA 交叉对照", fontweight="bold", color=NAVY)
    ax2.legend(frameon=True, facecolor="white", ncol=2, loc="center right", fontsize=7.6)
    style_ax(ax2)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(OUT_DIR / "13_paired_ablations_and_lr.pdf")
    fig.savefig(OUT_DIR / "13_paired_ablations_and_lr.png")
    plt.close(fig)


# ==================== 图 14：特征空间与像素空间最近邻距离审计 ====================
def plot_nearest_neighbor_audit():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.2))

    # (a) CNN 特征空间最近邻平均距离（5,000 生成图 vs 60,000 训练集）
    m_lbls = ["真实测试集\n(参考基线)", "cGAN\n(seed=42)", "Vanilla GAN\n(seed=42)", "DCGAN\n(seed=42)"]
    feat_nn = [9.178, 9.549, 10.575, 13.062]
    cols1 = [SLATE, NAVY, AMBER, STEEL]
    b1 = ax1.bar(np.arange(4), feat_nn, width=0.54, color=cols1, edgecolor="#1C2833", lw=0.8)
    ax1.axhline(9.178, color=SLATE, ls="--", lw=1.0, alpha=0.8)
    for bar, v in zip(b1, feat_nn):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.25, f"{v:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#1C2833")
    ax1.set_xticks(np.arange(4))
    ax1.set_xticklabels(m_lbls)
    ax1.set_ylim(0, 15.2)
    ax1.set_ylabel("128 维特征欧氏最近邻平均距离")
    ax1.set_title("(a) 5,000 张生成图到训练集的 CNN 特征最近邻距离", fontweight="bold", color=NAVY)
    style_ax(ax1)

    # (b) 随机 32 张生成图到 60,000 训练集像素 L2 最近邻 RMSE（三种子均值 ± SD）
    models = ["Vanilla GAN", "DCGAN", "cGAN"]
    base_nn = [0.17572, 0.18715, 0.16095]
    base_sd = [0.01481, 0.00554, 0.00463]
    ema_nn  = [0.14794, 0.18592, 0.15920]
    ema_sd  = [0.01198, 0.00547, 0.00355]
    x = np.arange(3)
    w = 0.34
    bb = ax2.bar(x - w / 2, base_nn, w, yerr=base_sd, capsize=4, color=STEEL, edgecolor=NAVY, lw=0.85, label="普通 Baseline (0/96 重复)")
    be = ax2.bar(x + w / 2, ema_nn,  w, yerr=ema_sd,  capsize=4, color=ORANGE, edgecolor=DEEP_ORANGE, lw=0.85, label="EMA 权重 (0/96 重复)")
    for bar, mv, sv in zip(bb, base_nn, base_sd):
        ax2.text(bar.get_x() + bar.get_width() / 2, mv + sv + 0.004, f"{mv:.3f}", ha="center", va="bottom", fontsize=8.2, color=NAVY, fontweight="bold")
    for bar, mv, sv in zip(be, ema_nn, ema_sd):
        ax2.text(bar.get_x() + bar.get_width() / 2, mv + sv + 0.004, f"{mv:.3f}", ha="center", va="bottom", fontsize=8.2, color=DEEP_ORANGE, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(models)
    ax2.set_ylim(0, 0.235)
    ax2.set_ylabel("归一化像素最近邻 RMSE")
    ax2.set_title("(b) 随机 32 张样本的像素空间 L2 最近邻审计（三种子）", fontweight="bold", color=NAVY)
    ax2.legend(frameon=True, facecolor="white", loc="upper right", fontsize=8.0)
    style_ax(ax2)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(OUT_DIR / "14_nearest_neighbor_audit.pdf")
    fig.savefig(OUT_DIR / "14_nearest_neighbor_audit.png")
    plt.close(fig)


# ==================== 图 15：3×3 风格矩阵损失热力图 + 等时间闭环与计时复测 ====================
def plot_style_matrix_and_isotime():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.3))

    # (a) 3x3 内容×风格 共同目标 (L_c + 1e6*L_s) 热力图
    contents = ["舞者\n(dancer)", "宇航员\n(astronaut)", "咖啡\n(coffee)"]
    styles = ["Picasso", "Mosaic", "Candy"]
    lc = np.array([
        [0.13173, 2.4920, 2.9575],
        [1.2903,  2.1970, 2.0309],
        [0.9902,  2.9563, 2.4379],
    ])
    ls = np.array([
        [8.1024e-8, 1.5762e-6, 2.5491e-6],
        [5.6132e-7, 7.8821e-7, 1.1383e-6],
        [4.7587e-7, 1.0042e-6, 1.4725e-6],
    ])
    tot = lc + 1e6 * ls
    im = ax1.imshow(tot, cmap=CMAP_B2O_LIGHT, vmin=0, vmax=6.0, aspect="auto")
    ax1.set_xticks(range(3))
    ax1.set_xticklabels(styles)
    ax1.set_yticks(range(3))
    ax1.set_yticklabels(contents)
    ax1.set_title("(a) 3×3 风格矩阵共同目标 $L_c + 10^6 L_s$ 分布", fontweight="bold", color=NAVY)
    ax1.grid(False)
    for i in range(3):
        for j in range(3):
            v = tot[i, j]
            col = "white" if v > 3.5 else "#1C2833"
            ax1.text(j, i, f"{v:.2f}\n($L_c$={lc[i,j]:.2f})", ha="center", va="center", fontsize=8.2, color=col, fontweight="bold")
    cbar = fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.03)
    cbar.set_label("共同目标值")

    # (b) 等时间闭环：多尺度相对单尺度的共同目标变化率 (%)（3 次计时重复均值 ± SD）
    pairs = ["舞者 × Picasso\n(0/3 更低)", "宇航员 × Mosaic\n(3/3 更低)", "咖啡 × Candy\n(0/3 更低)"]
    deltas = [7.85, -3.89, 2.55]
    sds = [0.22, 0.11, 0.14]
    cols = [ORANGE, NAVY, AMBER]
    x = np.arange(3)
    bars = ax2.bar(x, deltas, width=0.52, yerr=sds, capsize=4.5, color=cols, edgecolor="#1C2833", lw=0.85)
    ax2.axhline(0.0, color="#1C2833", lw=1.0)
    for bar, mv, sv in zip(bars, deltas, sds):
        if mv >= 0:
            ax2.text(bar.get_x() + bar.get_width() / 2, mv + sv + 0.35, f"+{mv:.2f}%", ha="center", va="bottom", fontsize=8.8, color=DEEP_ORANGE, fontweight="bold")
        else:
            ax2.text(bar.get_x() + bar.get_width() / 2, mv - sv - 0.35, f"{mv:.2f}%", ha="center", va="top", fontsize=8.8, color=NAVY, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(pairs)
    ax2.set_ylim(-6.0, 10.5)
    ax2.set_ylabel("等时间共同目标相对变化（多尺度 − 单尺度，%）")
    ax2.set_title("(b) 等时间（Isotime）多尺度 vs 单尺度配对检验（3 次重复）", fontweight="bold", color=NAVY)
    style_ax(ax2)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(OUT_DIR / "15_style_matrix_and_isotime.pdf")
    fig.savefig(OUT_DIR / "15_style_matrix_and_isotime.png")
    plt.close(fig)


# ==================== 图 16–18：人像多范式拼图（image_gen 九风格 + AdaIN 九小样）与低层图像统计分析 ====================
def compute_img_stats(img_rgb: np.ndarray, ref_rgb: np.ndarray | None = None):
    # img_rgb: float32 [0,1], HxWx3
    r, g, b = img_rgb[..., 0], img_rgb[..., 1], img_rgb[..., 2]
    luma = 0.299 * r + 0.587 * g + 0.114 * b
    cmax = np.max(img_rgb, axis=-1)
    cmin = np.min(img_rgb, axis=-1)
    sat = np.where(cmax > 1e-6, (cmax - cmin) / (cmax + 1e-6), 0.0)
    # 水平+垂直全变差 TV
    tv = float(np.mean(np.abs(np.diff(img_rgb, axis=0))) + np.mean(np.abs(np.diff(img_rgb, axis=1))))
    # 暖色指数 (R - B)
    warmth = float(np.mean(r - b))
    l1_diff = float(np.mean(np.abs(img_rgb - ref_rgb))) if ref_rgb is not None else 0.0
    return {
        "luma_mean": float(np.mean(luma)),
        "luma_std": float(np.std(luma)),
        "sat_mean": float(np.mean(sat)),
        "tv": tv,
        "warmth": warmth,
        "l1_to_orig": l1_diff,
    }


def plot_portrait_experiments():
    ig_dir = ROOT / "outputs" / "portrait_imagegen_v1"
    ad_dir = ROOT / "outputs" / "portrait_styles_v1"
    ver = read_json("outputs/portrait_imagegen_v1/verification.json")
    ad_res = read_json("outputs/portrait_styles_v1/results.json")

    # 统一在 350x500 尺度上计算可比低层图像统计（同时用较高分辨率拼图）
    orig_ig = Image.open(ig_dir / "original.jpg").convert("RGB")
    ref_arr = np.asarray(orig_ig.resize((350, 500), Image.Resampling.BICUBIC), dtype=np.float32) / 255.0
    orig_stats = compute_img_stats(ref_arr, ref_arr)

    ig_items = []
    # --- 图 16：原图 + image_gen 9 种风格 2×5 高清拼图 ---
    fig, axes = plt.subplots(2, 5, figsize=(12.6, 7.6), gridspec_kw={"wspace": 0.06, "hspace": 0.14})
    all_panels = [("原图 (Reference)", orig_ig, NAVY)]
    for asset in ver["assets"]:
        im = Image.open(ig_dir / asset["file"]).convert("RGB")
        arr = np.asarray(im.resize((350, 500), Image.Resampling.BICUBIC), dtype=np.float32) / 255.0
        st = compute_img_stats(arr, ref_arr)
        ig_items.append({"title": asset["title"], "file": asset["file"], "width": asset["width"], "height": asset["height"], **st})
        all_panels.append((asset["title"], im, STEEL if asset["file"].startswith(("01", "02", "03")) else ORANGE))

    for ax, (title, im, tcol) in zip(axes.flat, all_panels):
        ax.imshow(im.resize((420, 600), Image.Resampling.LANCZOS))
        ax.set_title(title, fontsize=10.0, fontweight="bold", color=tcol, pad=4)
        ax.axis("off")
    fig.savefig(OUT_DIR / "16_portrait_imagegen_grid.png", dpi=240)
    plt.close(fig)

    # --- 图 18：portrait_styles_v1 AdaIN 人像 3 风格 × 3 强度拼图 ---
    orig_ad = Image.open(ad_dir / "original.png").convert("RGB")
    ref_ad_arr = np.asarray(orig_ad.resize((350, 500), Image.Resampling.BICUBIC), dtype=np.float32) / 255.0
    ad_items = []

    presets = [("picasso", "抽象油画 (Picasso)"), ("mosaic", "马赛克 (Mosaic)"), ("candy", "彩色笔触 (Candy)")]
    strengths = [0.25, 0.5, 0.75]
    sec_map = {r["id"]: r["seconds"] for r in ad_res}

    fig, axes = plt.subplots(3, 4, figsize=(11.0, 9.6), gridspec_kw={"wspace": 0.06, "hspace": 0.14})
    for r_i, (pkey, plbl) in enumerate(presets):
        ref_style = Image.open(ad_dir / f"{pkey}_reference.png").convert("RGB")
        axes[r_i, 0].imshow(ref_style.resize((360, 480), Image.Resampling.LANCZOS))
        axes[r_i, 0].set_title(f"{plbl}\n风格参考图", fontsize=9.2, fontweight="bold", color=NAVY)
        axes[r_i, 0].axis("off")
        for c_i, s_val in enumerate(strengths):
            fid = f"{pkey}_adain_{s_val}"
            im = Image.open(ad_dir / f"{fid}.png").convert("RGB")
            arr = np.asarray(im.resize((350, 500), Image.Resampling.BICUBIC), dtype=np.float32) / 255.0
            st = compute_img_stats(arr, ref_ad_arr)
            ad_items.append({"id": fid, "preset": pkey, "strength": s_val, "seconds": sec_map.get(fid, 0.0), **st})
            axes[r_i, c_i + 1].imshow(im.resize((360, 480), Image.Resampling.LANCZOS))
            axes[r_i, c_i + 1].set_title(f"AdaIN 强度={s_val}\n({sec_map.get(fid,0)*1000:.1f} ms)", fontsize=9.0, fontweight="bold", color=STEEL if s_val < 0.7 else ORANGE)
            axes[r_i, c_i + 1].axis("off")
    fig.savefig(OUT_DIR / "18_portrait_adain_grid.png", dpi=220)
    plt.close(fig)

    # --- 图 17：人像跨范式量化对比（AdaIN 三强度轨迹 vs image_gen 九风格分布）---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6))

    # (a) L1 像素结构偏离度 vs 饱和度均值（蓝橙散点 + AdaIN 强度连线）
    ad_colors = {"picasso": NAVY, "mosaic": STEEL, "candy": SKY}
    for pkey, plbl in [("picasso", "AdaIN-Picasso"), ("mosaic", "AdaIN-Mosaic"), ("candy", "AdaIN-Candy")]:
        sub = sorted([x for x in ad_items if x["preset"] == pkey], key=lambda t: t["strength"])
        xs = [t["l1_to_orig"] for t in sub]
        ys = [t["sat_mean"] for t in sub]
        ax1.plot(xs, ys, color=ad_colors[pkey], lw=1.9, marker="o", ms=6, label=f"{plbl} (0.25→0.75)")
        ax1.annotate("0.75", (xs[-1], ys[-1]), textcoords="offset points", xytext=(4, 2), fontsize=7.5, color=ad_colors[pkey])

    # 原图基准点
    ax1.scatter([0.0], [orig_stats["sat_mean"]], c="#1C2833", marker="*", s=130, zorder=6, label="原图基准 (L1=0)")

    # image_gen 九风格（按类别分蓝/橙色）
    photo_names = {"自然人像摄影", "电影剧照", "商业杂志写真"}
    for item in ig_items:
        is_photo = item["title"] in photo_names
        c = AMBER if is_photo else ORANGE
        mk = "^" if is_photo else "s"
        ax1.scatter([item["l1_to_orig"]], [item["sat_mean"]], c=c, marker=mk, s=62, edgecolors="#1C2833", lw=0.6, zorder=5)
        ofs = (5, 3)
        if item["title"] == "水墨":
            ofs = (5, -10)
        elif item["title"] == "商业杂志写真":
            ofs = (-48, 6)
        elif item["title"] == "厚涂油画":
            ofs = (-32, -12)
        ax1.annotate(item["title"], (item["l1_to_orig"], item["sat_mean"]), textcoords="offset points", xytext=ofs, fontsize=7.8, color=DEEP_ORANGE if not is_photo else "#9A7D0A", fontweight="bold")

    ax1.scatter([], [], c=AMBER, marker="^", s=55, edgecolors="#1C2833", lw=0.6, label="image_gen 摄影写实类 (3)")
    ax1.scatter([], [], c=ORANGE, marker="s", s=55, edgecolors="#1C2833", lw=0.6, label="image_gen 绘画/科幻类 (6)")
    ax1.set_xlabel("相对原图的归一化像素 L1 偏离度")
    ax1.set_ylabel("平均 HSV 饱和度")
    ax1.set_title("(a) 真实人像跨范式偏移：像素 L1 偏离 vs 色彩饱和度", fontweight="bold", color=NAVY)
    ax1.legend(frameon=True, facecolor="white", loc="upper left", fontsize=7.4)
    style_ax(ax1)

    # (b) image_gen 九风格的全变差 TV（笔触/纹理复杂度）与暖色偏移 (R-B) 排序柱状图
    names = [it["title"] for it in ig_items]
    tvs = [it["tv"] for it in ig_items]
    warms = [it["warmth"] for it in ig_items]
    y_pos = np.arange(len(names))
    bar_cols = [STEEL if n in photo_names else (SKY if n in {"水彩", "铅笔素描", "水墨"} else ORANGE) for n in names]
    bars = ax2.barh(y_pos, tvs, height=0.62, color=bar_cols, edgecolor="#1C2833", lw=0.7)
    ax2.axvline(orig_stats["tv"], color=NAVY, ls="--", lw=1.3, label=f"原图 TV 基准 ({orig_stats['tv']:.3f})")
    for bar, tv_v, w_v in zip(bars, tvs, warms):
        ax2.text(tv_v + 0.002, bar.get_y() + bar.get_height() / 2, f"TV={tv_v:.3f} | 暖度{w_v:+.2f}", va="center", ha="left", fontsize=7.6, color="#1C2833")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(names)
    ax2.invert_yaxis()
    ax2.set_xlim(0, max(tvs) * 1.48)
    ax2.set_xlabel("图像全变差 TV（反映高频纹理与笔触复杂度）")
    ax2.set_title("(b) image_gen 九种人像重绘风格的纹理复杂度与色温", fontweight="bold", color=NAVY)
    ax2.legend(frameon=True, facecolor="white", loc="lower right", fontsize=8.0)
    style_ax(ax2)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(OUT_DIR / "17_portrait_cross_paradigm_stats.pdf")
    fig.savefig(OUT_DIR / "17_portrait_cross_paradigm_stats.png")
    plt.close(fig)

    # 保存精确统计 JSON 供报告引用
    out_json = {"original": orig_stats, "imagegen": ig_items, "adain": ad_items}
    (ROOT / "report" / "portrait_stats.json").write_text(json.dumps(out_json, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    print("Generating extra blue-to-orange figures (12-18)...")
    plot_class_dist_and_diversity()
    plot_paired_ablations_and_lr()
    plot_nearest_neighbor_audit()
    plot_style_matrix_and_isotime()
    plot_portrait_experiments()
    print("Done! Saved figures 12-18 and report/portrait_stats.json.")


if __name__ == "__main__":
    main()
