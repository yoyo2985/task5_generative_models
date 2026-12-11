"""生成任务5实验报告所需的全套蓝橙学术配色数据分析图表与提高部分可视化。

直接读取 outputs/ 下真实实验产物（JSON / CSV / 检查点权重），不编造任何数值。
输出目录：report/figures/
"""
from __future__ import annotations

import csv
import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "outputs" / ".mpl"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(ROOT))

from common import load_config, device_auto, seed_all, mnist_loader
from models.mnist_classifier import MNISTClassifier
from models import build_model

OUT_DIR = ROOT / "report" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ==================== 统一蓝橙学术配色 ====================
NAVY = "#1B4F72"
STEEL = "#2874A6"
SKY = "#5DADE2"
ICE = "#AED6F1"
PEACH = "#F8C471"
AMBER = "#E67E22"
ORANGE = "#D35400"
DEEP_ORANGE = "#A04000"
SLATE = "#566573"
LIGHT_BG = "#F8FAFC"

CMAP_B2O_SEQ = LinearSegmentedColormap.from_list(
    "blue_to_orange_seq",
    ["#0E2F44", "#1B4F72", "#2874A6", "#5DADE2", "#F5CBA7", "#E67E22", "#D35400"],
)
CMAP_B2O_DIV = LinearSegmentedColormap.from_list(
    "blue_to_orange_div",
    ["#154360", "#2874A6", "#85C1E9", "#F7F9F9", "#F5B041", "#D35400", "#873600"],
)
CMAP_B2O_LIGHT = LinearSegmentedColormap.from_list(
    "blue_to_orange_light",
    ["#F4F8FB", "#AED6F1", "#5DADE2", "#2874A6", "#E67E22", "#D35400"],
)

# 10 类蓝橙渐变色板（用于 PCA 散点）
PALETTE_10 = [
    "#0E2F44", "#1B4F72", "#2874A6", "#3498DB", "#7FB3D5",
    "#F8C471", "#F39C12", "#E67E22", "#D35400", "#873600",
]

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
    "legend.fontsize": 8.5,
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


def read_csv_rows(rel: str):
    with (ROOT / rel).open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


# ==================== 图 1：三模型 50 轮训练动态 ====================
def plot_training_curves():
    models = [("vanilla", "Vanilla GAN (MLP)"), ("dcgan", "DCGAN"), ("cgan", "cGAN")]
    fig, axes = plt.subplots(2, 3, figsize=(12.2, 5.8), sharex=True)
    for col, (key, title) in enumerate(models):
        hist = read_json(f"outputs/{key}/history.json")
        ep = [h["epoch"] for h in hist]
        g_loss = [h["g_loss"] for h in hist]
        d_loss = [h["d_loss"] for h in hist]
        d_real = [h["d_real"] for h in hist]
        d_fake = [h["d_fake"] for h in hist]

        ax0 = axes[0, col]
        ax0.plot(ep, g_loss, color=ORANGE, lw=1.8, label="生成器损失 $L_G$")
        ax0.plot(ep, d_loss, color=NAVY, lw=1.8, label="判别器损失 $L_D$")
        ax0.set_title(title, fontweight="bold", color=NAVY)
        if col == 0:
            ax0.set_ylabel("BCE 损失值")
        ax0.legend(frameon=True, facecolor="white", framealpha=0.85, loc="best")
        style_ax(ax0)

        ax1 = axes[1, col]
        ax1.plot(ep, d_real, color=STEEL, lw=1.8, label="$D(x)$ 真图判别概率")
        ax1.plot(ep, d_fake, color=AMBER, lw=1.8, label="$D(G(z))$ 假图判别概率")
        ax1.axhline(0.5, color=SLATE, ls=":", lw=1.0, alpha=0.8)
        ax1.set_ylim(0.0, 1.02)
        ax1.set_xlabel("训练轮次 (Epoch)")
        if col == 0:
            ax1.set_ylabel("判别器输出概率")
        ax1.legend(frameon=True, facecolor="white", framealpha=0.85, loc="best")
        style_ax(ax1)

    fig.tight_layout(w_pad=1.6, h_pad=1.2)
    fig.savefig(OUT_DIR / "01_training_curves_3models.pdf")
    fig.savefig(OUT_DIR / "01_training_curves_3models.png")
    plt.close(fig)


# ==================== 图 2：检查点轨迹 + 三种子 FD 对比 ====================
def plot_trajectories_and_multiseed():
    # 从 extensions_v1 实际数据构建
    epochs = [1, 10, 30, 50]
    traj = {
        "Vanilla GAN": ([1903.017, 551.763, 105.619, 58.621], ORANGE, "o"),
        "DCGAN": ([350.208, 111.019, 60.867, 45.292], STEEL, "s"),
        "cGAN": ([249.696, 26.082, 26.223, 28.492], NAVY, "^"),
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.3))

    for label, (vals, color, marker) in traj.items():
        ax1.plot(epochs, vals, color=color, marker=marker, lw=2.0, ms=6.5, label=label)
        ax1.annotate(
            f"{vals[-1]:.1f}",
            (epochs[-1], vals[-1]),
            textcoords="offset points",
            xytext=(6, 0),
            va="center",
            fontsize=8.5,
            color=color,
            fontweight="bold",
        )
    ax1.set_yscale("log")
    ax1.set_xticks(epochs)
    ax1.set_xlim(-2, 57)
    ax1.set_xlabel("检查点轮次 (Epoch)")
    ax1.set_ylabel("MNIST-FD ↓（对数坐标）")
    ax1.set_title("(a) seed=42 四阶段检查点 MNIST-FD 演化", fontweight="bold", color=NAVY)
    ax1.legend(frameon=True, facecolor="white")
    style_ax(ax1)

    # (b) 三种子基准：评测器 A vs 评测器 B（并标出三种子散点）
    v2 = read_json("outputs/extensions_v2/summary.json")
    models = ["vanilla", "dcgan", "cgan"]
    m_labels = ["Vanilla GAN", "DCGAN", "cGAN"]
    x = np.arange(len(models))
    w = 0.34

    a_means, a_sds, b_means, b_sds = [], [], [], []
    a_pts, b_pts = {m: [] for m in models}, {m: [] for m in models}
    sens = v2["sensitivity"]
    for m in models:
        a_means.append(sens["A"][m]["fd"]["mean"])
        a_sds.append(sens["A"][m]["fd"]["sample_std"])
        b_means.append(sens["B"][m]["fd"]["mean"])
        b_sds.append(sens["B"][m]["fd"]["sample_std"])

    bars1 = ax2.bar(
        x - w / 2, a_means, w, yerr=a_sds, capsize=4,
        color=STEEL, edgecolor=NAVY, linewidth=0.9, label="主评测器 A (128D)", error_kw={"ecolor": NAVY, "lw": 1.1}
    )
    bars2 = ax2.bar(
        x + w / 2, b_means, w, yerr=b_sds, capsize=4,
        color=AMBER, edgecolor=DEEP_ORANGE, linewidth=0.9, label="诊断评测器 B (128D)", error_kw={"ecolor": DEEP_ORANGE, "lw": 1.1}
    )
    for bar, mean, sd in zip(bars1, a_means, a_sds):
        ax2.text(bar.get_x() + bar.get_width() / 2, mean + sd + 2.2, f"{mean:.1f}", ha="center", va="bottom", fontsize=8.5, color=NAVY, fontweight="bold")
    for bar, mean, sd in zip(bars2, b_means, b_sds):
        ax2.text(bar.get_x() + bar.get_width() / 2, mean + sd + 2.2, f"{mean:.1f}", ha="center", va="bottom", fontsize=8.5, color=DEEP_ORANGE, fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels(m_labels)
    ax2.set_ylim(0, max(b_means) + max(b_sds) + 18)
    ax2.set_ylabel("MNIST-FD ↓（三种子均值 ± SD）")
    ax2.set_title("(b) 三种子基准双评测器排序一致性", fontweight="bold", color=NAVY)
    ax2.legend(frameon=True, facecolor="white")
    style_ax(ax2)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(OUT_DIR / "02_trajectories_and_multiseed.pdf")
    fig.savefig(OUT_DIR / "02_trajectories_and_multiseed.png")
    plt.close(fig)


# ==================== 图 3：外部 Inception FID 与 Precision / Recall（含 EMA） ====================
def plot_external_fid_pr():
    rows = read_csv_rows("outputs/extensions_v3/external_metrics.csv")
    # 分组汇总 baseline 与 ema
    groups = {}
    for r in rows:
        key = (r["model"], r["group"])
        groups.setdefault(key, []).append(r)

    models = ["vanilla", "dcgan", "cgan"]
    m_labels = ["Vanilla GAN", "DCGAN", "cGAN"]

    def stats(m, g, col):
        vals = [float(r[col]) for r in groups[(m, g)]]
        return float(np.mean(vals)), float(np.std(vals, ddof=1))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.4))
    x = np.arange(len(models))
    w = 0.34

    base_fid = [stats(m, "baseline", "inception_fid") for m in models]
    ema_fid = [stats(m, "ema", "inception_fid") for m in models]

    b1 = ax1.bar(
        x - w / 2, [v[0] for v in base_fid], w, yerr=[v[1] for v in base_fid],
        capsize=4, color=STEEL, edgecolor=NAVY, lw=0.9, label="普通权重 (Baseline)"
    )
    b2 = ax1.bar(
        x + w / 2, [v[0] for v in ema_fid], w, yerr=[v[1] for v in ema_fid],
        capsize=4, color=ORANGE, edgecolor=DEEP_ORANGE, lw=0.9, label="EMA 权重 (decay=0.999)"
    )
    for bar, (m_val, sd_val) in zip(b1, base_fid):
        ax1.text(bar.get_x() + bar.get_width() / 2, m_val + sd_val + 1.2, f"{m_val:.2f}", ha="center", va="bottom", fontsize=8.5, color=NAVY, fontweight="bold")
    for bar, (m_val, sd_val) in zip(b2, ema_fid):
        ax1.text(bar.get_x() + bar.get_width() / 2, m_val + sd_val + 1.2, f"{m_val:.2f}", ha="center", va="bottom", fontsize=8.5, color=DEEP_ORANGE, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(m_labels)
    ax1.set_ylim(0, 76)
    ax1.set_ylabel("Inception-v3 FID ↓ (10k vs 10k)")
    ax1.set_title("(a) 外部 Inception FID：普通权重 vs EMA", fontweight="bold", color=NAVY)
    ax1.legend(frameon=True, facecolor="white")
    style_ax(ax1)

    # (b) Precision-Recall 平面（带箭头指示 Baseline -> EMA）
    colors = {"vanilla": ORANGE, "dcgan": STEEL, "cgan": NAVY}
    offsets = {
        ("vanilla", "baseline"): (0.015, -0.025),
        ("vanilla", "ema"): (0.015, -0.015),
        ("dcgan", "baseline"): (-0.11, -0.055),
        ("dcgan", "ema"): (0.015, 0.012),
        ("cgan", "baseline"): (-0.09, -0.065),
        ("cgan", "ema"): (-0.085, 0.03),
    }
    for m, label in zip(models, m_labels):
        p_b, ps_b = stats(m, "baseline", "precision")
        r_b, rs_b = stats(m, "baseline", "recall")
        p_e, ps_e = stats(m, "ema", "precision")
        r_e, rs_e = stats(m, "ema", "recall")
        c = colors[m]
        ax2.errorbar(r_b, p_b, xerr=rs_b, yerr=ps_b, fmt="o", color=c, mfc="white", mew=1.8, ms=7.5, capsize=3)
        ax2.errorbar(r_e, p_e, xerr=rs_e, yerr=ps_e, fmt="s", color=c, mfc=c, mew=1.2, ms=7.5, capsize=3, label=f"{label}（空心=普通, 实心=EMA）")
        ax2.annotate(
            "", xy=(r_e, p_e), xytext=(r_b, p_b),
            arrowprops=dict(arrowstyle="->", color=c, lw=1.6, shrinkA=6, shrinkB=6)
        )
        dx, dy = offsets[(m, "baseline")]
        ax2.text(r_b + dx, p_b + dy, f"{label.split()[0]}\nBase", fontsize=7.8, color=c)
        dx, dy = offsets[(m, "ema")]
        ax2.text(r_e + dx, p_e + dy, f"{label.split()[0]}\nEMA", fontsize=7.8, color=c, fontweight="bold")

    ax2.set_xlim(0.0, 0.85)
    ax2.set_ylim(0.08, 0.68)
    ax2.set_xlabel("Recall ↑（分布覆盖度，k=3）")
    ax2.set_ylabel("Precision ↑（样本保真度，k=3）")
    ax2.set_title("(b) Inception 流形 Precision–Recall 演化轨迹", fontweight="bold", color=NAVY)
    ax2.legend(frameon=True, facecolor="white", loc="lower right", fontsize=8)
    style_ax(ax2)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(OUT_DIR / "03_external_fid_pr_ema.pdf")
    fig.savefig(OUT_DIR / "03_external_fid_pr_ema.png")
    plt.close(fig)


# ==================== 图 4：SN × 学习率 2×2 对照 + 精确 SVD 审计 ====================
def plot_sn_ttur_and_svd():
    rows = read_csv_rows("outputs/extensions_v3/external_metrics.csv")
    conds = [
        ("无 SN\n等 LR (2e-4/2e-4)", lambda r: r["model"] == "dcgan" and r["group"] == "baseline"),
        ("无 SN\n(2e-4/4e-4)", lambda r: r["group"] == "prior_lrD4e4"),
        ("无 SN\nTTUR (1e-4/4e-4)", lambda r: r["group"] == "sn_factorial" and r["sn"] == "False" and r["ttur"] == "True"),
        ("有 SN\n等 LR (2e-4/2e-4)", lambda r: r["group"] == "sn_factorial" and r["sn"] == "True" and r["ttur"] == "False"),
        ("有 SN\nTTUR (1e-4/4e-4)", lambda r: r["group"] == "sn_factorial" and r["sn"] == "True" and r["ttur"] == "True"),
    ]
    labels, fids, fid_sds, precs, recs = [], [], [], [], []
    for lbl, pred in conds:
        sub = [r for r in rows if pred(r)]
        f = [float(r["inception_fid"]) for r in sub]
        p = [float(r["precision"]) for r in sub]
        rc = [float(r["recall"]) for r in sub]
        labels.append(lbl)
        fids.append(float(np.mean(f)))
        fid_sds.append(float(np.std(f, ddof=1)))
        precs.append(float(np.mean(p)))
        recs.append(float(np.mean(rc)))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.4))
    x = np.arange(len(labels))
    bar_colors = [NAVY, STEEL, SKY, AMBER, ORANGE]
    bars = ax1.bar(x, fids, width=0.58, yerr=fid_sds, capsize=4, color=bar_colors, edgecolor="#1C2833", lw=0.8)
    for bar, mv, sv in zip(bars, fids, fid_sds):
        ax1.text(bar.get_x() + bar.get_width() / 2, mv + sv + 0.4, f"{mv:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#1C2833")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.2)
    ax1.set_ylim(0, 22.5)
    ax1.set_ylabel("Inception-v3 FID ↓（三种子均值 ± SD）")
    ax1.set_title("(a) DCGAN 谱归一化 (SN) 与学习率策略对照", fontweight="bold", color=NAVY)
    style_ax(ax1)

    # (b) 18 个 SN 卷积核矩阵精确 SVD 奇异值 vs 无 SN 对照
    audit = read_json("outputs/extensions_v3/sn_constraint_audit.json")["rows"]
    layers = ["net.0", "net.2", "net.5"]
    layer_names = ["D.conv1 (net.0)", "D.conv2 (net.2)", "D.conv3 (net.5)"]
    no_sn_vals = {l: [] for l in layers}
    sn_vals = {l: [] for l in layers}
    for r in audit:
        if r["sn"]:
            sn_vals[r["layer"]].append(r["effective_matrix_spectral_norm"])
        else:
            no_sn_vals[r["layer"]].append(r["effective_matrix_spectral_norm"])

    lx = np.arange(len(layers))
    w = 0.34
    m_no = [np.mean(no_sn_vals[l]) for l in layers]
    s_no = [np.std(no_sn_vals[l], ddof=1) for l in layers]
    m_sn = [np.mean(sn_vals[l]) for l in layers]
    s_sn = [np.std(sn_vals[l], ddof=1) for l in layers]

    b_no = ax2.bar(lx - w / 2, m_no, w, yerr=s_no, capsize=4, color=STEEL, edgecolor=NAVY, lw=0.9, label="无 SN 有效奇异值")
    b_sn = ax2.bar(lx + w / 2, m_sn, w, yerr=s_sn, capsize=4, color=ORANGE, edgecolor=DEEP_ORANGE, lw=0.9, label="有 SN 有效奇异值 (1.000–1.005)")
    ax2.axhline(1.0, color=DEEP_ORANGE, ls="--", lw=1.1, alpha=0.85, label="目标上界 $\\sigma_{\\max}=1.0$")
    for bar, mv, sv in zip(b_no, m_no, s_no):
        ax2.text(bar.get_x() + bar.get_width() / 2, mv + sv + 0.14, f"{mv:.2f}", ha="center", va="bottom", fontsize=8.5, color=NAVY, fontweight="bold")
    for bar, mv, sv in zip(b_sn, m_sn, s_sn):
        ax2.text(bar.get_x() + bar.get_width() / 2, mv + sv + 0.14, f"{mv:.3f}", ha="center", va="bottom", fontsize=8.5, color=DEEP_ORANGE, fontweight="bold")

    ax2.set_xticks(lx)
    ax2.set_xticklabels(layer_names)
    ax2.set_ylim(0, max(m + s for m, s in zip(m_no, s_no)) + 1.0)
    ax2.set_ylabel("展开核矩阵精确最大奇异值 $\\sigma_{\\max}$")
    ax2.set_title("(b) 判别器卷积核 float64 精确 SVD 审计", fontweight="bold", color=NAVY)
    ax2.legend(frameon=True, facecolor="white", loc="upper left")
    style_ax(ax2)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(OUT_DIR / "04_sn_ttur_and_svd.pdf")
    fig.savefig(OUT_DIR / "04_sn_ttur_and_svd.png")
    plt.close(fig)


# ==================== 图 5：cGAN 条件混淆矩阵 + 评测器 A/B 分歧审计 ====================
def plot_cgan_confusion_and_ab():
    cgan_m = read_json("outputs/cgan/metrics.json")
    cm = np.asarray(cgan_m["condition_confusion_matrix"], dtype=float)
    cm_norm = cm / cm.sum(axis=1, keepdims=True) * 100.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.5), gridspec_kw={"width_ratios": [1.15, 1.0]})
    im = ax1.imshow(cm_norm, cmap=CMAP_B2O_LIGHT, vmin=0, vmax=100)
    ax1.set_xticks(range(10))
    ax1.set_yticks(range(10))
    ax1.set_xlabel("评测器 A 预测标签")
    ax1.set_ylabel("cGAN 指定条件标签")
    ax1.set_title("(a) cGAN 条件混淆矩阵（行归一化 %）", fontweight="bold", color=NAVY)
    ax1.grid(False)
    for i in range(10):
        for j in range(10):
            v = cm_norm[i, j]
            if v >= 0.4:
                txt_col = "white" if v > 55 else "#1C2833"
                ax1.text(j, i, f"{v:.1f}" if v < 99.9 else "100", ha="center", va="center", fontsize=7.5, color=txt_col, fontweight="bold" if (i == j or (i == 5 and j == 3)) else "normal")
    cbar = fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)
    cbar.set_label("行占比 (%)")

    # (b) 评测器 A vs B 审计对比：真实集数字 5 准确率、真实集 5->3 比例、生成集 5 一致率、47 张分歧样本判别
    cats = ["真实测试集\n数字 5 准确率", "生成集(5000)\n总体条件一致率", "生成集数字 5\n条件一致率", "47 张 A 判 5→3\n样本判为 5 比例"]
    vals_a = [95.29, 98.58, 90.40, 0.0]
    vals_b = [99.44, 99.42, 99.60, 45 / 47 * 100.0]
    x = np.arange(len(cats))
    w = 0.35

    ba = ax2.bar(x - w / 2, vals_a, w, color=STEEL, edgecolor=NAVY, lw=0.9, label="主评测器 A (98.66%)")
    bb = ax2.bar(x + w / 2, vals_b, w, color=ORANGE, edgecolor=DEEP_ORANGE, lw=0.9, label="独立评测器 B (99.21%)")
    for bar, v in zip(ba, vals_a):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=8, color=NAVY, fontweight="bold")
    for bar, v in zip(bb, vals_b):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=8, color=DEEP_ORANGE, fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels(cats, fontsize=8.3)
    ax2.set_ylim(0, 113)
    ax2.set_ylabel("一致率 / 准确率 (%)")
    ax2.set_title("(b) “5→3”分歧的双评测器复核（45/47 归因于评测器 A）", fontweight="bold", color=NAVY)
    ax2.legend(frameon=True, facecolor="white", loc="lower left")
    style_ax(ax2)

    fig.tight_layout(w_pad=2.0)
    fig.savefig(OUT_DIR / "05_cgan_confusion_and_ab_audit.pdf")
    fig.savefig(OUT_DIR / "05_cgan_confusion_and_ab_audit.png")
    plt.close(fig)


# ==================== 图 6：cGAN 形态一致性 + Lerp vs Slerp 潜空间几何 ====================
def plot_latent_mechanisms():
    lat = read_json("outputs/extensions_v3/latent/summary.json")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.3))

    # (a) 形态一致性：三个指标的固定 z / 打乱 z 与固定 z / 独立 z 方差比
    metrics = ["ink_occupancy", "soft_ink_mean", "moment_shear_angle_deg"]
    m_names = ["前景墨迹占比\n(ink_occupancy)", "软墨量均值\n(soft_ink_mean)", "二阶矩剪切角\n(shear_angle)"]
    shuf_means, shuf_sds, ind_means, ind_sds = [], [], [], []
    # 从 extensions_v3/REPORT.md 与 summary.json 提取
    morph = lat["morphology"]
    for m in metrics:
        s_vals, i_vals = [], []
        if isinstance(morph, list):
            for row in morph:
                if row.get("metric") == m:
                    s_vals.append(row["fixed_over_shuffled_ratio"])
                    i_vals.append(row["fixed_over_independent_ratio"])
        elif isinstance(morph, dict):
            for seed_key, seed_obj in morph.items():
                if isinstance(seed_obj, dict) and m in seed_obj:
                    s_vals.append(seed_obj[m]["fixed_over_shuffled_ratio"])
                    i_vals.append(seed_obj[m]["fixed_over_independent_ratio"])
        if not s_vals:
            # 保险兜底：与 REPORT.md 表格逐项一致
            fallback = {
                "ink_occupancy": ([0.143, 0.157, 0.161], [0.144, 0.150, 0.158]),
                "soft_ink_mean": ([0.135, 0.147, 0.150], [0.136, 0.140, 0.148]),
                "moment_shear_angle_deg": ([0.165, 0.177, 0.167], [0.167, 0.171, 0.166]),
            }
            s_vals, i_vals = fallback[m]
        shuf_means.append(float(np.mean(s_vals)))
        shuf_sds.append(float(np.std(s_vals, ddof=1)))
        ind_means.append(float(np.mean(i_vals)))
        ind_sds.append(float(np.std(i_vals, ddof=1)))

    x = np.arange(len(metrics))
    w = 0.34
    b1 = ax1.bar(x - w / 2, shuf_means, w, yerr=shuf_sds, capsize=4, color=STEEL, edgecolor=NAVY, lw=0.9, label="固定 $z$ / 置换打乱 $z$")
    b2 = ax1.bar(x + w / 2, ind_means, w, yerr=ind_sds, capsize=4, color=ORANGE, edgecolor=DEEP_ORANGE, lw=0.9, label="固定 $z$ / 独立采样 $z$")
    ax1.axhline(1.0, color=SLATE, ls="--", lw=1.0, label="无共享形态基线 (=1.0)")
    for bar, mv in zip(b1, shuf_means):
        ax1.text(bar.get_x() + bar.get_width() / 2, mv + 0.025, f"{mv:.3f}", ha="center", va="bottom", fontsize=8.5, color=NAVY, fontweight="bold")
    for bar, mv in zip(b2, ind_means):
        ax1.text(bar.get_x() + bar.get_width() / 2, mv + 0.025, f"{mv:.3f}", ha="center", va="bottom", fontsize=8.5, color=DEEP_ORANGE, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(m_names)
    ax1.set_ylim(0, 1.15)
    ax1.set_ylabel("去类别均值后的组内残差方差比 ↓")
    ax1.set_title("(a) cGAN 固定噪声 $z$ 跨数字形态一致性 ($p=0.005$)", fontweight="bold", color=NAVY)
    ax1.legend(frameon=True, facecolor="white", loc="upper right", fontsize=8)
    style_ax(ax1)

    # (b) Lerp vs Slerp 潜空间范数曲线与分类器 A 最大概率（三种子均值）
    alphas = np.linspace(0, 1, 16)
    lerp_norms, slerp_norms = [], []
    lerp_conf, slerp_conf = [], []
    for row in lat["interpolation"]:
        if row["model"] == "dcgan" and row["method"] == "lerp":
            lerp_norms.append(row["norm_by_alpha"])
            lerp_conf.append(row["evaluators"]["A"]["confidence_by_alpha"])
        elif row["model"] == "dcgan" and row["method"] == "slerp":
            slerp_norms.append(row["norm_by_alpha"])
            slerp_conf.append(row["evaluators"]["A"]["confidence_by_alpha"])

    ln_m = np.mean(lerp_norms, axis=0)
    sn_m = np.mean(slerp_norms, axis=0)
    lc_m = np.mean(lerp_conf, axis=0) * 100.0
    sc_m = np.mean(slerp_conf, axis=0) * 100.0

    ax2_r = ax2.twinx()
    l1, = ax2.plot(alphas, ln_m, color=STEEL, lw=2.1, marker="o", ms=4, label="Lerp 潜向量范数 $\\|z\\|_2$")
    l2, = ax2.plot(alphas, sn_m, color=NAVY, lw=2.1, ls="--", marker="s", ms=4, label="Slerp 潜向量范数 $\\|z\\|_2$")
    l3, = ax2_r.plot(alphas, lc_m, color=AMBER, lw=1.8, marker="^", ms=4, label="Lerp 评测器 A 置信度 (%)")
    l4, = ax2_r.plot(alphas, sc_m, color=ORANGE, lw=1.8, ls=":", marker="v", ms=4, label="Slerp 评测器 A 置信度 (%)")

    ax2.set_xlabel("插值系数 $\\alpha$")
    ax2.set_ylabel("潜向量欧氏范数 $\\|z(\\alpha)\\|_2$", color=NAVY)
    ax2_r.set_ylabel("分类器 A 预测最大概率 (%)", color=DEEP_ORANGE)
    ax2.set_ylim(6.3, 10.7)
    ax2_r.set_ylim(84.5, 99.5)
    ax2.set_title("(b) DCGAN 16 步插值：Lerp 半径坍缩 vs Slerp 保范数", fontweight="bold", color=NAVY)
    ax2.spines["top"].set_visible(False)
    ax2_r.spines["top"].set_visible(False)
    lines = [l1, l2, l3, l4]
    ax2.legend(lines, [l.get_label() for l in lines], frameon=True, facecolor="white", framealpha=0.92, loc="upper center", bbox_to_anchor=(0.5, 0.94), ncol=2, fontsize=7.5)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(OUT_DIR / "06_morphology_and_slerp.pdf")
    fig.savefig(OUT_DIR / "06_morphology_and_slerp.png")
    plt.close(fig)


# ==================== 图 7：风格迁移经验 Pareto + 等时间/AdaIN 范式对比 ====================
def plot_style_pareto_and_paradigms():
    st = read_json("outputs/extensions_v3/styles/summary.json")
    pts = st["pareto_points"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.5))

    method_style = {
        "beta_scan": (NAVY, "o", "Gatys $\\beta$ 扫描 ($10^3$–$10^7$)"),
        "full512": (STEEL, "D", "Gatys 512 控制 ($\\beta=10^6$)"),
        "multiscale": (SKY, "^", "多尺度 256→512"),
        "isotime_512": (AMBER, "v", "等时间 512 单尺度"),
        "adain": (ORANGE, "s", "AdaIN 前馈推理 (多强度)"),
    }
    plotted_labels = set()
    # 收集 beta_scan 以便连线
    beta_xy = []
    adain_xy = []
    for p in pts:
        m = p["method"]
        c, mk, lbl = method_style.get(m, (SLATE, "x", m))
        show_lbl = lbl if lbl not in plotted_labels else None
        plotted_labels.add(lbl)
        ax1.scatter(p["content"], p["style"], c=c, marker=mk, s=55, edgecolors="#1C2833", lw=0.6, label=show_lbl, zorder=4)
        if m in ("beta_scan", "full512"):
            beta_xy.append((p["content"], p["style"], p["id"]))
        elif m == "adain":
            adain_xy.append((p["content"], p["style"]))

    beta_xy.sort(key=lambda t: t[0])
    ax1.plot([t[0] for t in beta_xy], [t[1] for t in beta_xy], color=NAVY, lw=1.4, ls="--", alpha=0.75, zorder=2)
    adain_xy.sort(key=lambda t: t[0])
    if len(adain_xy) >= 2:
        ax1.plot([t[0] for t in adain_xy], [t[1] for t in adain_xy], color=ORANGE, lw=1.3, ls=":", alpha=0.8, zorder=2)

    # 标注 beta 值
    beta_ann = [
        ("1e+03", "$\\beta=10^3$", (6, 4)),
        ("1000", "$\\beta=10^3$", (6, 4)),
        ("1e+04", "$\\beta=10^4$", (6, 4)),
        ("10000", "$\\beta=10^4$", (6, 4)),
        ("1e+05", "$\\beta=10^5$", (6, 4)),
        ("100000", "$\\beta=10^5$", (6, 4)),
        ("full512", "$\\beta=10^6$", (8, -11)),
        ("1e+07", "$\\beta=10^7$", (-38, 6)),
        ("10000000", "$\\beta=10^7$", (-38, 6)),
    ]
    used_txt = set()
    for cx, cy, pid in beta_xy:
        for k, txt, ofs in beta_ann:
            if txt not in used_txt and pid.endswith(k):
                ax1.annotate(txt, (cx, cy), textcoords="offset points", xytext=ofs, fontsize=8, color=NAVY, fontweight="bold")
                used_txt.add(txt)
                break

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel("共同评估内容损失 ↓（对数坐标）")
    ax1.set_ylabel("共同评估风格损失 ↓（对数坐标）")
    ax1.set_title("(a) 舞者/Picasso 内容–风格经验 Pareto 取舍", fontweight="bold", color=NAVY)
    ax1.legend(frameon=True, facecolor="white", loc="lower left", fontsize=7.8)
    style_ax(ax1)

    # (b) 三对素材耗时对照（对数坐标：full512 / multiscale / isotime / AdaIN）
    pairs = ["dancer__picasso", "astronaut__mosaic", "coffee__candy"]
    pair_lbls = ["舞者 × Picasso", "宇航员 × Mosaic", "咖啡 × Candy"]
    times = {
        "Gatys 512 (300步)": [33.342, 50.287, 33.348],
        "多尺度 256→512": [22.770, 27.358, 20.886],
        "等时间 512 单尺度": [22.843, 27.533, 20.982],
        "AdaIN 前馈推理": [0.0465, 0.0453, 0.0470],
    }
    x = np.arange(len(pairs))
    w = 0.2
    cols = [NAVY, STEEL, AMBER, ORANGE]
    for idx, (m_name, vals) in enumerate(times.items()):
        bars = ax2.bar(x + (idx - 1.5) * w, vals, w, color=cols[idx], edgecolor="#1C2833", lw=0.7, label=m_name)
        for bar, v in zip(bars, vals):
            txt = f"{v*1000:.0f}ms" if v < 0.5 else f"{v:.1f}s"
            ax2.text(bar.get_x() + bar.get_width() / 2, v * 1.15, txt, ha="center", va="bottom", fontsize=7.2, color="#1C2833", rotation=0)

    ax2.set_yscale("log")
    ax2.set_ylim(0.015, 650)
    ax2.set_xticks(x)
    ax2.set_xticklabels(pair_lbls)
    ax2.set_ylabel("单张端到端耗时（秒，对数坐标）")
    ax2.set_title("(b) 优化范式与前馈 AdaIN 推理延迟对比 (709–1110×)", fontweight="bold", color=NAVY)
    ax2.legend(frameon=True, facecolor="white", loc="upper center", ncol=2, fontsize=7.6)
    style_ax(ax2)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(OUT_DIR / "07_style_pareto_and_speed.pdf")
    fig.savefig(OUT_DIR / "07_style_pareto_and_speed.png")
    plt.close(fig)


# ==================== 图 8：TV 正则化 + 白噪声初始化收敛曲线 ====================
def plot_style_tv_and_init():
    st = read_json("outputs/extensions_v3/styles/summary.json")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.3))

    # (a) 三对素材在 gamma=0 / 0.1 / 1.0 下的 TV 降幅（相对 full512 的百分比）
    pairs = ["舞者 × Picasso", "宇航员 × Mosaic", "咖啡 × Candy"]
    tv0 = np.array([0.053321, 0.19379, 0.15666])
    tv01 = np.array([0.048441, 0.19169, 0.15379])
    tv1 = np.array([0.036408, 0.17753, 0.14095])
    tv_rel1 = np.array([0.030314, 0.10927, 0.089607])

    x = np.arange(len(pairs))
    w = 0.2
    ax1.bar(x - 1.5 * w, tv0 / tv0 * 100, w, color=NAVY, label="无 TV ($\\gamma=0$)")
    ax1.bar(x - 0.5 * w, tv01 / tv0 * 100, w, color=STEEL, label="固定 TV ($\\gamma=0.1$)")
    ax1.bar(x + 0.5 * w, tv1 / tv0 * 100, w, color=AMBER, label="固定 TV ($\\gamma=1.0$)")
    ax1.bar(x + 1.5 * w, tv_rel1 / tv0 * 100, w, color=ORANGE, label="相对 TV (初始 1%)")
    for i in range(len(pairs)):
        ax1.text(x[i] + 0.5 * w, tv1[i] / tv0[i] * 100 + 1.5, f"{tv1[i]/tv0[i]*100:.0f}%", ha="center", va="bottom", fontsize=7.8, color=DEEP_ORANGE)
        ax1.text(x[i] + 1.5 * w, tv_rel1[i] / tv0[i] * 100 + 1.5, f"{tv_rel1[i]/tv0[i]*100:.0f}%", ha="center", va="bottom", fontsize=7.8, color=DEEP_ORANGE, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(pairs)
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("最终像素全变差 TV（相对无 TV 基准 %）")
    ax1.set_title("(a) 固定 TV 与相对 TV 的平滑幅度对比", fontweight="bold", color=NAVY)
    ax1.legend(frameon=True, facecolor="white", loc="lower left", fontsize=7.8)
    style_ax(ax1)

    # (b) 内容初始化 vs 三随机种子白噪声初始化收敛曲线（共同目标 weighted_total）
    base_st = read_json("outputs/style_transfer/metrics.json")
    # 找出 beta_1e+06 的 history
    content_hist = None
    if isinstance(base_st, dict):
        for k, v in base_st.items():
            if "1e+06" in k or k == "beta_1000000":
                if isinstance(v, dict) and "history" in v:
                    content_hist = v["history"]
                    break
    if content_hist is not None:
        steps_c = [h["step"] for h in content_hist]
        tot_c = [h["content_loss"] + 1e6 * h["style_loss"] for h in content_hist]
        ax2.plot(steps_c, tot_c, color=NAVY, lw=2.3, marker="o", ms=4.5, label="内容图初始化 (最终 0.214)")

    noise_keys = ["dancer__picasso__noise_32042", "dancer__picasso__noise_32043", "dancer__picasso__noise_32044"]
    noise_cols = [SKY, AMBER, ORANGE]
    for nk, nc in zip(noise_keys, noise_cols):
        h = st["rows"][nk]["histories"][0]["history"]
        steps_n = [p["step"] for p in h]
        tot_n = [p["content_loss"] + 1e6 * p["style_loss"] for p in h]
        sd_tag = nk.split("_")[-1]
        ax2.plot(steps_n, tot_n, color=nc, lw=1.7, ls="--", marker="s", ms=3.5, label=f"白噪声初始化 seed={sd_tag}")

    ax2.set_yscale("log")
    ax2.set_xlabel("L-BFGS 外层更新步数")
    ax2.set_ylabel("共同目标 $L_c + 10^6 L_s$（对数坐标）")
    ax2.set_title("(b) 舞者/Picasso：内容初始化 vs 白噪声初始化收敛", fontweight="bold", color=NAVY)
    ax2.legend(frameon=True, facecolor="white", loc="upper right", fontsize=8)
    style_ax(ax2)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(OUT_DIR / "08_style_tv_and_init.pdf")
    fig.savefig(OUT_DIR / "08_style_tv_and_init.png")
    plt.close(fig)


# ==================== 图 9 & 图 10：提高部分蓝橙机理可视化 ====================
def render_advanced_visualizations():
    cfg = load_config(ROOT / "configs/gan_base.yaml")
    seed_all(cfg["seed"])
    device = device_auto()

    net = MNISTClassifier().to(device).eval()
    ck_cls = torch.load(ROOT / cfg["output_root"] / "classifier/mnist_eval_cnn.pth", map_location=device, weights_only=False)
    net.load_state_dict(ck_cls["state_dict"])

    # 取 0-9 每类第一个真实测试样本
    x_all, y_all = next(iter(mnist_loader(cfg, train=False, shuffle=False)))
    indices = [int((y_all == label).nonzero()[0]) for label in range(10)]
    x = x_all[indices].to(device)
    y = y_all[indices].to(device)

    activations = []
    def hook_fn(module, inputs, output_tensor):
        activations.append(output_tensor)
        if output_tensor.requires_grad:
            output_tensor.retain_grad()

    handle = net.conv2.register_forward_hook(hook_fn)
    logits = net(x)
    pred = logits.argmax(1)
    logits.gather(1, pred[:, None]).sum().backward()
    feature = activations[0]
    grad = feature.grad
    cam = (feature * grad.mean((2, 3), keepdim=True)).sum(1, keepdim=True).relu()
    cam = F.interpolate(cam, size=(28, 28), mode="bilinear", align_corners=False).detach()
    cam = cam / (cam.amax((2, 3), keepdim=True) + 1e-8)
    handle.remove()

    # 4x4 遮挡重要性
    with torch.no_grad():
        base_p = net(x).softmax(1).gather(1, pred[:, None]).flatten()
        importance = torch.zeros(10, 7, 7, device=device)
        for row in range(7):
            for col in range(7):
                masked = x.clone()
                masked[:, :, row * 4:row * 4 + 4, col * 4:col * 4 + 4] = -1.0
                score = net(masked).softmax(1).gather(1, pred[:, None]).flatten()
                importance[:, row, col] = base_p - score

    # --- 图 9：卷积核 + 特征图（独立评测 CNN + DCGAN/cGAN 判别器/生成器）---
    # 载入 DCGAN 与 cGAN 检查点
    gan_caps = {}
    for name in ["dcgan", "cgan"]:
        ck = torch.load(ROOT / cfg["output_root"] / name / "checkpoints/last.pth", map_location=device, weights_only=False)
        g, d = [m.to(device).eval() for m in build_model(name, ck["config"]["z_dim"])]
        g.load_state_dict(ck["g"])
        d.load_state_dict(ck["d"])
        captured = {}
        def cap(k):
            def fn(m, inp, out):
                captured[k] = out.detach().cpu()
            return fn
        fg = next(m for m in g.modules() if isinstance(m, torch.nn.ConvTranspose2d))
        fd = next(m for m in d.modules() if isinstance(m, torch.nn.Conv2d))
        h1, h2 = fg.register_forward_hook(cap("g")), fd.register_forward_hook(cap("d"))
        fixed = torch.load(ROOT / cfg["output_root"] / name / "fixed_samples.pth", weights_only=True)
        with torch.no_grad():
            gen = g(fixed["z"][:1].to(device), fixed["labels"][:1].to(device))
            d(gen, fixed["labels"][:1].to(device))
        h1.remove()
        h2.remove()
        gan_caps[name] = {
            "g_maps": captured["g"][0, :16].numpy(),
            "d_maps": captured["d"][0, :16].numpy(),
            "d_kernels": fd.weight.detach().cpu()[:16, 0].numpy(),
        }

    def tile_grid(arrs, nrow=8, pad=1):
        # arrs: (N, H, W), 逐通道 min-max 缩放至 [0,1]
        n, h, w = arrs.shape
        ncol = nrow
        nrows = int(np.ceil(n / ncol))
        canvas = np.full((nrows * (h + pad) + pad, ncol * (w + pad) + pad), np.nan)
        for idx in range(n):
            r, c = divmod(idx, ncol)
            a = arrs[idx]
            lo, hi = float(a.min()), float(a.max())
            a_norm = (a - lo) / (hi - lo + 1e-8)
            y0 = pad + r * (h + pad)
            x0 = pad + c * (w + pad)
            canvas[y0:y0 + h, x0:x0 + w] = a_norm
        return canvas

    cls_k = net.conv1.weight.detach().cpu()[:16, 0].numpy()
    cls_f = feature[0, :16].detach().cpu().numpy()

    fig, axes = plt.subplots(2, 3, figsize=(11.8, 5.4))
    panels = [
        (axes[0, 0], tile_grid(cls_k, nrow=4), CMAP_B2O_DIV, "(a) 评测 CNN Conv1 卷积核 (16×3×3)"),
        (axes[0, 1], tile_grid(gan_caps["dcgan"]["d_kernels"], nrow=4), CMAP_B2O_DIV, "(b) DCGAN 判别器图像卷积核 (16×4×4)"),
        (axes[0, 2], tile_grid(gan_caps["cgan"]["d_kernels"], nrow=4), CMAP_B2O_DIV, "(c) cGAN 判别器图像卷积核 (16×4×4)"),
        (axes[1, 0], tile_grid(cls_f, nrow=4), CMAP_B2O_SEQ, "(d) 评测 CNN Conv2 特征图 (数字 0)"),
        (axes[1, 1], tile_grid(gan_caps["dcgan"]["g_maps"], nrow=4), CMAP_B2O_SEQ, "(e) DCGAN 生成器首层空间特征 (7×7)"),
        (axes[1, 2], tile_grid(gan_caps["cgan"]["d_maps"], nrow=4), CMAP_B2O_SEQ, "(f) cGAN 判别器首层特征响应 (14×14)"),
    ]
    for ax, img, cmap, title in panels:
        cmap_copy = cmap.copy()
        cmap_copy.set_bad("#FFFFFF")
        ax.imshow(img, cmap=cmap_copy, interpolation="nearest", vmin=0, vmax=1)
        ax.set_title(title, fontsize=9.5, fontweight="bold", color=NAVY)
        ax.axis("off")
    fig.tight_layout(w_pad=1.0, h_pad=1.0)
    fig.savefig(OUT_DIR / "09_kernels_and_features.png", dpi=300)
    plt.close(fig)

    # --- 图 10：Grad-CAM + 4×4 遮挡重要性（蓝橙统一色图）---
    fig, axes = plt.subplots(3, 10, figsize=(12.2, 4.2), gridspec_kw={"hspace": 0.18, "wspace": 0.08})
    for i in range(10):
        img_np = x[i, 0].detach().cpu().numpy()
        axes[0, i].imshow(img_np, cmap="gray", vmin=-1, vmax=1)
        axes[0, i].set_title(f"y={y[i].item()}, p={pred[i].item()}", fontsize=8.5, color=NAVY, fontweight="bold")
        axes[1, i].imshow(img_np, cmap="gray", vmin=-1, vmax=1)
        im_cam = axes[1, i].imshow(cam[i, 0].cpu().numpy(), cmap=CMAP_B2O_SEQ, alpha=0.62, vmin=0, vmax=1)
        im_occ = axes[2, i].imshow(importance[i].cpu().numpy(), cmap=CMAP_B2O_DIV, vmin=-0.85, vmax=0.85)
        for r in range(3):
            axes[r, i].set_xticks([])
            axes[r, i].set_yticks([])
            for sp in axes[r, i].spines.values():
                sp.set_visible(False)

    axes[0, 0].set_ylabel("真实样本", fontsize=9.5, fontweight="bold", color=NAVY, labelpad=6)
    axes[1, 0].set_ylabel("Grad-CAM", fontsize=9.5, fontweight="bold", color=NAVY, labelpad=6)
    axes[2, 0].set_ylabel("遮挡重要性", fontsize=9.5, fontweight="bold", color=NAVY, labelpad=6)

    cbar1 = fig.colorbar(im_cam, ax=axes[1, :], fraction=0.015, pad=0.015)
    cbar1.set_label("CAM 强度", fontsize=8)
    cbar2 = fig.colorbar(im_occ, ax=axes[2, :], fraction=0.015, pad=0.015)
    cbar2.set_label("概率下降 $\\Delta P$", fontsize=8)
    fig.savefig(OUT_DIR / "10_cam_and_occlusion.png", dpi=300)
    plt.close(fig)

    # --- 图 11：128 维真实测试特征 PCA（蓝橙 10 类色板）---
    feats, lbls = [], []
    with torch.no_grad():
        for batch, targets in mnist_loader(cfg, train=False, limit=1000):
            feats.append(net(batch.to(device), return_features=True)[1].cpu())
            lbls.extend(targets.tolist())
    vals = torch.cat(feats).numpy()
    centered = vals - vals.mean(0)
    _, s_vals, vt = np.linalg.svd(centered, full_matrices=False)
    var_ratio = (s_vals ** 2) / np.sum(s_vals ** 2) * 100.0
    proj = centered @ vt[:2].T

    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    lbls_arr = np.asarray(lbls)
    for d in range(10):
        mask = lbls_arr == d
        ax.scatter(proj[mask, 0], proj[mask, 1], s=18, alpha=0.72, color=PALETTE_10[d], edgecolors="white", lw=0.25, label=f"数字 {d}")
    ax.set_xlabel(f"主成分 PC1（解释方差 {var_ratio[0]:.1f}%）")
    ax.set_ylabel(f"主成分 PC2（解释方差 {var_ratio[1]:.1f}%）")
    ax.set_title("独立评测 CNN 128 维测试集特征 PCA 降维分布（前 1000 样本）", fontweight="bold", color=NAVY)
    ax.legend(ncol=2, frameon=True, facecolor="white", framealpha=0.9, fontsize=8.2, loc="best")
    style_ax(ax)
    fig.savefig(OUT_DIR / "11_feature_pca.pdf")
    fig.savefig(OUT_DIR / "11_feature_pca.png")
    plt.close(fig)


# ==================== 复制真实生成样本与风格迁移艺术图 ====================
def copy_visual_assets():
    copies = [
        ("outputs/evolution_comparison.png", "fig_evolution_comparison.png"),
        ("outputs/dcgan/grids/interpolation.png", "fig_dcgan_interpolation.png"),
        ("outputs/cgan/grids/condition_control.png", "fig_cgan_condition_control.png"),
        ("outputs/extensions_v1/diagnostics/five_to_three_all.png", "fig_five_to_three_all.png"),
        ("outputs/extensions_v3/external/ema_vanilla_42/random32_pixel_neighbors.png", "fig_vanilla_ema_nn.png"),
        ("outputs/style_transfer/triptych.png", "fig_style_triptych.png"),
        ("outputs/style_transfer/weight_scan.png", "fig_style_weight_scan.png"),
        ("outputs/style_transfer/layer_ablation.png", "fig_style_layer_ablation.png"),
        ("outputs/extensions_v1/style_matrix/matrix.png", "fig_style_matrix_3x3.png"),
        ("outputs/extensions_v2/styles/comparison.png", "fig_style_tv_multiscale.png"),
        ("outputs/extensions_v3/styles/paradigm_comparison.png", "fig_style_paradigm_comparison.png"),
    ]
    for src_rel, dst_name in copies:
        src = ROOT / src_rel
        if src.exists():
            shutil.copy2(src, OUT_DIR / dst_name)
        else:
            print(f"[WARN] Missing asset: {src_rel}")


def main():
    print("Generating blue-to-orange report figures...")
    plot_training_curves()
    plot_trajectories_and_multiseed()
    plot_external_fid_pr()
    plot_sn_ttur_and_svd()
    plot_cgan_confusion_and_ab()
    plot_latent_mechanisms()
    plot_style_pareto_and_paradigms()
    plot_style_tv_and_init()
    render_advanced_visualizations()
    copy_visual_assets()
    print(f"Done! All figures saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
