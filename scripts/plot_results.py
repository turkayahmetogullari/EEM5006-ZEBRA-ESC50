#!/usr/bin/env python3
"""
ZEBRA (Interspeech 2026) - 300 DPI Türkçe Akademik Grafik Üretici
-----------------------------------------------------------------
`results/metrics_summary.json`, `results/training_history.json` ve
`results/predictions_summary.npz` içindeki GERÇEK deney çıktılarından
IEEE raporu ve 45 dakikalık sunum için yüksek çözünürlüklü (300 DPI)
Türkçe grafikler üretir ve `results/figures/` klasörüne kaydeder.

Kullanım:
  python scripts/plot_results.py --results_dir results --dataset_root data
"""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import confusion_matrix
import soundfile as sf
import librosa
import librosa.display


METHOD_LABELS = {
    "zeroshot": "Zero-Shot\n(PENGI)",
    "zeroshot_zebra": "Zero-Shot +\nZEBRA Bayrağı*",
    "coop": "Few-Shot CoOp\n(ZEBRA Kapalı)",
    "coop_zebra": "Few-Shot CoOp\n+ ZEBRA",
    "coop_zs_only": "CoOp +\nYalnızca ZS Füzyon",
    "coop_ent_only": "CoOp +\nYalnızca Entropi",
    "cocoop": "Few-Shot CoCoOp\n(ZEBRA Kapalı)",
    "cocoop_zebra": "Few-Shot CoCoOp\n+ ZEBRA",
}

METHOD_SHORT = {
    "zeroshot": "Zero-Shot (PENGI)",
    "zeroshot_zebra": "Zero-Shot + ZEBRA*",
    "coop": "CoOp (Baseline)",
    "coop_zebra": "CoOp + ZEBRA",
    "coop_zs_only": "CoOp + ZS Füzyon",
    "coop_ent_only": "CoOp + Entropi",
    "cocoop": "CoCoOp (Baseline)",
    "cocoop_zebra": "CoCoOp + ZEBRA",
}

METHOD_COLORS = {
    "zeroshot": "#64748B",
    "zeroshot_zebra": "#94A3B8",
    "coop": "#D97706",
    "coop_zebra": "#0D9488",
    "coop_zs_only": "#2563EB",
    "coop_ent_only": "#7C3AED",
    "cocoop": "#DC2626",
    "cocoop_zebra": "#059669",
}


def setup_matplotlib_style():
    """Türkçe karakter destekli, temiz yayın standardı Matplotlib teması."""
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.unicode_minus": False,
        "figure.facecolor": "white",
        "axes.facecolor": "#FAFBFC",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "grid.color": "#E2E8F0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.7,
        "axes.titlesize": 12.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9.2,
        "ytick.labelsize": 9.2,
        "legend.fontsize": 9.0,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.facecolor": "white",
    })


def _annotate_bars(ax, bars, fmt="{:.1f}%", fontsize=8.0, offset=1.0, rotation=0):
    for bar in bars:
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + offset,
            fmt.format(h),
            ha="center",
            va="bottom",
            fontsize=fontsize,
            fontweight="bold",
            color="#1E293B",
            rotation=rotation,
        )


def plot_overall_comparison(metrics: dict, out_dir: Path):
    """1) Yöntemler arası genel karşılaştırma (Accuracy & Macro F1 - Base/Novel/All)."""
    methods_dict = metrics["methods"]
    ordered_keys = [k for k in METHOD_LABELS.keys() if k in methods_dict]
    x = np.arange(len(ordered_keys))
    width = 0.26

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.8), sharey=True)
    split_specs = [
        ("base", "Temel Sınıflar (Base, 25 sınıf)", "#2563EB"),
        ("novel", "Yeni Sınıflar (Novel, 25 sınıf)", "#0D9488"),
        ("all", "Tüm Sınıflar (All, 50 sınıf)", "#475569"),
    ]

    for ax, metric_key, title_str, ylabel_str in [
        (axes[0], "accuracy", "(a) Doğruluk (Accuracy) Karşılaştırması", "Doğruluk (%)"),
        (axes[1], "f1_score", "(b) Makro F1-Skoru Karşılaştırması", "Makro F1-Skoru (%)"),
    ]:
        for idx, (split_key, split_label, color) in enumerate(split_specs):
            vals = [methods_dict[m][split_key][metric_key] * 100.0 for m in ordered_keys]
            bars = ax.bar(
                x + (idx - 1) * width,
                vals,
                width=width,
                label=split_label,
                color=color,
                edgecolor="white",
                linewidth=0.7,
                zorder=3,
            )
            _annotate_bars(ax, bars, fmt="{:.1f}", fontsize=7.5, offset=0.8)

        ax.set_xticks(x)
        ax.set_xticklabels([METHOD_LABELS[k] for k in ordered_keys], fontsize=8.8)
        ax.set_ylim(0, 108)
        ax.set_ylabel(ylabel_str)
        ax.set_title(title_str, pad=10)
        ax.grid(axis="y", zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92)

    fig.suptitle(
        "ESC-50 Veri Seti: Yöntemler Arası Genel Sınıflandırma Performansı (Gerçek Deney Çıktıları)",
        fontsize=13.5,
        fontweight="bold",
        y=1.02,
    )
    if "zeroshot_zebra" in ordered_keys:
        fig.text(
            0.5, -0.04,
            "*Not: Saf Zero-Shot yönteminde öğrenilebilir istem (f_pr) bulunmadığından --use_zebra yalnızca kayıp fonksiyonunu (L_ce - 0.05·L_ent) etkiler; tahminler aynıdır.",
            ha="center", fontsize=8.4, color="#475569", style="italic",
        )
    out_path = out_dir / "01_yontemler_genel_karsilastirma.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_base_novel_hm(metrics: dict, out_dir: Path):
    """2) Base vs Novel vs Harmonik Ortalama (HM) karşılaştırma grafiği."""
    summary_rows = metrics["summary_table"]
    # Zero-shot+ZEBRA aynı accuracy verdiği için sade karşılaştırmada opsiyonel tut; tüm ana yöntemleri çiz
    rows = [r for r in summary_rows if r["method"] != "zeroshot_zebra"]
    if not rows:
        rows = summary_rows

    x = np.arange(len(rows))
    width = 0.25

    base_vals = [r["base_acc"] * 100.0 for r in rows]
    novel_vals = [r["novel_acc"] * 100.0 for r in rows]
    hm_vals = [r["harmonic_mean_acc"] * 100.0 for r in rows]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(15.0, 5.6), gridspec_kw={"width_ratios": [1.55, 1.0]}
    )

    b1 = ax1.bar(x - width, base_vals, width, label="Base Doğruluk (%)", color="#1D4ED8", edgecolor="white", zorder=3)
    b2 = ax1.bar(x, novel_vals, width, label="Novel Doğruluk (%)", color="#0F766E", edgecolor="white", zorder=3)
    b3 = ax1.bar(x + width, hm_vals, width, label="Harmonik Ortalama (HM %)", color="#7C3AED", edgecolor="white", zorder=3)

    _annotate_bars(ax1, b1, fmt="{:.1f}", fontsize=8.0, offset=0.9)
    _annotate_bars(ax1, b2, fmt="{:.1f}", fontsize=8.0, offset=0.9)
    _annotate_bars(ax1, b3, fmt="{:.1f}", fontsize=8.0, offset=0.9)

    if "zeroshot" in metrics["methods"]:
        zs_base = metrics["methods"]["zeroshot"]["base"]["accuracy"] * 100.0
        zs_novel = metrics["methods"]["zeroshot"]["novel"]["accuracy"] * 100.0
        ax1.axhline(zs_base, color="#1D4ED8", linestyle=":", linewidth=1.3, alpha=0.75, label=f"Zero-Shot Base ({zs_base:.1f}%)")
        ax1.axhline(zs_novel, color="#0F766E", linestyle="--", linewidth=1.3, alpha=0.75, label=f"Zero-Shot Novel ({zs_novel:.1f}%)")

    ax1.set_xticks(x)
    ax1.set_xticklabels([METHOD_LABELS.get(r["method"], r["method"]) for r in rows], fontsize=9.0)
    ax1.set_ylim(0, 110)
    ax1.set_ylabel("Doğruluk / Harmonik Ortalama (%)")
    ax1.set_title("(a) Base, Novel ve Harmonik Ortalama (HM)", pad=10)
    ax1.grid(axis="y", zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper left", ncol=2, fontsize=8.0, frameon=True, facecolor="white")

    # Sağ panel: Base-Novel Genelleme Açığı (Base - Novel, puan)
    gaps = [r["base_novel_gap_acc"] * 100.0 for r in rows]
    colors_gap = [METHOD_COLORS.get(r["method"], "#475569") for r in rows]
    bars_gap = ax2.bar(x, gaps, width=0.55, color=colors_gap, edgecolor="white", zorder=3)
    ax2.axhline(0.0, color="#334155", linewidth=1.0, zorder=2)
    for bar, g in zip(bars_gap, gaps):
        va = "bottom" if g >= 0 else "top"
        dy = 1.0 if g >= 0 else -1.0
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            g + dy,
            f"{g:+.1f} p",
            ha="center",
            va=va,
            fontsize=8.6,
            fontweight="bold",
            color="#1E293B",
        )
    ymin = min(min(gaps) - 10, -15)
    ymax = max(max(gaps) + 10, 45)
    ax2.set_ylim(ymin, ymax)
    ax2.set_xticks(x)
    ax2.set_xticklabels([METHOD_LABELS.get(r["method"], r["method"]) for r in rows], fontsize=8.5)
    ax2.set_ylabel("Base − Novel Farkı (yüzde puan)")
    ax2.set_title("(b) Base–Novel Genelleme Açığı (Δ)", pad=10)
    ax2.grid(axis="y", zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle(
        "ESC-50 Base-to-Novel Genelleme Dengesi: HM = 2·Base·Novel / (Base + Novel)",
        fontsize=13.5,
        fontweight="bold",
        y=1.02,
    )
    out_path = out_dir / "02_base_novel_harmonik_ortalama.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_loss_confidence_entropy(metrics: dict, preds_npz, out_dir: Path):
    """3) Ortalama Kayıp (Average Loss), Model Güven (Confidence) ve Entropi Dağılımı."""
    methods_dict = metrics["methods"]
    ordered_keys = [k for k in METHOD_LABELS.keys() if k in methods_dict]

    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.4))

    # (a) Ortalama Kayıp (Average Loss - repo compute_loss)
    ax = axes[0]
    x = np.arange(len(ordered_keys))
    w = 0.27
    for idx, (sp, lbl, col) in enumerate([
        ("base", "Base Kayıp", "#2563EB"),
        ("novel", "Novel Kayıp", "#0D9488"),
        ("all", "All Kayıp", "#475569"),
    ]):
        vals = [methods_dict[m][sp]["avg_loss"] for m in ordered_keys]
        bars = ax.bar(x + (idx - 1) * w, vals, w, label=lbl, color=col, edgecolor="white", zorder=3)
        _annotate_bars(ax, bars, fmt="{:.2f}", fontsize=7.0, offset=0.03)
    ax.set_xticks(x)
    ax.set_xticklabels([METHOD_LABELS[k] for k in ordered_keys], fontsize=7.6)
    ax.set_ylabel("Ortalama Kayıp (Average Loss)")
    ax.set_title("(a) Test Ortalama Kayıp Değerleri", pad=10)
    ymax_loss = max(methods_dict[m][sp]["avg_loss"] for m in ordered_keys for sp in ("base", "novel", "all"))
    ax.set_ylim(0, ymax_loss * 1.22)
    ax.grid(axis="y", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="white")

    # (b) Maksimum Softmax Güven (Max Confidence) Dağılımı - NOVEL
    ax = axes[1]
    bins_conf = np.linspace(0.0, 1.0, 16)
    focus_methods = [m for m in ["zeroshot", "coop", "coop_zebra", "cocoop", "cocoop_zebra"] if f"{m}__novel__conf" in preds_npz]
    for m in focus_methods:
        conf = preds_npz[f"{m}__novel__conf"]
        ece = methods_dict[m]["novel"]["ece"]
        ax.hist(
            conf,
            bins=bins_conf,
            alpha=0.42,
            label=f"{METHOD_SHORT[m]}\n(ort={conf.mean():.2f}, ECE={ece:.3f})",
            color=METHOD_COLORS[m],
            edgecolor=METHOD_COLORS[m],
            linewidth=1.2,
            zorder=3,
        )
    ax.set_xlabel("Maksimum Softmax Olasılığı (Güven)")
    ax.set_ylabel("Örnek Sayısı (Novel Test, N=200)")
    ax.set_title("(b) Novel Sınıflarda Model Güven Dağılımı", pad=10)
    ax.grid(axis="y", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", fontsize=7.8, frameon=True, facecolor="white")

    # (c) Shannon Entropi Dağılımı (Base & Novel Boxplot)
    ax = axes[2]
    box_data = []
    box_labels = []
    box_colors = []
    for sp, sp_tr in [("base", "Base"), ("novel", "Novel")]:
        for m in [k for k in ["zeroshot", "coop", "coop_zebra"] if f"{k}__{sp}__entropy" in preds_npz]:
            box_data.append(preds_npz[f"{m}__{sp}__entropy"])
            short = "ZS" if m == "zeroshot" else ("CoOp" if m == "coop" else "CoOp+Z")
            box_labels.append(f"{short}\n({sp_tr})")
            box_colors.append(METHOD_COLORS[m])

    bp = ax.boxplot(
        box_data,
        patch_artist=True,
        showmeans=True,
        meanprops={"marker": "D", "markerfacecolor": "white", "markeredgecolor": "#0F172A", "markersize": 5},
        medianprops={"color": "#0F172A", "linewidth": 1.4},
        flierprops={"marker": "o", "markersize": 2.5, "alpha": 0.45},
    )
    for patch, col in zip(bp["boxes"], box_colors):
        patch.set_facecolor(col)
        patch.set_alpha(0.68)
    ax.set_xticks(np.arange(1, len(box_labels) + 1))
    ax.set_xticklabels(box_labels, fontsize=8.2)
    ax.axhline(np.log(25), color="#94A3B8", linestyle=":", linewidth=1.1, label=f"Maks. Entropi ln(25)={np.log(25):.2f}")
    ax.set_ylabel("Shannon Entropisi H(p) [nat]")
    ax.set_title("(c) Tahmin Entropisi Dağılımı (Aşırı Güven Analizi)", pad=10)
    ax.grid(axis="y", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", fontsize=7.8, frameon=True, facecolor="white")

    fig.suptitle(
        "Kayıp (Loss), Güven (Confidence), Kalibrasyon (ECE) ve Entropi Analizi",
        fontsize=13.5,
        fontweight="bold",
        y=1.02,
    )
    out_path = out_dir / "03_kayip_ve_guven_entropi_dagilimi.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _draw_single_cm(ax, cm: np.ndarray, classnames: list, title: str, cmap):
    vmax = max(int(cm.max()), 1)
    im = ax.imshow(cm, interpolation="nearest", cmap=cmap, vmin=0, vmax=vmax)
    n = len(classnames)
    ax.set_xticks(np.arange(n))
    ax.set_yticks(np.arange(n))
    ax.set_xticklabels(classnames, rotation=50, ha="right", fontsize=7.2)
    ax.set_yticklabels(classnames, fontsize=7.2)
    ax.set_xlabel("Tahmin Edilen Sınıf", fontsize=9.8)
    ax.set_ylabel("Gerçek Sınıf", fontsize=9.8)
    ax.set_title(title, fontsize=11.0, fontweight="bold", pad=8)

    thresh = vmax * 0.55
    for i in range(n):
        for j in range(n):
            v = int(cm[i, j])
            if v > 0:
                ax.text(
                    j, i, str(v),
                    ha="center", va="center",
                    fontsize=6.5,
                    fontweight="bold" if i == j else "normal",
                    color="white" if v >= thresh else "#0F172A",
                )
    return im


def plot_confusion_matrices(metrics: dict, preds_npz, split_info: dict, out_dir: Path):
    """4a & 4b) Base ve Novel sınıfları için yan yana Karmaşıklık Matrisleri."""
    saved = []
    cmap_blue = LinearSegmentedColormap.from_list("zebra_blue", ["#F8FAFC", "#BFDBFE", "#2563EB", "#1E3A8A"])
    cmap_teal = LinearSegmentedColormap.from_list("zebra_teal", ["#F8FAFC", "#99F6E4", "#0D9488", "#115E59"])

    # 4a) BASE: Zero-Shot vs CoOp + ZEBRA
    base_cls = sorted(split_info["base"])
    left_m = "zeroshot"
    right_m = "coop_zebra" if "coop_zebra__base__true" in preds_npz else "coop"
    if f"{left_m}__base__true" in preds_npz and f"{right_m}__base__true" in preds_npz:
        fig, axes = plt.subplots(1, 2, figsize=(19.5, 8.6))
        cm_l = confusion_matrix(preds_npz[f"{left_m}__base__true"], preds_npz[f"{left_m}__base__pred"], labels=list(range(len(base_cls))))
        cm_r = confusion_matrix(preds_npz[f"{right_m}__base__true"], preds_npz[f"{right_m}__base__pred"], labels=list(range(len(base_cls))))
        acc_l = metrics["methods"][left_m]["base"]["accuracy"] * 100.0
        acc_r = metrics["methods"][right_m]["base"]["accuracy"] * 100.0
        _draw_single_cm(axes[0], cm_l, base_cls, f"{METHOD_SHORT[left_m]} — Base (Doğruluk: %{acc_l:.2f})", cmap_blue)
        im = _draw_single_cm(axes[1], cm_r, base_cls, f"{METHOD_SHORT[right_m]} — Base (Doğruluk: %{acc_r:.2f})", cmap_teal)
        cbar = fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.018, pad=0.015)
        cbar.set_label("Örnek Sayısı (Her sınıfta 8 test kaydı)", fontsize=9.5)
        fig.suptitle("ESC-50 Base (Temel) Sınıfları Karmaşıklık Matrisi (Confusion Matrix)", fontsize=14.0, fontweight="bold", y=1.01)
        p = out_dir / "04a_confusion_matrix_base.png"
        fig.savefig(p)
        plt.close(fig)
        saved.append(p)

    # 4b) NOVEL: CoOp (ZEBRA Kapalı) vs CoOp + ZEBRA (ZEBRA Açık)
    novel_cls = sorted(split_info["novel"])
    left_n = "coop" if "coop__novel__true" in preds_npz else "zeroshot"
    right_n = "coop_zebra" if "coop_zebra__novel__true" in preds_npz else "zeroshot"
    if f"{left_n}__novel__true" in preds_npz and f"{right_n}__novel__true" in preds_npz:
        fig, axes = plt.subplots(1, 2, figsize=(19.5, 8.6))
        cm_l = confusion_matrix(preds_npz[f"{left_n}__novel__true"], preds_npz[f"{left_n}__novel__pred"], labels=list(range(len(novel_cls))))
        cm_r = confusion_matrix(preds_npz[f"{right_n}__novel__true"], preds_npz[f"{right_n}__novel__pred"], labels=list(range(len(novel_cls))))
        acc_l = metrics["methods"][left_n]["novel"]["accuracy"] * 100.0
        acc_r = metrics["methods"][right_n]["novel"]["accuracy"] * 100.0
        _draw_single_cm(axes[0], cm_l, novel_cls, f"{METHOD_SHORT[left_n]} — Novel (Doğruluk: %{acc_l:.2f})", cmap_blue)
        im = _draw_single_cm(axes[1], cm_r, novel_cls, f"{METHOD_SHORT[right_n]} — Novel (Doğruluk: %{acc_r:.2f})", cmap_teal)
        cbar = fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.018, pad=0.015)
        cbar.set_label("Örnek Sayısı (Her sınıfta 8 test kaydı)", fontsize=9.5)
        fig.suptitle("ESC-50 Novel (Görülmemiş) Sınıfları Karmaşıklık Matrisi: ZEBRA Kapalı vs Açık", fontsize=14.0, fontweight="bold", y=1.01)
        p = out_dir / "04b_confusion_matrix_novel.png"
        fig.savefig(p)
        plt.close(fig)
        saved.append(p)

    return saved


def plot_top_confused_pairs(metrics: dict, out_dir: Path):
    """4c) En çok karışan sınıf çiftleri (Top-10 Confused Pairs)."""
    panels = []
    for sp, m, title, col in [
        ("base", "zeroshot", "Base — Zero-Shot (PENGI)", "#64748B"),
        ("novel", "coop", "Novel — CoOp (ZEBRA Kapalı)", "#D97706"),
        ("novel", "coop_zebra", "Novel — CoOp + ZEBRA (Açık)", "#0D9488"),
    ]:
        if m in metrics["methods"] and sp in metrics["methods"][m]:
            panels.append((sp, m, title, col))

    fig, axes = plt.subplots(1, len(panels), figsize=(6.1 * len(panels), 5.6))
    if len(panels) == 1:
        axes = [axes]

    for ax, (sp, m, title, col) in zip(axes, panels):
        pairs = metrics["methods"][m][sp].get("top10_confused_pairs", [])[:10]
        if not pairs:
            ax.text(0.5, 0.5, "Hatalı sınıflandırma yok", ha="center", va="center", fontsize=11)
            ax.set_title(title)
            ax.axis("off")
            continue
        labels = [f"{p['true_class']} → {p['predicted_class']}" for p in pairs][::-1]
        counts = [p["count"] for p in pairs][::-1]
        y_pos = np.arange(len(labels))
        bars = ax.barh(y_pos, counts, color=col, alpha=0.88, edgecolor="white", zorder=3)
        for bar, c in zip(bars, counts):
            ax.text(c + 0.12, bar.get_y() + bar.get_height() / 2.0, f"{c} ({c/8*100:.0f}%)", va="center", fontsize=8.0, fontweight="bold")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=8.2)
        ax.set_xlabel("Karışma Sayısı (8 test örneği içinden)")
        ax.set_xlim(0, max(counts) + 2.2)
        ax.set_title(title, pad=8)
        ax.grid(axis="x", zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle("ESC-50 Test Setinde En Çok Karışan Sınıf Çiftleri (Gerçek → Tahmin)", fontsize=13.5, fontweight="bold", y=1.02)
    out_path = out_dir / "04c_en_cok_karisan_sinif_ciftleri.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_sample_waveforms_melspec(dataset_root: Path, split_info: dict, out_dir: Path):
    """5) ESC-50'den 2 örnek sesin (1 Base, 1 Novel) Dalga Formu ve Log-Mel Spektrogramı."""
    test_csv = dataset_root / "test.csv"
    df_test = pd.read_csv(test_csv)

    preferred_base = ["rooster", "chainsaw", "crying baby", "helicopter", "clock alarm"]
    preferred_novel = ["dog", "siren", "chirping birds", "glass breaking", "church bells"]

    base_row = None
    for cls in preferred_base:
        sub = df_test[df_test["classname"] == cls]
        if len(sub) > 0:
            base_row = sub.iloc[0]
            break
    if base_row is None:
        base_row = df_test[df_test["classname"].isin(split_info["base"])].iloc[0]

    novel_row = None
    for cls in preferred_novel:
        sub = df_test[df_test["classname"] == cls]
        if len(sub) > 0:
            novel_row = sub.iloc[0]
            break
    if novel_row is None:
        novel_row = df_test[df_test["classname"].isin(split_info["novel"])].iloc[0]

    samples = [
        (base_row, "Temel Sınıf (Base)", "#1D4ED8"),
        (novel_row, "Yeni Sınıf (Novel)", "#0F766E"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 7.6), gridspec_kw={"height_ratios": [1.0, 1.35]})
    for col_idx, (row, tag, wave_color) in enumerate(samples):
        wav_path = dataset_root / row["path"]
        y, sr = sf.read(str(wav_path), dtype="float32")
        if y.ndim > 1:
            y = y.mean(axis=1)
        t = np.arange(len(y)) / float(sr)

        # Üst: Zaman Dalga Formu
        ax_w = axes[0, col_idx]
        ax_w.plot(t, y, color=wave_color, linewidth=0.55, alpha=0.92)
        ax_w.set_xlim(0, t[-1])
        ax_w.set_ylim(-1.05, 1.05)
        ax_w.set_xlabel("Zaman (s)")
        ax_w.set_ylabel("Normalize Genlik")
        ax_w.set_title(
            f"{tag}: '{row['classname']}'\nDosya: {Path(row['path']).name} ({sr/1000:.1f} kHz, {len(y)/sr:.1f} s)",
            pad=8,
        )
        ax_w.grid(True, alpha=0.55)
        ax_w.spines["top"].set_visible(False)
        ax_w.spines["right"].set_visible(False)

        # Alt: Log-Mel Spektrogram (PENGI base.yml parametreleriyle birebir uyumlu)
        ax_m = axes[1, col_idx]
        mel_spec = librosa.feature.melspectrogram(
            y=y, sr=sr, n_fft=1024, hop_length=320, n_mels=64, fmin=50, fmax=8000
        )
        mel_db = librosa.power_to_db(mel_spec, ref=np.max)
        img = librosa.display.specshow(
            mel_db, sr=sr, hop_length=320, x_axis="time", y_axis="mel",
            fmin=50, fmax=8000, cmap="magma", ax=ax_m
        )
        ax_m.set_xlabel("Zaman (s)")
        ax_m.set_ylabel("Frekans (Hz - Mel Ölçeği)")
        ax_m.set_title(f"Log-Mel Spektrogram — '{row['classname']}' (64 Mel Bandı, N_FFT=1024, Hop=320)", fontsize=10.2)
        cbar = fig.colorbar(img, ax=ax_m, format="%+2.0f dB", pad=0.02)
        cbar.set_label("Güç (dB)", fontsize=8.8)

    fig.suptitle(
        "ESC-50 Örnek Ses Kayıtlarının Zaman ve Zaman-Frekans (PENGI/HTSAT Uyumlu) Analizi",
        fontsize=13.5,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    out_path = out_dir / "05_ornek_ses_waveform_melspec.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_training_curves(history: dict, out_dir: Path):
    """6) Few-Shot eğitim eğrileri (Epoch vs Loss, Entropy, Train Accuracy)."""
    if not history:
        return None
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9))

    for method_key, epochs_data in history.items():
        if not epochs_data:
            continue
        ep = [e["epoch"] for e in epochs_data]
        col = METHOD_COLORS.get(method_key, "#334155")
        lbl = METHOD_SHORT.get(method_key, method_key)
        axes[0].plot(ep, [e["train_loss"] for e in epochs_data], label=lbl, color=col, linewidth=2.0)
        axes[1].plot(ep, [e["train_entropy"] for e in epochs_data], label=lbl, color=col, linewidth=2.0)
        axes[2].plot(ep, [e["train_acc"] * 100.0 for e in epochs_data], label=lbl, color=col, linewidth=2.0)

    axes[0].set_title("(a) Toplam Eğitim Kaybı (L_total)")
    axes[0].set_xlabel("Dönem (Epoch)")
    axes[0].set_ylabel("Kayıp (Loss)")

    axes[1].set_title("(b) Ortalama Tahmin Entropisi H(p)")
    axes[1].set_xlabel("Dönem (Epoch)")
    axes[1].set_ylabel("Entropi [nat]")

    axes[2].set_title("(c) Base Eğitim Doğruluğu (%)")
    axes[2].set_xlabel("Dönem (Epoch)")
    axes[2].set_ylabel("Doğruluk (%)")
    axes[2].set_ylim(0, 105)

    for ax in axes:
        ax.grid(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(frameon=True, facecolor="white")

    fig.suptitle("Few-Shot Prompt Learning Eğitim Eğrileri: CoOp vs CoOp + ZEBRA", fontsize=13.2, fontweight="bold", y=1.03)
    out_path = out_dir / "06_egitim_egrileri.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_novel_per_class_gain(metrics: dict, out_dir: Path):
    """7) Novel sınıflarında sınıf bazlı doğruluk değişimi (CoOp+ZEBRA - CoOp)."""
    if "coop" not in metrics["methods"] or "coop_zebra" not in metrics["methods"]:
        return None
    pc_coop = metrics["methods"]["coop"]["novel"]["per_class_metrics"]
    pc_zebra = metrics["methods"]["coop_zebra"]["novel"]["per_class_metrics"]

    classes = sorted(pc_coop.keys())
    diffs = [(pc_zebra[c]["recall"] - pc_coop[c]["recall"]) * 100.0 for c in classes]
    order = np.argsort(diffs)
    classes_s = [classes[i] for i in order]
    diffs_s = [diffs[i] for i in order]
    colors = ["#0D9488" if d > 0 else ("#DC2626" if d < 0 else "#94A3B8") for d in diffs_s]

    fig, ax = plt.subplots(figsize=(11.5, 7.8))
    y_pos = np.arange(len(classes_s))
    bars = ax.barh(y_pos, diffs_s, color=colors, edgecolor="white", zorder=3)
    ax.axvline(0.0, color="#0F172A", linewidth=1.1, zorder=4)
    for bar, d, c in zip(bars, diffs_s, classes_s):
        if d != 0:
            ha = "left" if d > 0 else "right"
            dx = 1.2 if d > 0 else -1.2
            ax.text(d + dx, bar.get_y() + bar.get_height() / 2.0, f"{d:+.1f}%", va="center", ha=ha, fontsize=7.8, fontweight="bold")
        else:
            acc_now = pc_zebra[c]["recall"] * 100.0
            ax.text(1.2, bar.get_y() + bar.get_height() / 2.0, f"0.0% (her ikisi %{acc_now:.0f})", va="center", ha="left", fontsize=7.2, color="#64748B")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(classes_s, fontsize=8.8)
    lim = max(abs(min(diffs_s)), abs(max(diffs_s)), 25) + 18
    ax.set_xlim(-lim, lim + 10)
    ax.set_xlabel("Doğruluk Farkı: (CoOp + ZEBRA) − (CoOp Baseline) [yüzde puan]")
    ax.set_title("Novel (Görülmemiş) Sınıflarda ZEBRA'nın Sınıf Bazlı Etkisi (ESC-50 Fold 5)", pad=10)
    ax.grid(axis="x", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    improved = sum(1 for d in diffs_s if d > 0)
    same = sum(1 for d in diffs_s if d == 0)
    degraded = sum(1 for d in diffs_s if d < 0)
    ax.text(
        0.99, 0.02,
        f"İyileşen: {improved} sınıf  |  Aynı: {same} sınıf  |  Düşen: {degraded} sınıf",
        transform=ax.transAxes, ha="right", va="bottom",
        fontsize=9.0, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F1F5F9", edgecolor="#CBD5E1"),
    )
    out_path = out_dir / "07_sinif_bazli_basari_novel.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_paper_vs_ours(metrics: dict, out_dir: Path):
    """8) Gerçek Deney Sonuçlarımız vs Orijinal Makale (Hanif & Yaqub, Interspeech 2026 - Tablo 1)."""
    paper_ref = metrics.get("paper_reference_esc50", {}).get("methods", {})
    if not paper_ref:
        return None
    common = [m for m in ["zeroshot", "coop", "coop_zebra", "cocoop", "cocoop_zebra"] if m in metrics["methods"] and m in paper_ref]
    if not common:
        return None

    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.4), sharey=True)
    x = np.arange(len(common))
    w = 0.34

    for ax, sp, sp_title in [
        (axes[0], "base", "(a) Base Sınıfları Doğruluğu (%)"),
        (axes[1], "novel", "(b) Novel Sınıfları Doğruluğu (%)"),
    ]:
        ours = [metrics["methods"][m][sp]["accuracy"] * 100.0 for m in common]
        ref = [paper_ref[m][sp] for m in common]
        b1 = ax.bar(x - w / 2, ref, w, label="Orijinal Makale (Tablo 1, 3-seed ort.)", color="#94A3B8", edgecolor="white", hatch="//", zorder=3)
        b2 = ax.bar(x + w / 2, ours, w, label="Bu Çalışma (Gerçek Colab Deneyi)", color="#0D9488", edgecolor="white", zorder=3)
        _annotate_bars(ax, b1, fmt="{:.1f}", fontsize=8.0, offset=0.8)
        _annotate_bars(ax, b2, fmt="{:.1f}", fontsize=8.0, offset=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels([METHOD_LABELS[m] for m in common], fontsize=8.8)
        ax.set_ylim(0, 108)
        ax.set_ylabel("Doğruluk (%)")
        ax.set_title(sp_title, pad=10)
        ax.grid(axis="y", zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc="upper left", frameon=True, facecolor="white")

    fig.suptitle("Orijinal Makale (Interspeech 2026, ESC-50) vs Gerçek Yeniden Üretim Sonuçlarımız", fontsize=13.2, fontweight="bold", y=1.02)
    out_path = out_dir / "08_orijinal_makale_karsilastirma.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def generate_all_figures(results_dir: Path, dataset_root: Path, split_json: Path) -> list:
    """Tüm 300 DPI Türkçe grafikleri üretir ve kaydedilen dosya yollarını döndürür."""
    setup_matplotlib_style()
    fig_dir = results_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    with open(results_dir / "metrics_summary.json", "r", encoding="utf-8") as f:
        metrics = json.load(f)
    with open(split_json, "r", encoding="utf-8") as f:
        split_info = json.load(f)

    history_path = results_dir / "training_history.json"
    history = json.load(open(history_path, "r", encoding="utf-8")) if history_path.is_file() else {}

    preds_npz = np.load(results_dir / "predictions_summary.npz", allow_pickle=False)

    generated = []
    generated.append(plot_overall_comparison(metrics, fig_dir))
    generated.append(plot_base_novel_hm(metrics, fig_dir))
    generated.append(plot_loss_confidence_entropy(metrics, preds_npz, fig_dir))
    generated.extend(plot_confusion_matrices(metrics, preds_npz, split_info, fig_dir))
    generated.append(plot_top_confused_pairs(metrics, fig_dir))
    if (dataset_root / "test.csv").is_file():
        generated.append(plot_sample_waveforms_melspec(dataset_root, split_info, fig_dir))
    p_train = plot_training_curves(history, fig_dir)
    if p_train is not None:
        generated.append(p_train)
    p_gain = plot_novel_per_class_gain(metrics, fig_dir)
    if p_gain is not None:
        generated.append(p_gain)
    p_ref = plot_paper_vs_ours(metrics, fig_dir)
    if p_ref is not None:
        generated.append(p_ref)

    preds_npz.close()
    print("\n================ ÜRETİLEN GRAFİKLER (300 DPI) ================")
    for p in generated:
        if p is not None:
            print(f"  ✓ {p} ({p.stat().st_size / 1024:.1f} KB)")
    print("==============================================================\n")
    return [p for p in generated if p is not None]


def main():
    parser = argparse.ArgumentParser(description="ZEBRA gerçek deney sonuçlarından 300 DPI Türkçe grafikler üretir.")
    parser.add_argument("--results_dir", type=str, default="results")
    parser.add_argument("--dataset_root", type=str, default="data")
    parser.add_argument("--split_json", type=str, default="scripts/base-novel-classes/ESC50_BaseNovelClassnames.json")
    args = parser.parse_args()
    generate_all_figures(Path(args.results_dir), Path(args.dataset_root), Path(args.split_json))


if __name__ == "__main__":
    main()
