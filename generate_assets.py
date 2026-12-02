import glob
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.manifold import TSNE
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader

from src.config import Config, set_seed
from src.dataset import SplitFineTuneDataset
from src.model import ContrastiveModel

plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman", "Liberation Serif", "DejaVu Serif"]
plt.rcParams["axes.edgecolor"] = "#334155"
plt.rcParams["axes.linewidth"] = 0.85

DEVICE = torch.device(Config.DEVICE)
SEEDS = Config.SEEDS
LABELS = ["MUMTAZ", "JAYYID_JIDDAN", "JAYYID", "MAQBUL", "RASIB"]
LABEL_NAMES = ["Mumtaz", "Jayyid Jiddan", "Jayyid", "Maqbul", "Rasib"]
CLASS_COLORS = ["#1D4ED8", "#0284C7", "#0D9488", "#D97706", "#DC2626"]

OUT_FIG = os.path.join(Config.FIGURE_DIR, "bab4")
OUT_RES = os.path.join(Config.RESULT_DIR, "bab4")
os.makedirs(OUT_FIG, exist_ok=True)
os.makedirs(OUT_RES, exist_ok=True)


def load_tensor(path):
    obj = torch.load(path, map_location="cpu")
    if isinstance(obj, dict):
        if "feature" in obj:
            obj = obj["feature"]
        elif "spectrogram" in obj:
            obj = obj["spectrogram"]
        else:
            obj = next(iter(obj.values()))
    return obj.float()


def load_model(ckpt_path):
    model = ContrastiveModel(num_classes=len(LABELS), mode="finetune", pretrained=False)
    try:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    except TypeError:
        ckpt = torch.load(ckpt_path, map_location="cpu")
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        ckpt = ckpt["state_dict"]
    model.load_state_dict(ckpt, strict=True)
    model.to(DEVICE)
    model.eval()
    return model


@torch.inference_mode()
def predict_test(model, loader):
    y_true, y_pred = [], []
    for inputs, targets in loader:
        inputs = inputs.to(DEVICE, non_blocking=True)
        preds = model(inputs).argmax(dim=1)
        y_true.extend(targets.cpu().numpy().tolist())
        y_pred.extend(preds.cpu().numpy().tolist())
    return np.asarray(y_true), np.asarray(y_pred)


# 1. 5x2 SPEKTROGRAM + PROFIL, 4.1b (OVERLAY), & 4.2 (AUGMENTASI)
def make_spectrogram_and_augmentation_figures():
    print("[1/6] Membuat Gambar 2.1, 4.1 (5x2 Profil Spektral), 4.1b, & 4.2 (Augmentasi)...")
    base_dir = Config.PRECOMPUTED_LABELED

    class_profiles = {}
    class_reps = {}
    class_stats = []

    for cls, cname in zip(LABELS, LABEL_NAMES):
        files = sorted(glob.glob(os.path.join(base_dir, f"{cls}_*.pt")))
        # Hindari prefix JAYYID ikut mengambil berkas JAYYID_JIDDAN
        if cls == "JAYYID":
            files = [f for f in files if not os.path.basename(f).startswith("JAYYID_JIDDAN_")]
        if not files:
            raise FileNotFoundError(f"Tidak ada file {cls}_*.pt di {base_dir}")

        freq_profiles = []
        candidates = []
        step = max(1, len(files) // 300)

        for i, fp in enumerate(files):
            spec = load_tensor(fp).squeeze().numpy()  # (64, 64)
            f_prof = spec.mean(axis=1)                # (64,)
            freq_profiles.append(f_prof)
            if i % step == 0:
                candidates.append((spec, f_prof))

        freq_profiles = np.asarray(freq_profiles)
        mean_prof = freq_profiles.mean(axis=0)

        # Pilih sampel medoid (paling representatif & bacaan aktif)
        best_spec, best_dist = None, float("inf")
        for spec, f_prof in candidates:
            active_ratio = (spec.mean(axis=0) > 0.15).mean()
            dist = np.linalg.norm(f_prof - mean_prof) + (0.0 if active_ratio >= 0.70 else 2.0)
            if dist < best_dist:
                best_dist = dist
                best_spec = spec

        class_profiles[cls] = mean_prof
        class_reps[cls] = best_spec

        centroid_bin = float(np.sum(np.arange(64) * mean_prof) / max(np.sum(mean_prof), 1e-8))
        class_stats.append({
            "Kelas": cname,
            "Jumlah_Segmen": len(files),
            "Mean_Intensitas": float(mean_prof.mean()),
            "Std_Antar_Segmen": float(freq_profiles.mean(axis=1).std()),
            "Energi_Rendah_Bin0_20": float(mean_prof[:21].mean()),
            "Energi_Menengah_Bin21_42": float(mean_prof[21:43].mean()),
            "Energi_Tinggi_Bin43_63": float(mean_prof[43:].mean()),
            "Spectral_Centroid_Bin": centroid_bin,
        })

    global_mean = np.mean([class_profiles[c] for c in LABELS], axis=0)
    df_stats = pd.DataFrame(class_stats)
    df_stats.to_csv(os.path.join(OUT_RES, "statistik_spektral_per_kelas.csv"), index=False)
    print(df_stats.to_string(index=False))

    # --- GAMBAR 2.1: Contoh Log Mel-Spectrogram Kategori Jayyid Jiddan (64 x 64) ---
    spec_jj = class_reps["JAYYID_JIDDAN"]
    fig, ax = plt.subplots(figsize=(5.51, 4.1), dpi=300)
    im = ax.imshow(
        spec_jj, origin="lower", aspect="auto", cmap="viridis",
        vmin=0.0, vmax=1.0, extent=[0, 3.0, 0, 64]
    )
    ax.set_title("Log Mel-Spectrogram Segmen Bacaan Kategori Jayyid Jiddan (64 × 64)",
                fontsize=10.2, fontweight="bold", pad=10)
    ax.set_xlabel("Waktu (detik)", fontsize=10)
    ax.set_ylabel("Mel Frequency Bin (0–11.025 Hz)", fontsize=10)
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label("Intensitas Energi Ternormalisasi [0, 1]", fontsize=9.5)
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_FIG, "Gambar_2_1_Mel_Spectrogram_Jayyid_Jiddan_64x64.png"),
                dpi=300, bbox_inches="tight")
    plt.close(fig)

    # --- GAMBAR 4.1: Grid 5 Baris x 2 Kolom (Sampel Representatif + Profil Energi vs Global) ---
    mel_bins = np.arange(64)
    fig, axes = plt.subplots(
        5, 2, figsize=(5.51, 8.6), dpi=300,
        gridspec_kw={"width_ratios": [1.35, 1.0], "hspace": 0.34, "wspace": 0.14}
    )
    xmin = max(0.0, min(p.min() for p in class_profiles.values()) - 0.05)
    xmax = min(1.0, max(p.max() for p in class_profiles.values()) + 0.08)

    for row, (cls, cname, col) in enumerate(zip(LABELS, LABEL_NAMES, CLASS_COLORS)):
        ax_img = axes[row, 0]
        ax_prf = axes[row, 1]
        spec = class_reps[cls]
        prof = class_profiles[cls]
        st = class_stats[row]

        im = ax_img.imshow(
            spec, origin="lower", aspect="auto", cmap="viridis",
            vmin=0.0, vmax=1.0, extent=[0, 3.0, 0, 64]
        )
        ax_img.set_ylabel(f"{cname}\nMel Bin", fontsize=8.8, fontweight="bold")
        ax_img.set_yticks([0, 20, 40, 60])
        ax_img.tick_params(labelsize=8.2)
        ax_img.axhline(21, color="white", linestyle=":", linewidth=0.7, alpha=0.65)
        ax_img.axhline(43, color="white", linestyle=":", linewidth=0.7, alpha=0.65)
        if row == 0:
            ax_img.set_title("(a) Sampel Representatif (64 × 64)", fontsize=9.5, fontweight="bold", pad=6)
        if row == 4:
            ax_img.set_xlabel("Waktu (detik)", fontsize=8.8)
        else:
            ax_img.set_xticklabels([])

        ax_prf.plot(global_mean, mel_bins, color="#64748B", linestyle="--", linewidth=1.1)
        ax_prf.plot(prof, mel_bins, color=col, linewidth=1.7)
        ax_prf.fill_betweenx(
            mel_bins, global_mean, prof, where=(prof >= global_mean),
            color="#2563EB", alpha=0.22, interpolate=True
        )
        ax_prf.fill_betweenx(
            mel_bins, global_mean, prof, where=(prof < global_mean),
            color="#DC2626", alpha=0.20, interpolate=True
        )
        ax_prf.axhline(21, color="#94A3B8", linestyle=":", linewidth=0.7)
        ax_prf.axhline(43, color="#94A3B8", linestyle=":", linewidth=0.7)
        ax_prf.set_ylim(0, 64)
        ax_prf.set_xlim(xmin, xmax)
        ax_prf.set_yticks([0, 20, 40, 60])
        ax_prf.set_yticklabels([])
        ax_prf.tick_params(labelsize=8.2)
        ax_prf.grid(True, axis="x", linestyle="--", alpha=0.35)
        ax_prf.spines["top"].set_visible(False)
        ax_prf.spines["right"].set_visible(False)

        mu_str = f"{st['Mean_Intensitas']:.3f}".replace(".", ",")
        c_str = f"{st['Spectral_Centroid_Bin']:.1f}".replace(".", ",")
        ax_prf.text(
            0.97, 0.90, f"μ = {mu_str}\nC = {c_str}",
            transform=ax_prf.transAxes, ha="right", va="top", fontsize=7.6,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#CBD5E1", alpha=0.92)
        )
        if row == 0:
            ax_prf.set_title("(b) Profil Energi vs Global", fontsize=9.5, fontweight="bold", pad=6)
        if row == 4:
            ax_prf.set_xlabel("Intensitas Rata-rata [0, 1]", fontsize=8.8)
        else:
            ax_prf.set_xticklabels([])

    cbar_ax = fig.add_axes([0.125, 0.042, 0.44, 0.013])
    cbar = fig.colorbar(im, cax=cbar_ax, orientation="horizontal")
    cbar.set_label("Intensitas Log Mel-Spectrogram Ternormalisasi [0, 1]", fontsize=8.4)
    cbar.ax.tick_params(labelsize=8.0)

    fig.text(
        0.59, 0.040,
        "Garis putus-putus: rata-rata global\nArsiran biru: di atas global | merah: di bawah\nμ: rata-rata intensitas | C: centroid (bin)",
        fontsize=7.3, va="center", ha="left", color="#334155"
    )
    fig.subplots_adjust(left=0.125, right=0.98, top=0.955, bottom=0.115)
    fig.savefig(os.path.join(OUT_FIG, "Gambar_4_1_Karakteristik_Spektrogram_Per_Kelas.png"), dpi=300)
    plt.close(fig)

    # --- GAMBAR 4.1b: Overlay 5 Kurva Spektral + Energi 3 Pita Frekuensi ---
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(5.51, 3.1), dpi=300,
        gridspec_kw={"width_ratios": [1.18, 1.0], "wspace": 0.30}
    )
    for cls, cname, col in zip(LABELS, LABEL_NAMES, CLASS_COLORS):
        ax1.plot(mel_bins, class_profiles[cls], label=cname, color=col, linewidth=1.6)
    ax1.axvline(21, color="#94A3B8", linestyle=":", linewidth=0.8)
    ax1.axvline(43, color="#94A3B8", linestyle=":", linewidth=0.8)
    ax1.set_title("(a) Overlay Profil Energi 5 Kelas", fontsize=9.2, fontweight="bold", pad=7)
    ax1.set_xlabel("Mel Frequency Bin (0–63)", fontsize=8.5)
    ax1.set_ylabel("Intensitas Rata-rata [0, 1]", fontsize=8.5)
    ax1.tick_params(labelsize=8.0)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(fontsize=7.3, frameon=True, loc="upper right")

    bands = ["Rendah\n(0–20)", "Menengah\n(21–42)", "Tinggi\n(43–63)"]
    x = np.arange(len(bands))
    w = 0.15
    for i, (cls, cname, col) in enumerate(zip(LABELS, LABEL_NAMES, CLASS_COLORS)):
        st = class_stats[i]
        vals = [st["Energi_Rendah_Bin0_20"], st["Energi_Menengah_Bin21_42"], st["Energi_Tinggi_Bin43_63"]]
        ax2.bar(x + (i - 2) * w, vals, w, label=cname, color=col, edgecolor="#0F172A", linewidth=0.4)
    ax2.set_xticks(x)
    ax2.set_xticklabels(bands, fontsize=8.0)
    ax2.set_ylabel("Energi Rata-rata [0, 1]", fontsize=8.5)
    ax2.set_title("(b) Energi per Pita Frekuensi", fontsize=9.2, fontweight="bold", pad=7)
    ax2.tick_params(labelsize=8.0)
    ax2.yaxis.grid(True, linestyle="--", alpha=0.35)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.subplots_adjust(left=0.11, right=0.98, top=0.89, bottom=0.19)
    fig.savefig(os.path.join(OUT_FIG, "Gambar_4_1b_Perbandingan_Profil_Spektral_5_Kelas.png"), dpi=300)
    plt.close(fig)

    # --- GAMBAR 4.2: 3 Panel Augmentasi Tahap 1 (Asli vs View 1 vs View 2) ---
    torch.manual_seed(42)
    orig = torch.from_numpy(spec_jj).unsqueeze(0)  # (1, 64, 64)
    s1 = torch.randint(-15, 15, (1,)).item()
    s2 = torch.randint(-15, 15, (1,)).item()
    v1 = torch.roll(orig, shifts=s1, dims=2)
    v2 = torch.roll(orig, shifts=s2, dims=2) + torch.randn_like(orig) * 0.05

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.5), dpi=300, sharey=True)
    panels = [
        (orig.squeeze().numpy(), "1. Log Mel-Spectrogram Asli"),
        (v1.squeeze().numpy(), f"2. View 1 (Time-Shift: {s1:+d} frame)"),
        (np.clip(v2.squeeze().numpy(), 0, 1), f"3. View 2 (Shift {s2:+d} + Noise σ=0,05)"),
    ]
    for i, (arr, ttl) in enumerate(panels):
        im = axes[i].imshow(
            arr, origin="lower", aspect="auto", cmap="viridis",
            vmin=0.0, vmax=1.0, extent=[0, 3.0, 0, 64]
        )
        axes[i].set_title(ttl, fontsize=10.5, fontweight="bold")
        axes[i].set_xlabel("Waktu (detik)", fontsize=10)
        if i == 0:
            axes[i].set_ylabel("Mel Bin (0–11.025 Hz)", fontsize=10)
    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.92, pad=0.02)
    cbar.set_label("Intensitas [0, 1]", fontsize=10)
    fig.savefig(os.path.join(OUT_FIG, "Gambar_4_2_Augmentasi_Tahap1.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


# 2. EVALUASI 3 METODE PADA TEST SET (n=3.337) + EKSPOR CM & CLASSIFICATION REPORT
def evaluate_all_methods_and_export_tables():
    print("[2/6] Mengevaluasi 3 metode (Initial, Pseudo-Labeling, SSCL) pada Test Set...")
    methods = {
        "Initial_Supervised": os.path.join(Config.MODEL_DIR, "semi_supervised", "semi_supervised_initial_seed_{seed}.pth"),
        "Pseudo_Labeling": os.path.join(Config.MODEL_DIR, "semi_supervised", "semi_supervised_classifier_seed_{seed}.pth"),
        "SSCL": os.path.join(Config.MODEL_DIR, "classifier_seed_{seed}.pth"),
    }

    summary_rows, per_class_rows = [], []
    cms = {m: {} for m in methods}

    for seed in SEEDS:
        set_seed(seed)
        split_json = os.path.join(Config.SPLIT_DIR, f"seed_{seed}.json")
        dataset = SplitFineTuneDataset(split_json=split_json, mode="test")
        loader = DataLoader(dataset, batch_size=Config.BATCH_SIZE, shuffle=False)

        for m_name, ckpt_tpl in methods.items():
            ckpt_path = ckpt_tpl.format(seed=seed)
            if not os.path.isfile(ckpt_path):
                print(f"  [SKIP] Checkpoint tidak ditemukan: {ckpt_path}")
                continue
            model = load_model(ckpt_path)
            y_true, y_pred = predict_test(model, loader)

            summary_rows.append({
                "method": m_name,
                "seed": seed,
                "accuracy": accuracy_score(y_true, y_pred) * 100,
                "precision": precision_score(y_true, y_pred, average="weighted", zero_division=0) * 100,
                "recall": recall_score(y_true, y_pred, average="weighted", zero_division=0) * 100,
                "f1": f1_score(y_true, y_pred, average="weighted", zero_division=0) * 100,
            })

            rep = classification_report(
                y_true, y_pred, labels=list(range(len(LABELS))),
                target_names=LABELS, output_dict=True, zero_division=0
            )
            for cls in LABELS:
                per_class_rows.append({
                    "method": m_name,
                    "seed": seed,
                    "class": cls,
                    "precision": rep[cls]["precision"] * 100,
                    "recall": rep[cls]["recall"] * 100,
                    "f1": rep[cls]["f1-score"] * 100,
                    "support": int(rep[cls]["support"]),
                })

            cm = confusion_matrix(y_true, y_pred, labels=list(range(len(LABELS))))
            cms[m_name][seed] = cm
            pd.DataFrame(cm, index=LABEL_NAMES, columns=LABEL_NAMES).to_csv(
                os.path.join(OUT_RES, f"cm_{m_name}_seed_{seed}.csv")
            )

            del model
            if DEVICE.type == "cuda":
                torch.cuda.empty_cache()

    df_sum = pd.DataFrame(summary_rows)
    df_cls = pd.DataFrame(per_class_rows)
    df_sum.to_csv(os.path.join(OUT_RES, "ringkasan_test_3_metode_per_seed.csv"), index=False)
    df_cls.to_csv(os.path.join(OUT_RES, "classification_report_3_metode_per_seed.csv"), index=False)

    df_cls_mean = df_cls.groupby(["method", "class"], sort=False)[["precision", "recall", "f1", "support"]].mean().reset_index()
    df_cls_mean.to_csv(os.path.join(OUT_RES, "classification_report_rata_rata_5_seed.csv"), index=False)

    sscl_df = df_sum[df_sum["method"] == "SSCL"]
    best_seed = int(sscl_df.loc[sscl_df["accuracy"].idxmax(), "seed"]) if not sscl_df.empty else 42
    print(f"  -> Best seed SSCL pada Test Set: Seed {best_seed}")
    return df_sum, df_cls, cms, best_seed


# 3.  CONFUSION MATRIX SIDE-BY-SIDE (Pseudo-Labeling Hijau vs SSCL Biru)
def make_side_by_side_confusion_matrix(cms, target_seed, filename):
    print(f"[3/6] Membuat Confusion Matrix Side-by-Side (Seed {target_seed})...")
    cm_base = cms["Pseudo_Labeling"].get(target_seed)
    cm_sscl = cms["SSCL"].get(target_seed)
    if cm_base is None or cm_sscl is None:
        print("  [SKIP] Data confusion matrix tidak lengkap.")
        return

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.7), dpi=300)
    for ax, cm, title, cmap in [
        (axes[0], cm_base, f"Pseudo-Labeling (Seed {target_seed})", "Greens"),
        (axes[1], cm_sscl, f"SSCL — Model Utama (Seed {target_seed})", "Blues"),
    ]:
        sns.heatmap(
            cm, annot=True, fmt="d", cmap=cmap, cbar=True, ax=ax,
            xticklabels=LABEL_NAMES, yticklabels=LABEL_NAMES,
            annot_kws={"size": 10, "weight": "bold"}, linewidths=0.5, linecolor="#E2E8F0"
        )
        ax.set_title(title, fontsize=11.5, fontweight="bold", pad=10)
        ax.set_xlabel("Label Prediksi", fontsize=10.5)
        ax.set_ylabel("Label Sebenarnya", fontsize=10.5)
        ax.tick_params(axis="x", rotation=25, labelsize=9.5)
        ax.tick_params(axis="y", rotation=0, labelsize=9.5)

    plt.tight_layout(w_pad=2.0)
    fig.savefig(os.path.join(OUT_FIG, filename), dpi=300, bbox_inches="tight")
    plt.close(fig)


# 4.  KURVA PELATIHAN GABUNGAN (Stage 1 Loss + Akurasi Stage 2 vs Baseline)
def make_training_history_comparison(best_seed):
    print("[4/6] Membuat Grafik Kurva Pelatihan Gabungan...")
    h1_path = os.path.join(Config.HISTORY_DIR, "history_stage1.csv")
    h2_path = os.path.join(Config.HISTORY_DIR, "history_stage2.csv")
    semi_path = os.path.join(Config.HISTORY_DIR, "semi_supervised", f"semi_supervised_history_seed_{best_seed}.csv")

    if not (os.path.isfile(h1_path) and os.path.isfile(h2_path) and os.path.isfile(semi_path)):
        print("  [SKIP] Salah satu file CSV history tidak ditemukan.")
        return

    df1 = pd.read_csv(h1_path)
    df2 = pd.read_csv(h2_path)
    df_semi = pd.read_csv(semi_path)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.2), dpi=300)
    palette = ["#1D4ED8", "#0284C7", "#0D9488", "#7C3AED", "#D97706"]
    for s, col in zip(SEEDS, palette):
        sub = df1[df1["seed"] == s]
        ax1.plot(sub["epoch"], sub["train_loss"], label=f"Seed {s}", color=col, linewidth=1.8, marker="o", markersize=3)
    ax1.set_title("(a) Konvergensi NT-Xent Loss Tahap 1 (5 Seed)", fontsize=10.8, fontweight="bold")
    ax1.set_xlabel("Epoch", fontsize=10)
    ax1.set_ylabel("Contrastive Loss (NT-Xent)", fontsize=10)
    ax1.grid(True, linestyle="--", alpha=0.45)
    ax1.legend(fontsize=8.5, frameon=True)

    sub_sscl = df2[df2["seed"] == best_seed]
    sub_init = df_semi[df_semi["phase"] == "initial"]
    sub_pseu = df_semi[df_semi["phase"] == "pseudo_label"]

    ax2.plot(sub_sscl["epoch"], sub_sscl["train_acc"], label="SSCL Train", color="#1D4ED8", linestyle="--", linewidth=1.5, alpha=0.75)
    ax2.plot(sub_sscl["epoch"], sub_sscl["val_acc"], label="SSCL Validasi", color="#1D4ED8", linewidth=2.3, marker="o", markersize=3.5)
    ax2.plot(sub_init["epoch"], sub_init["val_acc"], label="Initial Sup. Validasi", color="#64748B", linewidth=1.8, linestyle=":")
    ax2.plot(sub_pseu["epoch"], sub_pseu["train_acc"], label="Pseudo-Label Train", color="#16A34A", linestyle="--", linewidth=1.5, alpha=0.75)
    ax2.plot(sub_pseu["epoch"], sub_pseu["val_acc"], label="Pseudo-Label Validasi", color="#16A34A", linewidth=2.3, marker="s", markersize=3.5)

    ax2.set_title(f"(b) Dinamika Akurasi Latih & Validasi (Seed {best_seed})", fontsize=10.8, fontweight="bold")
    ax2.set_xlabel("Epoch", fontsize=10)
    ax2.set_ylabel("Akurasi (%)", fontsize=10)
    ax2.set_ylim(20, 100)
    ax2.grid(True, linestyle="--", alpha=0.45)
    ax2.legend(fontsize=8.0, loc="lower right", frameon=True)

    plt.tight_layout(w_pad=1.8)
    fig.savefig(os.path.join(OUT_FIG, "Gambar_4_3_Kurva_Pelatihan_SSCL_vs_Baseline.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


# 5. DISTRIBUSI KELAS PSEUDO-LABEL LOLOS >= 0,99 (BUKTI BIAS SELEKSI)
def make_pseudo_label_distribution_analysis():
    print("[5/6] Menganalisis Distribusi Kelas Pseudo-Label (Threshold >= 0,99)...")
    rows = []
    for seed in SEEDS:
        p = os.path.join(Config.RESULT_DIR, "semi_supervised", f"pseudo_labels_seed_{seed}.csv")
        if not os.path.isfile(p):
            continue
        df_p = pd.read_csv(p)
        vc = df_p["class_name"].value_counts()
        total = len(df_p)
        row = {"seed": seed, "total_selected": total, "pct_of_26695": 100.0 * total / 26695.0}
        for cls in LABELS:
            cnt = int(vc.get(cls, 0))
            row[cls] = cnt
            row[f"{cls}_pct"] = 100.0 * cnt / max(total, 1)
        rows.append(row)

    if not rows:
        print("  [SKIP] File pseudo_labels_seed_*.csv tidak ditemukan.")
        return

    df_dist = pd.DataFrame(rows)
    df_dist.to_csv(os.path.join(OUT_RES, "distribusi_kelas_pseudo_label.csv"), index=False)

    orig_pct = [14.47, 15.44, 18.76, 28.67, 22.66]
    pseudo_pct = [df_dist[f"{cls}_pct"].mean() for cls in LABELS]

    x = np.arange(len(LABEL_NAMES))
    bw = 0.36
    fig, ax = plt.subplots(figsize=(5.51, 3.6), dpi=300)
    b1 = ax.bar(x - bw/2, orig_pct, bw, label="Data Berlabel Asli (n = 22.243)", color="#93C5FD", edgecolor="#1E3A8A", linewidth=0.8)
    b2 = ax.bar(x + bw/2, pseudo_pct, bw, label="Pseudo-Label Lolos ≥ 0,99 (Rata-rata 5 Seed)", color="#1D4ED8", edgecolor="#0B245B", linewidth=0.8)
    for bars in [b1, b2]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + 0.6, f"{h:.1f}%".replace(".", ","),
                    ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels(LABEL_NAMES, fontsize=9.5)
    ax.set_ylabel("Proporsi per Kelas (%)", fontsize=10)
    ax.set_ylim(0, max(max(orig_pct), max(pseudo_pct)) + 8)
    ax.set_title("Perbandingan Proporsi Kelas Asli vs Pseudo-Label Terpilih", fontsize=10.5, fontweight="bold")
    ax.yaxis.grid(True, linestyle="--", alpha=0.45)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=8.5, frameon=True)
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_FIG, "Gambar_4_5_Distribusi_Kelas_Pseudo_Label.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


# 6.  t-SNE SIDE-BY-SIDE (Pseudo-Labeling vs SSCL pada Test Set Seed 42)
@torch.inference_mode()
def extract_embeddings(model, loader):
    feats, labs = [], []
    for inputs, targets in loader:
        inputs = inputs.to(DEVICE, non_blocking=True)
        f = torch.flatten(model.backbone(inputs), 1)
        feats.append(f.cpu().numpy())
        labs.extend(targets.numpy().tolist())
    return np.concatenate(feats, axis=0), np.asarray(labs)


def make_tsne_side_by_side(seed=42):
    print(f"[6/6] Membuat Visualisasi t-SNE Side-by-Side (Pseudo-Labeling vs SSCL, Seed {seed}, Test Set)...")
    split_json = os.path.join(Config.SPLIT_DIR, f"seed_{seed}.json")
    test_ds = SplitFineTuneDataset(split_json=split_json, mode="test")
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False)

    p_base = os.path.join(Config.MODEL_DIR, "semi_supervised", f"semi_supervised_classifier_seed_{seed}.pth")
    p_sscl = os.path.join(Config.MODEL_DIR, f"classifier_seed_{seed}.pth")
    if not (os.path.isfile(p_base) and os.path.isfile(p_sscl)):
        print("  [SKIP] Checkpoint untuk t-SNE side-by-side tidak lengkap.")
        return

    emb_base, y_base = extract_embeddings(load_model(p_base), test_loader)
    emb_sscl, y_sscl = extract_embeddings(load_model(p_sscl), test_loader)

    xy_base = TSNE(n_components=2, random_state=42).fit_transform(emb_base)
    xy_sscl = TSNE(n_components=2, random_state=42).fit_transform(emb_sscl)

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.8), dpi=300)
    for ax, xy, y, ttl in [
        (axes[0], xy_base, y_base, f"Embedding Space Pseudo-Labeling (Seed {seed})"),
        (axes[1], xy_sscl, y_sscl, f"Embedding Space SSCL (Seed {seed})"),
    ]:
        for idx, (cname, col) in enumerate(zip(LABEL_NAMES, CLASS_COLORS)):
            mask = (y == idx)
            ax.scatter(xy[mask, 0], xy[mask, 1], s=14, alpha=0.68, color=col, label=cname, edgecolors="none")
        ax.set_title(ttl, fontsize=11, fontweight="bold", pad=8)
        ax.set_xlabel("Dimensi t-SNE 1", fontsize=10)
        ax.set_ylabel("Dimensi t-SNE 2", fontsize=10)
        ax.grid(True, linestyle="--", alpha=0.35)

    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=9.5, frameon=True, bbox_to_anchor=(0.5, -0.04))
    plt.tight_layout(rect=[0, 0.05, 1, 1])
    fig.savefig(os.path.join(OUT_FIG, f"Gambar_4_7_tSNE_Perbandingan_Seed_{seed}.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_spectrogram_and_augmentation_figures()
    df_sum, df_cls, cms, best_seed = evaluate_all_methods_and_export_tables()
    make_side_by_side_confusion_matrix(cms, best_seed, f"Gambar_4_4_Confusion_Matrix_SideBySide_Seed_{best_seed}.png")
    if best_seed != 42:
        make_side_by_side_confusion_matrix(cms, 42, "Gambar_4_4_Confusion_Matrix_SideBySide_Seed_42.png")
    make_training_history_comparison(best_seed)
    make_pseudo_label_distribution_analysis()
    make_tsne_side_by_side(seed=42)
    print("\nSELESAI! Seluruh aset Bab 4 tersimpan di:")
    print("  Gambar :", OUT_FIG)
    print("  Tabel  :", OUT_RES)