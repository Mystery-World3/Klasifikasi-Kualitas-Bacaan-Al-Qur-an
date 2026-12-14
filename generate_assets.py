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


def make_spectrogram_and_augmentation_figures():
    print("[1/6] Membuat gambar 2.1, 4.1, & 4.2...")


def evaluate_all_methods_and_export_tables():
    print("[2/6] Mengevaluasi 3 metode pada Test Set...")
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
    b2 = ax.bar(x + bw/2, pseudo_pct, bw, label="Pseudo-Label Lolos ≥ 0,99 (Rata-rata 5 Seed)", color="#1D4EDL", edgecolor="#0B245B", linewidth=0.8)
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