#!/usr/bin/env python3
"""
ZEBRA (Interspeech 2026) - ESC-50 Sistematik Deney ve Metrik Toplama Betiği
---------------------------------------------------------------------------
Orijinal `asif-hanif/zebra` PyTorch modüllerini (`methods`, `pengi`, `utils`)
DOĞRUDAN çağırarak aşağıdaki deneyleri çalıştırır ve hiçbir sonucu uydurmadan
gerçek çıktıları kaydeder:

  1. Zero-Shot Baseline (PENGI, use_zebra=False)        -> Base, Novel, All
  2. Zero-Shot + ZEBRA Bayrağı (PENGI, use_zebra=True)  -> Base, Novel, All
  3. Few-Shot CoOp Baseline (use_zebra=False)           -> Base, Novel, All
  4. Few-Shot CoOp + ZEBRA (use_zebra=True)             -> Base, Novel, All
  [Opsiyonel --run_cocoop]:
  5. Few-Shot CoCoOp Baseline (use_zebra=False)         -> Base, Novel, All
  6. Few-Shot CoCoOp + ZEBRA (use_zebra=True)           -> Base, Novel, All

Çıktılar (`results/`):
  - metrics_summary.json       (tüm metrikler, ECE, entropi, HM, sınıf bazlı rapor)
  - metrics_summary.csv        (düz özet tablo)
  - per_class_report.csv       (her yöntem & bölünme için sınıf bazlı metrikler)
  - training_history.json      (epoch bazlı kayıp, entropi ve eğitim doğruluğu)
  - predictions_summary.npz    (gerçek/tahmin etiketleri, güven ve entropi dizileri)
  - checkpoints/<method>/*.pth (eğitilmiş prompt ağırlıkları + bn0 istatistikleri)
  - logs/testing/<method>/*.json (orijinal repo formatında JSON logları)
  - figures/*.png              (300 DPI Türkçe akademik grafikler)

Kullanım:
  python scripts/run_esc50_experiments.py --dataset_root data --n_epochs 50 --seed 0
"""

import argparse
import datetime
import gc
import json
import os
import random
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import classification_report, confusion_matrix
from tqdm import tqdm

# Kök dizini Python yoluna ekle
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)

os.environ["TOKENIZERS_PARALLELISM"] = "false"
warnings.filterwarnings("ignore", message=".*torch.meshgrid.*")
warnings.filterwarnings("ignore", message=".*resume_download.*")

# Orijinal Makale (Hanif & Yaqub, Interspeech 2026) Tablo 1 - ESC-50 Referans Değerleri
# NOT: Bunlar YALNIZCA karşılaştırma amaçlıdır; kendi deney sonuçlarımız değildir!
PAPER_REFERENCE_ESC50 = {
    "source": "Hanif & Yaqub, Interspeech 2026 (arXiv:2606.31587v1), Table 1 - ESC50 (REFERENCE ONLY)",
    "protocol": "50 epochs, 16-shot/base class, SGD lr=0.05, lambda_zs=0.5, lambda_pr=0.5, ent_weight=0.05, 3-seed avg",
    "methods": {
        "zeroshot": {"base": 58.50, "novel": 67.00},
        "coop": {"base": 94.50, "novel": 54.50},
        "cocoop": {"base": 95.00, "novel": 63.00},
        "coop_zebra": {"base": 95.50, "novel": 65.00},
        "cocoop_zebra": {"base": 94.50, "novel": 61.50},
    },
}


def seed_everything(seed: int):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


def harmonic_mean(a: float, b: float) -> float:
    return float((2.0 * a * b) / (a + b)) if (a + b) > 0 else 0.0


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """15 kutulu Expected Calibration Error (ECE) hesabı."""
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    accuracies = (predictions == labels).astype(np.float64)
    boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    if len(labels) == 0:
        return 0.0
    for i in range(n_bins):
        low, high = boundaries[i], boundaries[i + 1]
        in_bin = (confidences >= low) & (confidences <= high) if i == 0 else (confidences > low) & (confidences <= high)
        prop = in_bin.mean()
        if prop > 0:
            ece += abs(accuracies[in_bin].mean() - confidences[in_bin].mean()) * prop
    return float(ece)


def build_namespace(
    method_name: str,
    use_zebra: bool,
    eval_only: bool,
    eval_type: str,
    cli_args,
    device,
    pengi_obj,
    split_info: dict,
    ckpt_path: Path,
):
    return argparse.Namespace(
        method_name=method_name,
        use_zebra=use_zebra,
        save_model=not eval_only,
        save_model_path=str(ckpt_path.parent.parent),
        save_model_abs_path=str(ckpt_path),
        load_model_path=str(ckpt_path.parent.parent),
        load_model_abs_path=str(ckpt_path),
        source_model_dataset=None,
        eval_dataset="ESC50",
        dataset_root=str(cli_args.dataset_root),
        n_epochs=cli_args.n_epochs,
        start_epoch=0,
        freq_test_model=10,
        eval_last_epoch_only=True,
        spec_aug=False,
        batch_size=cli_args.batch_size,
        lr=cli_args.lr,
        seed=cli_args.seed,
        eval_only=eval_only,
        eval_type=eval_type,
        exp_name="ESC50",
        do_logging=False,
        prompt_prefix=cli_args.prompt_prefix,
        n_ctx=cli_args.n_ctx,
        ctx_dim=512 if method_name in ("coop", "cocoop") else 1024,
        num_shots=cli_args.num_shots,
        num_workers=cli_args.num_workers,
        resample=True,
        repeat=False,
        base_novel_all_classnames=split_info,
        device=device,
        process_audio_fn=pengi_obj.preprocess_audio,
    )


def evaluate_detailed(model, dataloader, device, classnames: list, run_args, compute_loss_fn):
    """Modeli değerlendirir; kayıp, doğruluk, F1, ECE, entropi, güven ve karışma çiftlerini döndürür."""
    model.eval()
    total_losses, ce_losses = [], []
    all_labels, all_preds, all_probs = [], [], []

    t0 = time.time()
    with torch.no_grad():
        for audio, label in dataloader:
            audio = audio.to(device).squeeze(1)
            label = label.to(device)
            logits = model(audio)

            loss = compute_loss_fn(logits, label, args=run_args)
            ce = F.cross_entropy(logits, label)
            probs = F.softmax(logits, dim=-1)

            total_losses.append(float(loss.item()))
            ce_losses.append(float(ce.item()))
            all_labels.extend(label.cpu().numpy().tolist())
            all_preds.extend(logits.argmax(dim=1).cpu().numpy().tolist())
            all_probs.append(probs.cpu().numpy())
    eval_sec = time.time() - t0

    y_true = np.asarray(all_labels, dtype=np.int64)
    y_pred = np.asarray(all_preds, dtype=np.int64)
    probs_np = np.concatenate(all_probs, axis=0).astype(np.float32)

    conf_np = probs_np.max(axis=1)
    entropy_np = -(probs_np * np.log(probs_np + 1e-8)).sum(axis=1)

    report = classification_report(
        y_true, y_pred, target_names=classnames, output_dict=True, zero_division=0
    )

    per_class = {}
    for cls in classnames:
        per_class[cls] = {
            "precision": round(float(report[cls]["precision"]), 4),
            "recall": round(float(report[cls]["recall"]), 4),
            "f1_score": round(float(report[cls]["f1-score"]), 4),
            "support": int(report[cls]["support"]),
        }

    ranked = sorted(per_class.items(), key=lambda kv: (kv[1]["recall"], kv[1]["f1_score"], kv[0]))
    top5_worst = [{"class": k, **v} for k, v in ranked[:5]]
    top5_best = [{"class": k, **v} for k, v in sorted(per_class.items(), key=lambda kv: (-kv[1]["recall"], -kv[1]["f1_score"], kv[0]))[:5]]

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(classnames))))
    confused = []
    for i in range(len(classnames)):
        row_sum = int(cm[i].sum())
        for j in range(len(classnames)):
            if i != j and cm[i, j] > 0:
                confused.append({
                    "true_class": classnames[i],
                    "predicted_class": classnames[j],
                    "count": int(cm[i, j]),
                    "rate_in_true_class": round(float(cm[i, j] / row_sum), 4) if row_sum > 0 else 0.0,
                })
    confused.sort(key=lambda d: (-d["count"], d["true_class"], d["predicted_class"]))

    metric_dict = {
        "accuracy": round(float(report["accuracy"]), 4),
        "f1_score": round(float(report["macro avg"]["f1-score"]), 4),
        "precision": round(float(report["macro avg"]["precision"]), 4),
        "recall": round(float(report["macro avg"]["recall"]), 4),
        "avg_loss": round(float(np.mean(total_losses)), 4),
        "ce_loss": round(float(np.mean(ce_losses)), 4),
        "mean_entropy": round(float(entropy_np.mean()), 4),
        "std_entropy": round(float(entropy_np.std()), 4),
        "mean_confidence": round(float(conf_np.mean()), 4),
        "std_confidence": round(float(conf_np.std()), 4),
        "ece": round(compute_ece(probs_np, y_true, n_bins=15), 4),
        "eval_time_sec": round(float(eval_sec), 2),
        "num_samples": int(len(y_true)),
        "num_classes": int(len(classnames)),
        "top5_best_classes": top5_best,
        "top5_worst_classes": top5_worst,
        "top10_confused_pairs": confused[:10],
        "per_class_metrics": per_class,
    }
    arrays = {"true": y_true, "pred": y_pred, "conf": conf_np, "entropy": entropy_np}
    return metric_dict, arrays


def train_prompt_model(
    method_name: str,
    use_zebra: bool,
    cli_args,
    device,
    pengi_obj,
    methods_mod,
    split_info: dict,
    ckpt_path: Path,
    FewShotDataset,
    get_model,
    compute_loss,
    entropy_loss,
    save_model,
):
    """Orijinal ZEBRA / CoOp / CoCoOp eğitim döngüsünü birebir çalıştırır ve epoch geçmişini kaydeder."""
    seed_everything(cli_args.seed)
    run_args = build_namespace(
        method_name=method_name,
        use_zebra=use_zebra,
        eval_only=False,
        eval_type="base",
        cli_args=cli_args,
        device=device,
        pengi_obj=pengi_obj,
        split_info=split_info,
        ckpt_path=ckpt_path,
    )
    train_dataset = FewShotDataset(
        run_args.dataset_root,
        split="train",
        num_shots=run_args.num_shots,
        repeat=run_args.repeat,
        process_audio_fn=run_args.process_audio_fn,
        resample=run_args.resample,
        classnames=list(split_info["base"]),
    )
    run_args.classnames = train_dataset.classnames
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=run_args.batch_size, shuffle=True, num_workers=run_args.num_workers
    )

    model = get_model(run_args, pengi_obj, methods_mod).to(device)
    optimizer = torch.optim.SGD(model.prompt_learner.parameters(), lr=run_args.lr, momentum=0.9)

    trainable_params = sum(p.numel() for p in model.prompt_learner.parameters() if p.requires_grad)
    print(f"[EĞİTİM] {method_name.upper()} | use_zebra={use_zebra} | Öğrenilebilir parametre: {trainable_params:,}")

    history = []
    t_total_start = time.time()
    for epoch in tqdm(range(run_args.n_epochs), desc=f"Train {method_name}{'+ZEBRA' if use_zebra else ''}"):
        t_ep = time.time()
        model.train()
        ep_losses, ep_ce, ep_ent = [], [], []
        y_true_ep, y_pred_ep = [], []

        for audio, label in train_loader:
            audio = audio.to(device).squeeze(1)
            label = label.to(device)

            logits = model(audio)
            loss = compute_loss(logits, label, args=run_args)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            ep_losses.append(float(loss.item()))
            with torch.no_grad():
                ep_ce.append(float(F.cross_entropy(logits, label).item()))
                ep_ent.append(float(entropy_loss(logits).item()))
                y_true_ep.extend(label.cpu().numpy().tolist())
                y_pred_ep.extend(logits.argmax(dim=1).cpu().numpy().tolist())

        ep_acc = float(np.mean(np.array(y_true_ep) == np.array(y_pred_ep)))
        rec = {
            "epoch": epoch + 1,
            "train_loss": round(float(np.mean(ep_losses)), 4),
            "train_ce_loss": round(float(np.mean(ep_ce)), 4),
            "train_entropy": round(float(np.mean(ep_ent)), 4),
            "train_acc": round(ep_acc, 4),
            "epoch_time_sec": round(float(time.time() - t_ep), 2),
        }
        history.append(rec)
        if (epoch + 1) % 10 == 0 or epoch == 0 or epoch == run_args.n_epochs - 1:
            print(
                f"  Epoch {epoch+1:02d}/{run_args.n_epochs} | "
                f"loss={rec['train_loss']:.4f} | ce={rec['train_ce_loss']:.4f} | "
                f"H(p)={rec['train_entropy']:.4f} | acc={rec['train_acc']*100:.2f}% | "
                f"{rec['epoch_time_sec']:.1f}s"
            )

    train_time_sec = round(float(time.time() - t_total_start), 2)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    save_model(run_args, model, str(ckpt_path))
    print(f"[KAYDEDİLDİ] {ckpt_path} ({ckpt_path.stat().st_size / 1024:.1f} KB) | Toplam süre: {train_time_sec:.1f} s\n")

    del model, optimizer, train_loader, train_dataset
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return history, train_time_sec, int(trainable_params)


def main():
    parser = argparse.ArgumentParser(description="ZEBRA ESC-50 sistematik deney koşucusu.")
    parser.add_argument("--dataset_root", type=str, default="data")
    parser.add_argument("--results_dir", type=str, default="results")
    parser.add_argument("--n_epochs", type=int, default=50)
    parser.add_argument("--num_shots", type=int, default=16)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--eval_batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--n_ctx", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num_workers", type=int, default=(0 if os.name == "nt" else 2))
    parser.add_argument("--prompt_prefix", type=str, default="The is a recording of ")
    parser.add_argument("--run_cocoop", action="store_true", help="CoCoOp ve CoCoOp+ZEBRA deneylerini de çalıştır")
    parser.add_argument("--skip_plots", action="store_true", help="Grafik üretimini atla")
    cli_args = parser.parse_args()

    results_dir = Path(cli_args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    ckpt_root = results_dir / "checkpoints"
    logs_root = results_dir / "logs" / "testing"
    split_json = REPO_ROOT / "scripts" / "base-novel-classes" / "ESC50_BaseNovelClassnames.json"

    with open(split_json, "r", encoding="utf-8") as f:
        split_info = json.load(f)

    # Orijinal ZEBRA & PENGI modüllerini bir kez yükle
    import transformers
    import librosa
    import methods
    from pengi import pengi
    from utils.dataset import FewShotDataset
    from utils.utils import get_model, compute_loss, entropy_loss, save_model, load_model, save_scores

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"[CİHAZ] {device} ({gpu_name})")

    experiments = [
        ("zeroshot", "zeroshot", False, "Zero-Shot Baseline (PENGI, ZEBRA kapalı)"),
        ("zeroshot_zebra", "zeroshot", True, "Zero-Shot + ZEBRA Bayrağı (sadece entropi kaybı ölçümü)"),
        ("coop", "coop", False, "Few-Shot CoOp Baseline (ZEBRA kapalı)"),
        ("coop_zebra", "coop", True, "Few-Shot CoOp + ZEBRA (logit füzyon + entropi düzenlileştirme)"),
    ]
    if cli_args.run_cocoop:
        experiments.extend([
            ("cocoop", "cocoop", False, "Few-Shot CoCoOp Baseline (ZEBRA kapalı)"),
            ("cocoop_zebra", "cocoop", True, "Few-Shot CoCoOp + ZEBRA"),
        ])

    all_metrics = {}
    training_history = {}
    train_times = {}
    param_counts = {}
    npz_store = {}
    csv_rows = []
    per_class_rows = []

    for exp_key, method_name, use_zebra, desc in experiments:
        print("=" * 72)
        print(f"DENEY: {exp_key} — {desc}")
        print("=" * 72)

        suffix = "-ZEBRA" if use_zebra else ""
        ckpt_path = ckpt_root / method_name / f"ESC50-SEED{cli_args.seed}{suffix}.pth"

        if method_name != "zeroshot":
            hist, t_train, n_params = train_prompt_model(
                method_name, use_zebra, cli_args, device, pengi, methods, split_info, ckpt_path,
                FewShotDataset, get_model, compute_loss, entropy_loss, save_model
            )
            training_history[exp_key] = hist
            train_times[exp_key] = t_train
            param_counts[exp_key] = n_params
        else:
            train_times[exp_key] = 0.0
            param_counts[exp_key] = 0

        all_metrics[exp_key] = {}
        for eval_type in ("base", "novel", "all"):
            seed_everything(cli_args.seed)
            run_args = build_namespace(
                method_name=method_name,
                use_zebra=use_zebra,
                eval_only=True,
                eval_type=eval_type,
                cli_args=cli_args,
                device=device,
                pengi_obj=pengi,
                split_info=split_info,
                ckpt_path=ckpt_path,
            )
            test_ds = FewShotDataset(
                run_args.dataset_root,
                split="test",
                num_shots=-1,
                repeat=False,
                process_audio_fn=run_args.process_audio_fn,
                resample=True,
                classnames=list(split_info[eval_type]),
            )
            run_args.classnames = test_ds.classnames
            test_loader = torch.utils.data.DataLoader(
                test_ds, batch_size=cli_args.eval_batch_size, shuffle=False, num_workers=cli_args.num_workers
            )

            model = get_model(run_args, pengi, methods).to(device)
            if method_name != "zeroshot":
                load_model(run_args, model)

            m_dict, arrs = evaluate_detailed(model, test_loader, device, test_ds.classnames, run_args, compute_loss)
            all_metrics[exp_key][eval_type] = m_dict

            for ak, av in arrs.items():
                npz_store[f"{exp_key}__{eval_type}__{ak}"] = av

            # Orijinal repo formatında JSON log
            log_dir = logs_root / method_name
            log_dir.mkdir(parents=True, exist_ok=True)
            log_json = log_dir / f"ESC50-SEED{cli_args.seed}-{eval_type.upper()}{suffix}.json"
            save_scores(
                cli_args.seed, -1,
                m_dict["accuracy"], m_dict["f1_score"], m_dict["precision"], m_dict["recall"], m_dict["avg_loss"],
                str(log_json),
            )

            csv_rows.append({
                "method": exp_key,
                "method_base": method_name,
                "use_zebra": use_zebra,
                "split": eval_type,
                "num_classes": m_dict["num_classes"],
                "num_samples": m_dict["num_samples"],
                "accuracy": m_dict["accuracy"],
                "f1_score": m_dict["f1_score"],
                "precision": m_dict["precision"],
                "recall": m_dict["recall"],
                "avg_loss": m_dict["avg_loss"],
                "ce_loss": m_dict["ce_loss"],
                "mean_entropy": m_dict["mean_entropy"],
                "mean_confidence": m_dict["mean_confidence"],
                "ece": m_dict["ece"],
                "train_time_sec": train_times[exp_key],
                "eval_time_sec": m_dict["eval_time_sec"],
                "trainable_params": param_counts[exp_key],
            })

            for cls_name, cls_vals in m_dict["per_class_metrics"].items():
                per_class_rows.append({
                    "method": exp_key,
                    "use_zebra": use_zebra,
                    "split": eval_type,
                    "classname": cls_name,
                    **cls_vals,
                })

            print(
                f"  [{exp_key} | {eval_type.upper():<5}] "
                f"Acc={m_dict['accuracy']*100:6.2f}% | F1={m_dict['f1_score']*100:6.2f}% | "
                f"Loss={m_dict['avg_loss']:.4f} | CE={m_dict['ce_loss']:.4f} | "
                f"H(p)={m_dict['mean_entropy']:.4f} | ECE={m_dict['ece']:.4f}"
            )

            del model, test_loader, test_ds
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    summary_table = []
    for exp_key, method_name, use_zebra, desc in experiments:
        b = all_metrics[exp_key]["base"]
        n = all_metrics[exp_key]["novel"]
        a = all_metrics[exp_key]["all"]
        hm_acc = round(harmonic_mean(b["accuracy"], n["accuracy"]), 4)
        hm_f1 = round(harmonic_mean(b["f1_score"], n["f1_score"]), 4)
        gap_acc = round(b["accuracy"] - n["accuracy"], 4)
        summary_table.append({
            "method": exp_key,
            "description": desc,
            "use_zebra": use_zebra,
            "base_acc": b["accuracy"],
            "novel_acc": n["accuracy"],
            "all_acc": a["accuracy"],
            "harmonic_mean_acc": hm_acc,
            "base_novel_gap_acc": gap_acc,
            "base_f1": b["f1_score"],
            "novel_f1": n["f1_score"],
            "all_f1": a["f1_score"],
            "harmonic_mean_f1": hm_f1,
            "base_avg_loss": b["avg_loss"],
            "novel_avg_loss": n["avg_loss"],
            "all_avg_loss": a["avg_loss"],
            "base_ece": b["ece"],
            "novel_ece": n["ece"],
            "base_entropy": b["mean_entropy"],
            "novel_entropy": n["mean_entropy"],
            "train_time_sec": train_times[exp_key],
            "trainable_params": param_counts[exp_key],
        })

    # CSV satırlarına Harmonic Mean sütunu ekle
    hm_lookup = {r["method"]: r["harmonic_mean_acc"] for r in summary_table}
    for row in csv_rows:
        row["harmonic_mean_acc"] = hm_lookup[row["method"]]

    full_summary = {
        "project": {
            "university": "Bursa Teknik Üniversitesi",
            "course": "EEM5006 Sayısal Ses İşleme (Prof. Dr. Cemal Hanilçi)",
            "student": "Türkay Ahmetoğulları (26434981015)",
            "paper": "ZEBRA: Zero-Shot Entropy-Regularized Prompt Learning for Base-to-Novel Generalization in Audio-Language Models (Interspeech 2026, arXiv:2606.31587)",
            "dataset": "ESC-50 (Fold 1-4 train, Fold 5 test; 25 Base / 25 Novel)",
        },
        "experiment_config": {
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "device": str(device),
            "gpu_name": gpu_name,
            "python_version": sys.version.split()[0],
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
            "librosa_version": librosa.__version__,
            "numpy_version": np.__version__,
            "seed": cli_args.seed,
            "n_epochs": cli_args.n_epochs,
            "num_shots": cli_args.num_shots,
            "batch_size": cli_args.batch_size,
            "lr": cli_args.lr,
            "optimizer": "SGD (momentum=0.9)",
            "n_ctx": cli_args.n_ctx,
            "prompt_prefix": cli_args.prompt_prefix,
            "lambda_zs": 0.5,
            "lambda_pr": 0.5,
            "entropy_weight": 0.05,
        },
        "summary_table": summary_table,
        "methods": all_metrics,
        "paper_reference_esc50": PAPER_REFERENCE_ESC50,
    }

    with open(results_dir / "metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(full_summary, f, indent=2, ensure_ascii=False)
    pd.DataFrame(csv_rows).to_csv(results_dir / "metrics_summary.csv", index=False)
    pd.DataFrame(per_class_rows).to_csv(results_dir / "per_class_report.csv", index=False)
    with open(results_dir / "training_history.json", "w", encoding="utf-8") as f:
        json.dump(training_history, f, indent=2, ensure_ascii=False)
    np.savez_compressed(results_dir / "predictions_summary.npz", **npz_store)

    print("\n================ ÖZET TABLO (GERÇEK SONUÇLAR) ================")
    df_disp = pd.DataFrame(summary_table)[
        ["method", "base_acc", "novel_acc", "all_acc", "harmonic_mean_acc", "base_novel_gap_acc", "base_ece", "novel_ece", "train_time_sec"]
    ]
    print(df_disp.to_string(index=False))
    print("==============================================================\n")

    if not cli_args.skip_plots:
        from scripts.plot_results import generate_all_figures
        generate_all_figures(results_dir, Path(cli_args.dataset_root), split_json)


if __name__ == "__main__":
    main()
