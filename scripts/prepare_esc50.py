#!/usr/bin/env python3
"""
ESC-50 Veri Seti Hazırlama Betiği (ZEBRA / PENGI Uyumlu)
--------------------------------------------------------
Orijinal ESC-50 deposundaki (https://github.com/karolpiczak/ESC-50)
`meta/esc50.csv` dosyasını okuyarak ZEBRA kod tabanının beklediği formatta
`data/train.csv` (fold 1-4, 1600 kayıt) ve `data/test.csv` (fold 5, 400 kayıt)
dosyalarını üretir.

Dönüşümler:
  - `category` -> `classname`
  - Sınıf adlarındaki `_` karakterleri boşluğa (` `) çevrilir
  - `path` sütunu `audios/<filename>` biçiminde oluşturulur
  - `audio/*.wav` dosyaları `data/audios/` altına bağlanır (symlink veya kopya)
  - Üretilen 50 sınıf adı `scripts/base-novel-classes/ESC50_BaseNovelClassnames.json`
    ile birebir doğrulanır.

Kullanım:
  python scripts/prepare_esc50.py --download --output_dir data
  python scripts/prepare_esc50.py --esc50_dir /path/to/ESC-50-master --output_dir data
"""

import argparse
import json
import os
import shutil
import urllib.request
import zipfile
from pathlib import Path
import pandas as pd


ESC50_ZIP_URL = "https://github.com/karolpiczak/ESC-50/archive/refs/heads/master.zip"


def download_esc50(download_dir: Path) -> Path:
    """ESC-50 veri setini resmi GitHub reposundan ZIP olarak indirir ve açar."""
    download_dir.mkdir(parents=True, exist_ok=True)
    extracted_dir = download_dir / "ESC-50-master"
    if (extracted_dir / "meta" / "esc50.csv").is_file() and (extracted_dir / "audio").is_dir():
        print(f"[BİLGİ] ESC-50 zaten mevcut: {extracted_dir}")
        return extracted_dir

    zip_path = download_dir / "ESC-50-master.zip"
    if not zip_path.is_file() or zip_path.stat().st_size < 100_000_000:
        print(f"[İNDİRİLİYOR] {ESC50_ZIP_URL} -> {zip_path}")
        urllib.request.urlretrieve(ESC50_ZIP_URL, zip_path)
        print(f"[TAMAM] İndirilen boyut: {zip_path.stat().st_size / (1024**2):.1f} MB")

    print(f"[AÇILIYOR] {zip_path} -> {download_dir}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(download_dir)

    if not (extracted_dir / "meta" / "esc50.csv").is_file():
        raise FileNotFoundError(f"Beklenen meta/esc50.csv bulunamadı: {extracted_dir}")
    return extracted_dir


def link_or_copy_audios(src_audio_dir: Path, dst_audio_dir: Path, copy_files: bool = False) -> int:
    """ESC-50 `audio/` klasörünü `data/audios/` olarak bağlar veya kopyalar."""
    wav_files = sorted(src_audio_dir.glob("*.wav"))
    if len(wav_files) == 0:
        raise FileNotFoundError(f"WAV dosyası bulunamadı: {src_audio_dir}")

    if dst_audio_dir.is_symlink():
        if dst_audio_dir.resolve() == src_audio_dir.resolve():
            return len(wav_files)
        dst_audio_dir.unlink()

    if dst_audio_dir.exists() and len(list(dst_audio_dir.glob("*.wav"))) == len(wav_files):
        return len(wav_files)

    if not copy_files and os.name != "nt":
        try:
            dst_audio_dir.symlink_to(src_audio_dir.resolve(), target_is_directory=True)
            print(f"[BİLGİ] Sembolik bağ oluşturuldu: {dst_audio_dir} -> {src_audio_dir.resolve()}")
            return len(wav_files)
        except OSError:
            pass

    dst_audio_dir.mkdir(parents=True, exist_ok=True)
    for wav in wav_files:
        target = dst_audio_dir / wav.name
        if not target.exists():
            shutil.copy2(wav, target)
    print(f"[BİLGİ] {len(wav_files)} WAV dosyası kopyalandı: {dst_audio_dir}")
    return len(wav_files)


def prepare_esc50(
    esc50_dir: Path,
    output_dir: Path,
    split_json_path: Path,
    test_fold: int = 5,
    copy_files: bool = False,
) -> dict:
    """meta/esc50.csv -> data/train.csv (fold 1-4) ve data/test.csv (fold 5) dönüşümünü yapar."""
    meta_csv = esc50_dir / "meta" / "esc50.csv"
    src_audio_dir = esc50_dir / "audio"
    if not meta_csv.is_file():
        raise FileNotFoundError(f"meta/esc50.csv bulunamadı: {meta_csv}")
    if not src_audio_dir.is_dir():
        raise FileNotFoundError(f"audio/ klasörü bulunamadı: {src_audio_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    dst_audio_dir = output_dir / "audios"
    n_wavs = link_or_copy_audios(src_audio_dir, dst_audio_dir, copy_files=copy_files)

    df_meta = pd.read_csv(meta_csv)
    required_cols = {"filename", "fold", "category"}
    if not required_cols.issubset(df_meta.columns):
        raise ValueError(f"Eksik sütunlar: {required_cols - set(df_meta.columns)}")

    # ZEBRA uyumluluk dönüşümü: category -> classname ve '_' -> ' '
    df_out = pd.DataFrame({
        "path": df_meta["filename"].apply(lambda fn: f"audios/{fn}"),
        "classname": df_meta["category"].astype(str).str.replace("_", " ", regex=False).str.strip(),
        "fold": df_meta["fold"].astype(int),
        "filename": df_meta["filename"].astype(str),
    })

    # Sınıf isimlerini orijinal ZEBRA Base-Novel JSON bölünmesiyle doğrula
    with open(split_json_path, "r", encoding="utf-8") as f:
        split_info = json.load(f)

    expected_all = set(split_info["all"])
    actual_all = set(df_out["classname"].unique().tolist())
    if expected_all != actual_all:
        missing = sorted(expected_all - actual_all)
        extra = sorted(actual_all - expected_all)
        raise AssertionError(
            f"Sınıf adları ESC50_BaseNovelClassnames.json ile uyuşmuyor!\n"
            f"Eksik: {missing}\nFazla: {extra}"
        )

    train_df = df_out[df_out["fold"] != test_fold].reset_index(drop=True)
    test_df = df_out[df_out["fold"] == test_fold].reset_index(drop=True)

    train_csv_path = output_dir / "train.csv"
    test_csv_path = output_dir / "test.csv"
    train_df.to_csv(train_csv_path, index=False)
    test_df.to_csv(test_csv_path, index=False)

    # Opsiyonel olarak orijinal repo `csv_files/` yapısını da doldur
    csv_files_dir = output_dir / "csv_files"
    csv_files_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(csv_files_dir / "train.csv", index=False)
    test_df.to_csv(csv_files_dir / "test.csv", index=False)

    # Tüm ses dosyalarının diskte var olduğunu doğrula
    missing_files = [p for p in df_out["path"] if not (output_dir / p).is_file()]
    if missing_files:
        raise FileNotFoundError(f"{len(missing_files)} ses dosyası eksik! İlk 5: {missing_files[:5]}")

    base_set = set(split_info["base"])
    novel_set = set(split_info["novel"])
    stats = {
        "total_wavs": n_wavs,
        "total_classes": len(actual_all),
        "base_classes": len(base_set),
        "novel_classes": len(novel_set),
        "train_samples_all": int(len(train_df)),
        "train_samples_base": int(train_df["classname"].isin(base_set).sum()),
        "test_samples_all": int(len(test_df)),
        "test_samples_base": int(test_df["classname"].isin(base_set).sum()),
        "test_samples_novel": int(test_df["classname"].isin(novel_set).sum()),
        "train_folds": sorted(train_df["fold"].unique().tolist()),
        "test_fold": int(test_fold),
    }

    print("\n================ ESC-50 HAZIRLIK ÖZETİ ================")
    for k, v in stats.items():
        print(f"  {k:<22}: {v}")
    print(f"  train.csv             : {train_csv_path}")
    print(f"  test.csv              : {test_csv_path}")
    print("=======================================================\n")
    return stats


def main():
    parser = argparse.ArgumentParser(description="ESC-50 veri setini ZEBRA formatına hazırlar.")
    parser.add_argument("--esc50_dir", type=str, default=None, help="İndirilmiş ESC-50 kök klasörü (meta/ ve audio/ içeren)")
    parser.add_argument("--download", action="store_true", help="ESC-50 veri setini GitHub'dan otomatik indir")
    parser.add_argument("--download_dir", type=str, default="data_raw", help="İndirilen arşivin çıkarılacağı klasör")
    parser.add_argument("--output_dir", type=str, default="data", help="train.csv, test.csv ve audios/ hedef klasörü")
    parser.add_argument(
        "--split_json",
        type=str,
        default="scripts/base-novel-classes/ESC50_BaseNovelClassnames.json",
        help="Orijinal ZEBRA Base-Novel sınıf bölünmesi JSON dosyası",
    )
    parser.add_argument("--test_fold", type=int, default=5, help="Test katmanı (varsayılan: 5; eğitim: 1-4)")
    parser.add_argument("--copy", action="store_true", help="Symlink yerine WAV dosyalarını kopyala")
    args = parser.parse_args()

    if args.esc50_dir is not None:
        esc50_dir = Path(args.esc50_dir)
    elif args.download:
        esc50_dir = download_esc50(Path(args.download_dir))
    else:
        raise ValueError("Lütfen `--esc50_dir <yol>` belirtin veya `--download` bayrağını kullanın.")

    prepare_esc50(
        esc50_dir=esc50_dir,
        output_dir=Path(args.output_dir),
        split_json_path=Path(args.split_json),
        test_fold=args.test_fold,
        copy_files=args.copy,
    )


if __name__ == "__main__":
    main()
