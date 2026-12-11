# ZEBRA: Ses-Dil Modellerinde Base-to-Novel Genelleme için Sıfır Örnekli Entropi Düzenlileştirmeli İstem Öğrenme

**Bursa Teknik Üniversitesi — EEM5006 Sayısal Ses İşleme (Yüksek Lisans Final Projesi)**

| Bilgi | Detay |
| :--- | :--- |
| **Üniversite / Enstitü** | Bursa Teknik Üniversitesi — Elektrik-Elektronik Mühendisliği Anabilim Dalı |
| **Ders / Öğretim Üyesi** | EEM5006 Sayısal Ses İşleme — Prof. Dr. Cemal Hanilçi |
| **Öğrenci / Numara** | Türkay Ahmetoğulları — `26434981015` |
| **Temel Alınan Makale** | *ZEBRA: Zero-Shot Entropy-Regularized Prompt Learning for Base-to-Novel Generalization in Audio-Language Models* (Asif Hanif & Mohammad Yaqub, **Interspeech 2026**, [arXiv:2606.31587](https://arxiv.org/abs/2606.31587)) |
| **Orijinal GitHub Reposu** | [asif-hanif/zebra](https://github.com/asif-hanif/zebra) (MIT Lisansı) |
| **Veri Seti** | [ESC-50](https://github.com/karolpiczak/ESC-50) (50 çevresel ses sınıfı, 2000 kayıt, 5 s, 44.1 kHz) |
| **Ön-Eğitimli Model** | [PENGI (`base.pth`, 2.2 GB)](https://zenodo.org/records/8387083/files/base.pth) — HTS-AT ses kodlayıcı + CLIP metin kodlayıcı |

---

## English Summary

This repository provides a clean, reproducible, modern-PyTorch-compatible reproduction of **ZEBRA** (*Interspeech 2026*, Hanif & Yaqub) evaluated on the **ESC-50** environmental sound classification dataset under the **Base-to-Novel** generalization protocol (25 seen *base* classes for 16-shot prompt learning, 25 unseen *novel* classes for zero-shot transfer). All original equations, architectures, hyperparameters ($\lambda_{\text{zs}} = 0.5$, $\lambda_{\text{pr}} = 0.5$, entropy regularization weight $0.05$, `SGD` with `lr=0.05`, `momentum=0.9`), and the exact Base/Novel class split from [`asif-hanif/zebra`](https://github.com/asif-hanif/zebra) are preserved **verbatim**; only minimal compatibility patches for modern Python, PyTorch 2.x, `torchaudio`, `transformers` (4.35+ / 5.x), `pandas`, and `numpy` 2.x are applied and explicitly documented below. Includes a one-click Google Colab notebook (`ZEBRA_Colab_Experiments.ipynb`) with systematic evaluation, 300 DPI Turkish figures, and an interactive live demo.

---

## 1. Proje Özeti ve Yöntem

Ses-Dil Modelleri (*Audio-Language Models*, ALM), önceden eğitilmiş ses ve metin kodlayıcılarını ortak bir gömme uzayında hizalayarak güçlü **Sıfır Örnekli Öğrenme (*Zero-Shot Learning*)** başarımı sunar. **İstem Öğrenme (*Prompt Learning*)** yöntemleri (örn. CoOp, CoCoOp), az sayıda etiketli örnekle (*Few-Shot Learning*) yalnızca küçük bir bağlam vektörünü ($\varphi$) güncelleyerek eğitimde görülen **Temel (*Base*)** sınıflarda doğruluğu belirgin biçimde artırır; ancak bu uyarlama, eğitimde hiç görülmemiş **Yeni (*Novel*)** sınıflara genellemeyi bozarak **Base-to-Novel genelleme açığına** yol açar.

**ZEBRA**, mevcut istem öğrenme yöntemlerinin üzerine **hiçbir ek öğrenilebilir parametre eklemeden** (*plug-and-play*) iki tamamlayıcı mekanizma uygular:

1. **Sıfır Örnekli Logit Füzyonu (*Zero-Shot Logit Fusion*):**
   $$f_{\text{zebra}}(\mathbf{x}; \varphi) = \lambda_{\text{zs}} \cdot f_{\text{zs}}(\mathbf{x}) + \lambda_{\text{pr}} \cdot f_{\text{pr}}(\mathbf{x}; \varphi), \quad \lambda_{\text{zs}} = 0.5,\ \lambda_{\text{pr}} = 0.5$$
2. **Öz-Entropi Düzenlileştirmesi (*Self-Entropy Regularization*):**
   $$\mathcal{L}_{\text{ent}}(\mathbf{p}) = -\sum_{i=1}^{c} p_i(\mathbf{x}) \log p_i(\mathbf{x}), \qquad \mathcal{L}_{\text{zebra}}(\mathbf{x}, y; \varphi) = \mathcal{L}_{\text{ce}}(f_{\text{zebra}}, y) - 0.05 \cdot \mathcal{L}_{\text{ent}}\big(\text{softmax}(f_{\text{zebra}})\big)$$

> **Önemli Bilimsel Not (`zeroshot --use_zebra`):** Makale Denklem (3)'te görüldüğü üzere ZEBRA, bir istem öğrenme dalının ($f_{\text{pr}}$) üzerine takılır. Saf `zeroshot` değerlendirmesinde $f_{\text{pr}}$ bulunmadığından `--use_zebra` bayrağı logit ve tahminleri (Accuracy/F1) değiştirmez; yalnızca `utils/utils.py` içindeki `compute_loss` aracılığıyla entropi düzenlileştirmeli kaybı ($\mathcal{L}_{\text{ce}} - 0.05\,\mathcal{L}_{\text{ent}}$) hesaplar. ZEBRA'nın gerçek Base-to-Novel genelleme kazanımı **CoOp (ZEBRA kapalı)** ile **CoOp + ZEBRA (ZEBRA açık)** (ve isteğe bağlı olarak **CoCoOp** vs **CoCoOp + ZEBRA**) karşılaştırmasında ortaya çıkar.

> **Prompt Şablonu Notu:** Orijinal `asif-hanif/zebra` reposunda `utils/utils.py` dosyası varsayılan şablon olarak `"The is a recording of "` dizesini kullanmaktadır (makalede *"This is a recording of {CLASS NAME}"* yazılmaktadır). Orijinal kodla tam yeniden üretilebilirlik (*reproducibility*) sağlamak amacıyla varsayılan değer değiştirilmeden korunmuş, istenirse `--prompt_prefix` argümanıyla değiştirilebilir bırakılmıştır.

---

## 2. Orijinal Repoya Uygulanan Uyumluluk Yamaları

Orijinal repo `torch==1.11.0` ve `transformers==4.28.1` (Python 3.8) ortamı için geliştirilmiştir. **Yöntem, kayıp fonksiyonu, mimari ve hiperparametreler kesinlikle değiştirilmeden** yalnızca güncel Python 3.10–3.12 / PyTorch 2.x / Google Colab ortamında sorunsuz çalışması için aşağıdaki minimum yamalar uygulanmıştır (kod içinde `[COMPAT PATCH #1..#15]` etiketleriyle işaretlidir):

| # | Dosya | Sorun (Güncel Sürüm) | Uygulanan Minimum Düzeltme |
| :-: | :--- | :--- | :--- |
| 1 | `methods/encoders.py` | `transformers >= 4.35` sürümlerinde `modeling_clip._expand_mask` kaldırıldı (`ImportError`). | `try/except ImportError` ile birebir aynı 2D → 4D toplamsal maske genişletici `_expand_mask` eklendi. |
| 2 | `methods/encoders.py` | `CLIPTextTransformer._build_causal_attention_mask` kaldırıldı (`AttributeError`). | `hasattr` kontrolü ile üst-üçgen `finfo(dtype).min` nedensel maske üreticisi `_build_causal_attention_mask` eklendi. |
| 3 | `methods/encoders.py` | `transformers >= 4.36` varsayılan SDPA dikkat mekanizması 4D açık maskelerle sürüm farkı oluşturabiliyor. | CLIP metin kodlayıcısı `attn_implementation="eager"` ile (eski sürümler için `TypeError` yedekli) yüklenir. |
| 4 | `methods/encoders.py` | `transformers` 4.x/5.x arasında `CLIPEncoder.forward` parametre ve `position_ids` cihaz/varlık farkları. | `inspect.signature` ile `causal_attention_mask` desteği denetlenir; gerekirse tek 4D maske birleştirilir (`clamp` ile taşmasız). |
| 5 | `pengi/wrapper.py` | Kullanılmayan `importlib_resources` içe aktarımı eksik pakette hata verir. | Standart kütüphane `importlib.resources` yedeği eklendi. |
| 6 | `pengi/wrapper.py` | PyTorch ≥ 2.6 `torch.load` varsayılanı `weights_only=True` (`WeightsUnpicklingError`); ayrıca `strict=True` CLIP `position_ids` / GPT-2 `attn.bias` nedeniyle hata verdiğinde orijinal `except` bloğu `module.` olmayan anahtarlardan da `k[7:]` kesiyordu. | `weights_only=False` (`TypeError` yedekli), yalnızca gerçekten `module.` ile başlayan anahtarlarda önek kırpma ve `load_state_dict(..., strict=False)` + eksik/beklenmeyen anahtar raporlaması eklendi. |
| 7 | `pengi/wrapper.py` | `torchaudio >= 2.9` varsayılan `torchcodec` arka ucu FFmpeg/codec hatası verebiliyor. | `soundfile` tabanlı güvenli WAV okuma (`torchaudio.load` yedekli) ve çok kanallı sesler için mono ortalaması eklendi. |
| 8 | `pengi/wrapper.py` | `transformers >= 5.0` sürümlerinde `tokenizer.encode_plus(...)` kaldırıldı. | Doğrudan `tokenizer(..., padding='max_length', truncation=True, return_tensors='pt')` çağrısına uyarlandı. |
| 9 | `pengi/models/htsat.py` | NumPy 2.x'te kullanılmayan `from numpy.core.fromnumeric import clip, reshape` uyarı/hata üretir. | Kullanılmayan içe aktarım kaldırıldı. |
| 10 | `pengi/models/htsat.py` | PyTorch 2.x `torch.meshgrid` `indexing` uyarısı. | Eski varsayılanla birebir aynı olan `indexing='ij'` açıkça verildi (`TypeError` yedekli). |
| 11 | `methods/{zeroshot,coop,cocoop}.py` | Kalıcı olmayan (*non-persistent*) tampon farklılıklarına karşı koruma. | Kodlayıcı ağırlık aktarımına `strict=False` eklendi. |
| 12 | `utils/dataset.py` | Pandas ≥ 2.1/3.x boş `DataFrame` üzerine `pd.concat` uyarısı. | Dilimler listede toplanıp tek seferde `pd.concat(..., ignore_index=True)` yapılır (örnekleme sırası ve RNG tüketimi aynıdır). |
| 13 | `utils/utils.py` | Colab'da 2 CPU çekirdeği için `num_workers=4` uyarısı; Windows'ta `spawn` pickle hatası. | `--num_workers` argümanı eklendi (Linux/Colab varsayılan `2`, Windows varsayılan `0`). |
| 14 | `utils/utils.py` | `load_model` içinde PyTorch ≥ 2.6 `weights_only` ve GPU→CPU yükleme hatası. | `map_location=args.device` ve `weights_only=False` (`TypeError` yedekli) eklendi. |
| 15 | `utils/utils.py` & `main.py` | `os.mkdir` üst dizin hatası, `classification_report` sıfır bölme uyarısı, Windows yol ayracı, `timeit` saat yazım hatası. | `os.makedirs(..., exist_ok=True)`, `zero_division=0`, `os.path.basename(os.path.normpath(...))` ve `hours[0]` düzeltildi. |

---

## 3. Klasör Yapısı

```text
github_repo/
├── .gitignore                                 # base.pth, data/, *.wav, venv/, __pycache__/ hariç tutulur
├── LICENSE                                    # Orijinal MIT Lisansı (Asif Hanif, 2026)
├── README.md                                  # Proje dokümantasyonu (TR + EN özet)
├── requirements.txt                           # Çakışmasız güncel PyTorch bağımlılıkları
├── ZEBRA_Colab_Experiments.ipynb              # Google Colab T4 tek tık ("Run All") deney ve canlı demo
├── main.py                                    # Orijinal eğitim/değerlendirme giriş noktası
├── methods/
│   ├── __init__.py                            # ZeroShot, COOP, COCOOP dışa aktarımları
│   ├── zeroshot.py                            # Zero-Shot PENGI taban çizgisi
│   ├── coop.py                                # CoOp istem öğrenme + ZEBRA logit füzyonu
│   ├── cocoop.py                              # CoCoOp koşullu istem öğrenme + ZEBRA logit füzyonu
│   └── encoders.py                            # HTS-AT ses kodlayıcı + yamalı CLIP metin kodlayıcı
├── pengi/
│   ├── __init__.py                            # PENGI sarmalayıcı başlatıcı
│   ├── wrapper.py                             # Yamalı PENGI arayüzü (soundfile, strict=False, tokenizer)
│   ├── configs/
│   │   ├── base.yml                           # PENGI temel konfigürasyonu (44.1 kHz, 64 mel, 7 s)
│   │   └── base_no_text_enc.yml               # Alternatif konfigürasyon
│   └── models/
│       ├── __init__.py
│       ├── audio.py                           # HTS-AT fabrika fonksiyonu
│       ├── config.py                          # HTS-AT hiperparametreleri
│       ├── decoder.py                         # GPT-2 çözücü (ZEBRA'da sınıflandırma için kullanılmaz)
│       ├── htsat.py                           # Hierarchical Token-Semantic Audio Transformer
│       └── pengi.py                           # PENGI ana model sınıfı
├── utils/
│   ├── __init__.py
│   ├── dataset.py                             # FewShotDataset ve K-shot örnekleme
│   ├── trainer.py                             # Orijinal eğitim ve değerlendirme döngüleri
│   └── utils.py                               # CLI argümanları, kayıplar (compute_loss, entropy_loss), metrikler
└── scripts/
    ├── prepare_esc50.py                       # ESC-50 meta/esc50.csv -> data/train.csv & data/test.csv
    ├── run_esc50_experiments.py               # Sistematik deney koşucu (JSON/CSV/NPZ/ECE/HM çıktıları)
    ├── plot_results.py                        # 300 DPI Türkçe akademik grafik üretici
    ├── base-novel-classes/
    │   ├── ESC50_BaseNovelClassnames.json     # Orijinal 25 Base / 25 Novel / 50 All sınıf bölünmesi
    │   └── get_base_novel_classes.py          # Orijinal sınıf bölme betiği
    ├── training/
    │   └── esc50.sh                           # Tek komutluk eğitim kabuk betiği
    └── testing/
        └── esc50.sh                           # Tek komutluk test kabuk betiği
```

---

## 4. Google Colab ile Hızlı Çalıştırma (Önerilen)

1. [Google Colab](https://colab.research.google.com/) adresini açın ve **`ZEBRA_Colab_Experiments.ipynb`** dosyasını yükleyin.
2. Üst menüden **Çalışma zamanı → Çalışma zamanı türünü değiştir → T4 GPU** seçin.
3. **Çalışma zamanı → Tümünü çalıştır (*Run All*)** seçeneğine tıklayın.
4. Not defteri otomatik olarak:
   - Uyumlu paketleri kurar (`torchlibrosa`, `soundfile`, `pytz`, `tabulate`),
   - Orijinal `asif-hanif/zebra` reposunu indirir ve uyumluluk yamalarını uygular,
   - `base.pth` (2.2 GB) ve ESC-50 (~615 MB) veri setini indirip `data/train.csv` (fold 1–4) ve `data/test.csv` (fold 5) dosyalarını oluşturur,
   - Tüm deneyleri (`Zero-Shot`, `Zero-Shot + ZEBRA Bayrağı`, `Few-Shot CoOp`, `Few-Shot CoOp + ZEBRA`; isteğe bağlı `CoCoOp` ve ablasyon) çalıştırır,
   - `results/metrics_summary.json`, `results/metrics_summary.csv`, `results/training_history.json`, `results/per_class_report.csv`, `results/predictions_summary.npz` ve `results/figures/*.png` (300 DPI) dosyalarını üretir,
   - Etkileşimli **Canlı Demo** bölümünü hazırlar ve tüm çıktıları `ZEBRA_results.zip` olarak indirir.

*Tahmini T4 GPU süresi (50 epoch, seed=0): ~18–22 dakika (indirmeler dahil).*

---

## 5. Yerel Kurulum ve Çalıştırma (CLI)

### 5.1. Ortam Kurulumu
```bash
git clone <BU-REPO-URL>
cd zebra-esc50
python -m venv venv
# Linux / macOS:
source venv/bin/activate
# Windows (PowerShell):
.\venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

### 5.2. Ön-Eğitimli PENGI Ağırlığının İndirilmesi
`base.pth` dosyasını (~2.2 GB) indirip `pengi/configs/base.pth` konumuna yerleştirin:
```bash
wget -c -O pengi/configs/base.pth https://zenodo.org/records/8387083/files/base.pth
```

### 5.3. ESC-50 Veri Setinin Hazırlanması
`meta/esc50.csv` dosyasından **fold 1–4 → `data/train.csv` (1600 kayıt)** ve **fold 5 → `data/test.csv` (400 kayıt: 200 Base + 200 Novel)** üretilir (`category` → `classname`, `_` → boşluk):
```bash
python scripts/prepare_esc50.py --download --output_dir data
```

### 5.4. Tüm Deneylerin ve 300 DPI Grafiklerin Tek Komutla Çalıştırılması
```bash
# Ana deney paketi (Zero-Shot, Zero-Shot+ZEBRA bayrağı, CoOp, CoOp+ZEBRA) — 50 epoch, 16-shot, seed=0
python scripts/run_esc50_experiments.py --dataset_root data --results_dir results --n_epochs 50 --seed 0

# Opsiyonel: CoCoOp ve CoCoOp+ZEBRA dahil
python scripts/run_esc50_experiments.py --dataset_root data --results_dir results --n_epochs 50 --seed 0 --run_cocoop

# Mevcut results/ çıktılarından yalnızca grafikleri yeniden üretmek için:
python scripts/plot_results.py --results_dir results --dataset_root data
```

### 5.5. Orijinal `main.py` / Kabuk Betikleri ile Tekil Çalıştırma
```bash
# Zero-Shot değerlendirme
bash scripts/testing/esc50.sh zeroshot base
bash scripts/testing/esc50.sh zeroshot novel
bash scripts/testing/esc50.sh zeroshot all

# CoOp (ZEBRA kapalı) eğitim ve test
bash scripts/training/esc50.sh coop
bash scripts/testing/esc50.sh coop base
bash scripts/testing/esc50.sh coop novel
bash scripts/testing/esc50.sh coop all

# CoOp + ZEBRA (ZEBRA açık) eğitim ve test
bash scripts/training/esc50.sh coop --use_zebra
bash scripts/testing/esc50.sh coop base --use_zebra
bash scripts/testing/esc50.sh coop novel --use_zebra
bash scripts/testing/esc50.sh coop all --use_zebra
```

---

## 6. Deney Sonuçları

- **Gerçek Deney Çıktıları:** Google Colab T4 üzerinde çalıştırıldıktan sonra üretilen `results/metrics_summary.csv` ve `results/metrics_summary.json` dosyalarından otomatik olarak raporlanır (bu aşamada sentetik veya tahmini değer eklenmemiştir).
- **Literatür Referansı (Hanif & Yaqub, Interspeech 2026 — Tablo 1, ESC-50, yalnızca karşılaştırma amaçlı):**

| Yöntem (Makale Tablo 1 — Referans) | Base Doğruluk (%) | Novel Doğruluk (%) |
| :--- | :---: | :---: |
| Zero-Shot (PENGI) | 58.50 | 67.00 |
| CoOp (ZEBRA kapalı) | 94.50 | 54.50 |
| CoOp + ZEBRA | 95.50 | 65.00 |
| CoCoOp (ZEBRA kapalı) | 95.00 | 63.00 |
| CoCoOp + ZEBRA | 94.50 | 61.50 |

---

## 7. Atıf (Citation) ve Lisans

Bu çalışma, MIT lisanslı [asif-hanif/zebra](https://github.com/asif-hanif/zebra) kod tabanını, [PENGI](https://github.com/microsoft/Pengi) ön-eğitimli ses-dil modelini ve [ESC-50](https://github.com/karolpiczak/ESC-50) veri setini temel alır.

```bibtex
@article{hanif2026zebra,
  title={ZEBRA: Zero-Shot Entropy-Regularized Prompt Learning for Base-to-Novel Generalization in Audio-Language Models},
  author={Hanif, Asif and Yaqub, Mohammad},
  journal={arXiv preprint arXiv:2606.31587},
  year={2026}
}

@inproceedings{piczak2015esc,
  title={ESC: Dataset for Environmental Sound Classification},
  author={Piczak, Karol J.},
  booktitle={Proceedings of the 23rd Annual ACM Conference on Multimedia},
  pages={1015--1018},
  year={2015}
}
```
