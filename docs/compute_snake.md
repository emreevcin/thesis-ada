# PoliMi DEIB Snake Sunucusu (Hesaplama Altyapısı)

> [!NOTE]
> **Aşama 1 ve 2 İş Yükü Dağılımı ([Decision D-20](decisions.md#d-20-final-thesis-experiment-plan-8-confirmation-repeats-7-acquisition-candidates-6-stage-sequence-3-device-execution-and-unified-codebase-architecture) ve [D-21](decisions.md#d-21-final-experiment-scope-full-weighting-matrix-and-source-exposure-ablation-k0-10-20))**
> - **Görevli Çekirdek Tekrar:** Snake RTX A6000 GPU 0, 4 düğümlü paralel planda **Çekirdek Onay Tekrarı `76964`**'ü (750 trajektör) yürütmek üzere rezerve edilmiştir.
> - **Çalışma Pencereleri:** DEIB politikalarına uygun olarak slot zamanlayıcı ile (örneğin 03:30 CET ve 15:00 CET pencereleri) soft-stop watchdog gözetiminde çalışır.

**Son Güncelleme:** 7 Kasım 2026  
**Erişim Durumu:** Doğrulandı ve Hazır (PoliMi GlobalProtect VPN + SSH)

---

## 1. Erişim ve Bağlantı Bilgileri

* **Ağ:** PoliMi DEIB Dahili Ağı (GlobalProtect VPN: `gp-deib-saml.vpn.polimi.it`)
* **Host:** `10.79.23.223` (Port: `2223`)
* **SSH Alias:** `ssh snake` (veya `ssh snakestudents`)
* **Kullanıcı:** `emree00`
* **Kimlik Doğrulama:** `~/.ssh/serverpolimi` (Passphrase Mac Keychain'e kaydedildi, doğrudan parolasız bağlantı hazır)

---

## 2. Donanım Özellikleri

* **GPU'lar:** 2x **NVIDIA RTX A6000** (Her biri **48 GB GDDR6 VRAM**, ECC)
  * Sürücü: `580.178.04`
  * CUDA: `13.0`
  * Boş Bellek: GPU 0 (~34.7 GB boş), GPU 1 (~28.8 GB boş)
* **İşletim Sistemi:** Ubuntu Linux (`snakestudents`)
* **Depolama Alanları:**
  * `/home/emree00`: Temel `miniconda3` kurulu, eski repolar temizlendi (**2.5 TB** boş alan).
  * `/data/emree00`: Büyük veri depolama alanı, tamamen temizlendi (**4.3 TB** boş alan).
  * `/experiments/emree00`: Deney ve ortam dizini, sanal ortamlar için `conda_envs` dizini hazır (**4.4 TB** boş alan).

---

## 3. Tez İş Yükü İçin Kullanılabilirlik (Aşama 1 & 2)

Bu sunucu, Colab A100 CCU maliyetlerini düşürmek veya Mac M3 Pro / GB10 üzerindeki onay (confirmation) tekrarı yükünü hafifletmek için derhal devreye alınabilir:

* 2 adet 48 GB A6000 GPU sayesinde Stage 1 veya Stage 2 trajektorileri paralel ve deterministik FP32 ile koşturulabilir.
* Depolama alanları (`/data` ve `/experiments`) CIFAR-100 parquet'leri ve sonuç paketleri için bolca alana sahiptir.
