<div align="center">

# ⚽ PES 2021 / Football Life AI 3D Face Maker

**Automated Photo → HRN 3D Head → Blender 2.79b Fitting → Ready-to-Use `face.fpk` & `.ftex`**

[![Python 3.11](https://img.shields.io/badge/Python-3.10%20%7C%203.11-blue?logo=python&logoColor=white)](https://www.python.org/)
[![PySide6](https://img.shields.io/badge/GUI-PySide6%20(Qt6)-41CD52?logo=qt&logoColor=white)](https://doc.qt.io/qtforpython-6/)
[![Blender 2.79b](https://img.shields.io/badge/Blender-2.79b%20PES%20AIO-E87D0D?logo=blender&logoColor=white)](https://github.com/PratikHackTR/PES-2021-AI-Face-Maker/releases)
[![CUDA / WSL2](https://img.shields.io/badge/HRN-WSL2%20%2B%20CUDA-76B900?logo=nvidia&logoColor=white)](https://github.com/youngLBW/HRN)
[![Languages](https://img.shields.io/badge/UI-TR%20%7C%20EN-6366f1)](#)

[▶️ Alpha Tutorial Video (YouTube)](https://youtu.be/KhU-dL6ExGM) • [📦 Download Blender AIO (Releases)](https://github.com/PratikHackTR/PES-2021-AI-Face-Maker/releases/tag/v1.0.0) • [👤 GitHub: PratikHackTR](https://github.com/PratikHackTR) • [📺 YouTube: @burakdemirph](https://www.youtube.com/@burakdemirph)

</div>

---

> **🇹🇷 Türkçe Özet:** **PESFaceMaker**, yalnızca ön fotoğraf (`single_view`) veya ön + sağ + sol profil fotoğraflarınızdan (`multi_view`) **HRN** ile 3D kafa modeli ve doku üreten; bunu **Blender 2.79b** üzerinden PES 2021 / SP Football Life uyumlu `face.fpk` + `.ftex` formatına otomatik dönüştüren masaüstü uygulamasıdır. **TR / EN** arayüz, sonsuz kaydırmalı **3D stüdyo kataloğu**, **bağımsız saç/sakal transferi & renk boyama**, **Mini 3D Editör** ve **2048×2048 gözenek detayı** içerir.

---

## ⚡ One-Click Installer (Recommended)

> **🇹🇷 Tek Tık Kurulum (Önerilen):** Sıfır bir Windows 10/11 bilgisayarda (Python, Git veya WSL2 hiç kurulu olmasa bile) [**`PESFaceMaker_Setup.exe`**](https://github.com/PratikHackTR/PES-2021-AI-Face-Maker/releases/download/v1.0.0/PESFaceMaker_Setup.exe) dosyasını indirip çalıştırmanız yeterlidir.

The online setup wizard automatically:
1. Checks your **Windows version, UAC, NVIDIA GPU/VRAM, Python, WSL2, and disk space** (`>= 15 GB`).
2. Downloads the repository (no Git needed) and **`Blender_2.79b_PES_AIO.zip`** from GitHub Releases.
3. Silently installs **Python 3.11.9** (if missing) and sets up `.venv` + GUI dependencies.
4. Installs **WSL2 + Ubuntu** if needed (saves progress to `installer_state.json` and auto-resumes after reboot).
5. Creates **`/opt/hrn_venv`** with **GPU-matched PyTorch** (`cu128` for RTX 50xx, `cu118` for GTX 16xx–RTX 40xx), clones HRN, writes `config.json`, and creates a Desktop shortcut.

---

## ✨ Key Features

- **🧠 HRN 3D Reconstruction (`single_view` & `multi_view`):** Drop a front photo (required) and optional right/left profiles for accurate multi-view head geometry and texture generation.
- **🎯 Multi-CPK Folder Indexing:** Point once to your game `download/` folder (`01_smkdb_fa1.cpk` .. `fa7.cpk` and more). Indexes **15,000+ players** in ~1.5s without extracting archives, cached in `cache/cpk_index.json` (~11 ms warm load).
- **🖼️ Infinite-Scroll Studio Portrait Catalog:** Full-screen dynamic grid (**6 columns on 1920px+**, auto-reflows to 3–5 on smaller screens) powered by Blender 2.79b studio-lit `384×384` `Z_TRANSPARENCY` renders with automatic hair-type classification (`Short`, `Long`, `Bald`, `Special/Hat`).
- **🔍 Smart Base Face Matcher:** Ranks cached portraits against your front photo using **55% facial structure/identity + 30% hair color & fullness + 15% skin tone**.
- **💇 Independent Hair & Beard Transfer + Color Tinting:** Mix donor `hair_high.fmdl` and beard textures from any CPK player, and tint hair/beard with a **color picker + 7 presets + intensity slider** while preserving RGBA alpha and strand highlights/shadows.
- **🛠️ Built-in 3D Preview & Mini Editor:** Orbit/pan/zoom/wireframe, **Grab** & **Smooth** brushes (optional X-symmetry, 40-step `Ctrl+Z` Undo/Redo), independent **Left/Right eye** sliders, and **Head Scale (90%–115%)** anchored around the eye–mouth center so engine teeth and eyeballs stay locked in place.
- **🔬 Game-Ready Textures:** Orthographic clay front-render 68-landmark detection + raycast TPS + Shrinkwrap spike clamp, LAB de-lighting, **2048×2048 Lanczos upscale + high-pass pore transfer**, and **bit-exact preservation** of the original Fox Engine `face_nrm.ftex`.
- **🌐 Live Bilingual UI (TR / EN):** Switch Turkish ↔ English on the fly from the top toolbar, with built-in **Settings**, **User Guide**, and **About** dialogs.

---

## 💻 System Requirements & GPU Compatibility

> This project was developed and verified on an **NVIDIA RTX 3090 (24 GB VRAM, WSL2 Ubuntu 24.04)**. HRN runs in an isolated WSL2 Python 3.10 CUDA environment so any modern NVIDIA GPU works when paired with the matching PyTorch wheel:

| GPU Series | Architecture | Recommended CUDA | PyTorch Install Command (inside WSL2 `/opt/hrn_venv`) | Notes |
| --- | --- | --- | --- | --- |
| **GTX 16xx / RTX 20xx** | Turing (`sm_75`) | CUDA 11.8 | `pip install torch==2.0.1+cu118 torchvision==0.15.2+cu118 --index-url https://download.pytorch.org/whl/cu118` | 6–8 GB VRAM: close background GPU apps before running HRN |
| **RTX 30xx** | Ampere (`sm_86`) | CUDA 11.8 | `pip install torch==2.0.1+cu118 torchvision==0.15.2+cu118 --index-url https://download.pytorch.org/whl/cu118` | Tested baseline (RTX 3090); uses `TORCH_CUDA_ARCH_LIST=8.6` |
| **RTX 40xx** | Ada (`sm_89`) | CUDA 11.8 / 12.1 | `pip install torch==2.1.2+cu121 torchvision==0.16.2+cu121 --index-url https://download.pytorch.org/whl/cu121` | Set `TORCH_CUDA_ARCH_LIST=8.9` |
| **RTX 50xx** | Blackwell (`sm_120`) | CUDA 12.8 | `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128` | Requires latest NVIDIA driver & CUDA 12.8 toolkit |

**General Requirements:**
- Windows 10 / 11 (64-bit) with **WSL2 (Ubuntu 22.04 / 24.04)** enabled
- **Python 3.10 or 3.11** (Windows host GUI)
- **NVIDIA GPU** with **6 GB+ VRAM** (8 GB+ recommended for `multi_view`)
- **~8 GB free disk space** (Blender AIO + venv + HRN pretrained weights)

---

## 🚀 Step-by-Step Installation

### Step 1: Clone the Repository
```bash
git clone https://github.com/PratikHackTR/PES-2021-AI-Face-Maker.git
cd PES-2021-AI-Face-Maker
```

### Step 2: Download & Extract `Blender_2.79b_PES_AIO.zip`
Download **`Blender_2.79b_PES_AIO.zip`** from the [**v1.0.0 GitHub Release**](https://github.com/PratikHackTR/PES-2021-AI-Face-Maker/releases/tag/v1.0.0) and extract it directly into the project root so the structure looks like:
```text
PES-2021-AI-Face-Maker/
└── Blender 2.79b PES AIO/
    ├── blender.exe
    └── 2.79/scripts/addons/Data/Gzs/ (GzsTool.exe, FtexTools.exe, texconv.exe)
```

### Step 3: Set Up Windows GUI Environment
Run **`setup_windows.bat`** (double-click or from PowerShell). It creates `.venv`, installs `requirements.txt`, and copies `config.example.json` → `config.json`.

### Step 4: Set Up WSL2 + HRN & Model Assets
1. Clone the official [HRN repository](https://github.com/youngLBW/HRN) into `third_party/HRN`:
   ```bash
   git clone https://github.com/youngLBW/HRN.git third_party/HRN
   ```
2. Place the downloaded HRN **`pretrained_models`** and **`3dmm_assets`** folders (see official HRN README for download links) into:
   ```text
   third_party/HRN/
   └── assets/
       ├── pretrained_models/
       │   ├── de-retouching.pth
       │   ├── large_base_net.pth
       │   ├── retinaface_resnet50_2020-07-20_old_torch.pth
       │   └── hrn_v1.1/epoch_10.pth
       └── 3dmm_assets/
           └── BFM/BFM_model_front.mat
   ```
3. Inside WSL2, create `/opt/hrn_venv`, install PyTorch matching your GPU from the table above, then install `requirements_hrn.txt` (or run `bash hrn_runner/setup_hrn_wsl.sh`).

### Step 5: Launch & Install Faces In-Game
1. Double-click **`run_gui.bat`**.
2. Click **Select CPK Folder...** and choose your game's `download` directory (e.g. `.../SP Football Life 2027/download`).
3. Drop your **Front** (and optional Right/Left) photo, choose a Base Face (or use the **3×3 / Infinite-Scroll Visual Browser**), and click **Generate 3D Face & Build FPK**.
4. Copy the generated files from:
   ```text
   output/{PLAYER_ID}/#Win/face.fpk
   output/{PLAYER_ID}/sourceimages/#windx11/*.ftex
   ```
   into your **Sider `livecpk`** directory:
   ```text
   livecpk/<your_root>/Asset/model/character/face/real/{PLAYER_ID}/
   ```

---

## 🛠️ Troubleshooting

<details>
<summary><b>Face looks dark / sooty in-game</b></summary>

This happens when a custom normal map is packed with incompatible Fox Engine encoding. This pipeline **automatically disables `face_nrm.ftex` overwrite** and preserves the untouched original base player's `face_nrm.ftex`. Never overwrite `face_nrm.ftex` manually.
</details>

<details>
<summary><b><code>ModuleNotFoundError: iopath</code> or <code>pkg_resources</code> in WSL2</b></summary>

Install `iopath`, `fvcore`, and pin `setuptools==69.5.1` inside `/opt/hrn_venv`:
```bash
/opt/hrn_venv/bin/pip install iopath fvcore "setuptools==69.5.1"
```
</details>

<details>
<summary><b><code>WSL</code> uses the wrong distro</b></summary>

Leave `"wsl_distro": ""` in `config.json` to automatically use your system's default WSL2 distro, or explicitly set it to the name printed by `wsl.exe -l -q`.
</details>

<details>
<summary><b>Teeth/eyes look misaligned when using Head Scale</b></summary>

Make sure you are on the latest build: `_apply_head_scale()` scales around the **eye–mouth center pivot (`z ≈ 1.65`)** so default engine eyeballs and teeth remain locked to their original skeleton bone height.
</details>

---

## 🙏 Credits & License

- **Developer:** **Burak Demir** ([@burakdemirph](https://www.youtube.com/@burakdemirph) • [GitHub: PratikHackTR](https://github.com/PratikHackTR))
- **3D Face Engine:** [youngLBW/HRN (Hierarchical Representation Network)](https://github.com/youngLBW/HRN)
- **Blender Tooling:** Blender 2.79b & **MjTs-140914 / the4chancup** PES Face/Hair Modifier (`GzsTool`, `FtexTools`, `texconv`)
- **Inspiration:** [AKralani/pes-2021-ai-face-generator](https://github.com/AKralani/pes-2021-ai-face-generator)
- **Note:** This repository contains **no copyrighted game assets, CPKs, or pretrained model weights**. Users provide their own legally owned game files and download HRN weights from upstream sources.
