# 🎙️ Telegram RVC Voice Conversion Bot

A high-performance Telegram Bot that converts incoming **voice notes** or **text messages** into a custom target voice using **Retrieval-based Voice Conversion (RVC v2)**.

---

## 📌 Overview

This project provides an end-to-end pipeline for real-time voice cloning over Telegram:
- **Voice Notes:** Send a voice note in Telegram $\rightarrow$ converted to target voice $\rightarrow$ sent back as audio.
- **Text Messages:** Send any text $\rightarrow$ converted to speech via Edge-TTS $\rightarrow$ voice-cloned via RVC $\rightarrow$ sent back as audio.

To ensure high performance and prevent event loop blocking or native library segfaults, RVC inference runs in an isolated subprocess (`inference_worker.py`) with specialized PyTorch and `fairseq` patches for Apple Silicon (macOS) stability.

---

## 🏗️ Architecture & Processing Flow

```mermaid
flowchart TD
    User([Telegram User]) -->|Voice Note .ogg| Main[main.py Telegram Bot]
    User -->|Text Message| Main

    subgraph Audio Preprocessing
        Main -->|Voice Note| OGG[pydub: .ogg to .wav]
        Main -->|Text| TTS[edge-tts: Text to .mp3] --> WAV[pydub: .mp3 to .wav]
    end

    OGG --> Subprocess[Subprocess Execution]
    WAV --> Subprocess

    subgraph Inference Worker Process
        Subprocess --> Worker[inference_worker.py]
        Worker -->|Apply Patches| Patches[Fairseq Dataclass & Torch Load Patches]
        Patches --> RVC[RVCInference Engine]
        RVC -->|Load Weights & Index| Model[(models/father_voice.pth & .index)]
        Model -->|Synthesize Voice| OutWAV[output/*.wav]
    end

    OutWAV -->|Send Voice Note| User
```

---

## 📁 Repository Structure

```
.
├── main.py                # Core Telegram bot server & message handlers
├── inference_worker.py    # Subprocess worker running RVC inference & MPS patches
├── models/                # Target voice model files (RVC weights & index)
│   ├── father_voice.pth   # Model weights (ignored in git)
│   └── father_voice.index # Feature retrieval index (ignored in git)
├── pyproject.toml         # Dependency configurations
├── uv.lock                # Locked dependency tree
├── .env                   # Environment secrets (Telegram Token)
├── dataset_main/          # (Optional) Preprocessed audio dataset clips
├── downloads/             # Temp directory for incoming audio files
├── output/                # Temp directory for converted output audio files
│
├── 🧪 Utility & Training Prep Scripts (Offline)
│   ├── split_sil.py       # Slices long audio (merged.wav) by silence for RVC training
│   ├── sound_converter.py # Batch converts dataset .ogg files to .wav
│   └── convert.py         # Offline test script for single file inference
```

---

## 🛠️ Key Components & Mechanics

### 1. `main.py`
The primary asynchronous server built with `python-telegram-bot`.
* Listens for incoming text and voice messages.
* Handles format conversion using `pydub` (e.g., `.ogg` $\rightarrow$ `.wav`).
* Uses `edge-tts` (`en-US-GuyNeural`) for natural text-to-speech generation.
* Spawns `inference_worker.py` via Python's `subprocess.run` to keep the main bot responsive.

### 2. `inference_worker.py`
Standalone inference runner invoked as a CLI script:
```bash
python inference_worker.py <input_audio.wav> <output_audio.wav>
```
* **Fairseq Dataclass Patch:** Fixes mutable default errors in `fairseq`.
* **Torch Load Patch:** Forces `weights_only=False` required for RVC checkpoint loading.
* **Apple Silicon (MPS) Isolation:** Disables MPS fallback to prevent `pyworld` / `fairseq` segmentation faults on Mac GPUs.
* **RMVPE Pitch Extraction:** Uses `rmvpe` pitch estimation for accurate voice cloning.

---

## 🚀 Getting Started

### Prerequisites

* **Python 3.10** *(Strict requirement due to dependency constraints in RVC v2)*
* **FFmpeg** (required for `pydub` audio processing):
  ```bash
  # macOS
  brew install ffmpeg

  # Ubuntu/Debian
  sudo apt install ffmpeg
  ```
* **uv** package manager (recommended):
  ```bash
  curl -LsSf https://astral.sh/uv/install.sh | sh
  ```

### Installation

1. **Clone the repository:**
   ```bash
   git clone <repo-url>
   cd telegram_development
   ```

2. **Install dependencies:**
   ```bash
   uv sync
   ```
   *(Or using pip: `pip install -r pyproject.toml`)*

3. **Set up Environment Variables:**
   Create a `.env` file in the root directory:
   ```env
   TELEGRAM_BOT_TOKEN="your_telegram_bot_token_here"
   ```

4. **Add Model Checkpoints:**
   Place your trained RVC model files into the `models/` directory:
   * `models/father_voice.pth`
   * `models/father_voice.index`

---

## 🏃 Running the Bot

Start the bot server:
```bash
python main.py
```
*(Or with uv: `uv run main.py`)*

Once started, open Telegram, search for your bot, and:
1. Send `/start`
2. Send a voice note or any text message.
3. The bot will process your input and reply with a converted voice note! 🎙️

---

## ⚡ Oracle 1GB RAM VM / Low-RAM Deployment Guide

When running PyTorch and RVC models on a 1GB RAM VM (like Oracle Cloud Free Tier), PyTorch memory spikes during model loading (`hubert_base.pt` & RVC weights) can trigger Linux's **OOM Killer** (`exit code -9`).

### 1. Enable Swap Space (Required for 1GB RAM)
By default, Oracle Ubuntu VMs have **0 MB swap**. You **must** create a swap file (2GB–4GB recommended):

```bash
# 1. Create a 4GB swap file
sudo fallocate -l 4G /swapfile
sudo chmod 600 /swapfile
sudo mkswap /swapfile
sudo swapon /swapfile

# 2. Make swap permanent across reboots
echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab

# 3. Set optimal swappiness
sudo sysctl vm.swappiness=60
echo 'vm.swappiness=60' | sudo tee -a /etc/sysctl.conf
```

Verify swap is active with `free -h` or `swapon --show`.

### 2. Code Memory Optimizations
The repository automatically applies the following memory optimizations:
* **PyTorch CPU thread limiting:** Limits PyTorch / BLAS to 1 thread (`OMP_NUM_THREADS=1`) to prevent excessive thread memory overhead.
* **No-grad context & Garbage Collection:** Wraps inference in `torch.no_grad()` and triggers `gc.collect()` before/after model loading.

---

## 📜 License & Notes

* **License:** This project is licensed under the [MIT License](LICENSE) - see the [LICENSE](LICENSE) file for details.
* **Privacy:** Ensure sensitive audio files, model weights, and `.env` credentials are excluded via `.gitignore`.
* **RVC Models:** Voice models are not included in this repository due to file size restrictions and privacy considerations.


