# DubX - Project Dub Professional 🚀

**DubX** is a cutting-edge, workstation-grade AI dubbing system. It automates the entire process of translating and re-voicing video content while maintaining original speaker characteristics through advanced voice cloning.

Developed by [kndnsow](https://github.com/kndnsow).

---

## ✨ Features

- **Intelligent Subtitle Bypass**: Automatically detects English subtitles to skip time-consuming transcription.
- **Vocal/BGM Separation**: Isolates dialogue using High-fidelity separation (Open-Unmix).
- **Voice Cloning (Zero-Shot)**: Clones original voices with just seconds of reference audio (Coqui XTTS-v2).
- **Dynamic Time-Stretching**: Automatically adjusts dubbed speech speed to match original video lip-sync.
- **Synced Editor**: Full-featured GUI for fine-tuning transcriptions and speaker profiles.
- **GPU Accelerated**: Fully optimized for NVIDIA NVENC and CUDA.

---

## ⚠️ Important: Storage & Hardware

> [!IMPORTANT]
> **Storage Requirement**: This project requires at least **15GB to 20GB of free space**.
>
> - The environment and pre-trained models are massive.
> - **Recommendation**: It is highly recommended to install the environment and store the models on a non-primary drive (e.g., `D:` or `E:`) if your `C:` drive is limited.

> [!NOTE]
> **Hardware**: An NVIDIA GPU with **at least 4GB VRAM** is required. **8GB VRAM or higher** is strongly recommended for high-speed processing and larger models.

---

## 🛠️ Installation Guide (Scratch Setup)

### 1. Prerequisites

- **NVIDIA Drivers**: Install the latest Game Ready or Studio drivers.
- **CUDA Toolkit**: Install [CUDA 11.8](https://developer.nvidia.com/cuda-11-8-0-download-archive).
- **Anaconda/Miniconda**: Install [Anaconda](https://www.anaconda.com/download).
- **Visual C++ Redistributable**: Install [MSVC 2015-2022 Redist](https://aka.ms/vs/17/release/vc_redist.x64.exe).

### 2. Environment Setup

Open your terminal/PowerShell and run:

```bash
# Create a dedicated directory (Recommended on D: drive)
mkdir "D:\DubX_Project"
cd "D:\DubX_Project"

# Create Conda environment
conda create -p ./dubenv python=3.10 -y
conda activate ./dubenv

# Install essential dependencies
pip install -r requirements.txt
```

### 3. FFmpeg Setup

Download [FFmpeg](https://ffmpeg.org/download.html) and ensure `ffmpeg.exe` and `ffprobe.exe` are in your system PATH or placed in the project root.

---

## 🚀 Usage

### Command Line Mode

Run the core engine to process a video automatically:

```bash
python DubX.py
```

### GUI Editor Mode

Fine-tune your project using the visual editor:

```bash
python DubX_GUI.py
```

---

## 🔑 Security & API Keys

Some models (like **Pyannote Speaker Diarization**) require a Hugging Face authentication token to download.

1.  Create a free account at [huggingface.co](https://huggingface.co/).
2.  Accept the terms for [pyannote/speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1).
3.  Generate an **Access Token** (Read) in your Settings.
4.  Set it as an environment variable in your terminal before running the script:
    ```powershell
    # Windows PowerShell
    $env:HF_TOKEN="your_token_here"
    ```
    Or set it permanently in your Windows System Environment Variables.

---

## ⚖️ License

This project is licensed under the **MIT License**.

> [!NOTE]
> Usage of the pre-trained models (Coqui TTS, Whisper, NLLB-200, etc.) is subject to their respective original licenses and terms of service.

---

## 🤝 Contributing

Contributions are welcome! Feel free to open issues or pull requests.
