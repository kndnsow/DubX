"""
DubX - Project Dub Command Line Interface
Created by: kndnsow
License: MIT
Copyright (c) 2026 kndnsow

Description: A high-fidelity, automated video dubbing pipeline. 
            Handles audio extraction, vocal separation, translation, 
            voice cloning, and video muxing with GPU acceleration.
"""

print("Importing  ", end='',)

x = 1
def next_anime():
    """Custom loading animation for console feedback."""
    global x
    cursor = ['|', '/', '-', '\\']
    print('\b', end='', flush=True)
    print(cursor[x % 4], end='', flush=True)
    x = x + 1

import logging
# Suppress noisy logs from heavy ML libraries
logging.getLogger('speechbrain').setLevel(logging.ERROR)
logging.getLogger('TTS').setLevel(logging.ERROR)

next_anime()
import os
import re
import sys
import json
import csv
import time
import contextlib
import shutil

next_anime()
import torch

next_anime()
import tabulate

next_anime()
import subprocess

next_anime()
import torchaudio

next_anime()
import numpy as np

next_anime()
import pandas as pd

next_anime()
from tqdm import tqdm

next_anime()
from TTS.api import TTS

next_anime()
from openunmix import predict

next_anime()
from tabulate import tabulate

next_anime()
from pydub import AudioSegment

next_anime()
import torchaudio.transforms as T

next_anime()
import pyrubberband as rubberband

next_anime()
from tkinter import Tk, filedialog

next_anime()
from sklearn.cluster import AgglomerativeClustering

next_anime()
from resemblyzer import VoiceEncoder, preprocess_wav

next_anime()
from pyannote.audio.pipelines import SpeakerDiarization

next_anime()
from moviepy.video.io.VideoFileClip import VideoFileClip

next_anime()
from pyannote.audio.pipelines.utils.hook import ProgressHook

next_anime()
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline, AutoTokenizer, AutoModelForSeq2SeqLM

# Environment Portability Setup
# Ensure model directories are relative to the script for portable distribution
if getattr(sys, 'frozen', False):
    script_dir = os.path.dirname(os.path.abspath(sys.executable))
else:
    script_dir = os.path.dirname(os.path.abspath(__file__))

models_dir = os.path.join(script_dir, "Models")

os.environ["HF_HOME"] = os.path.join(models_dir, "huggingface")
os.environ["TORCH_HOME"] = os.path.join(models_dir, "torch")
os.environ["TTS_HOME"] = os.path.join(models_dir, "tts")
os.environ["COQUI_TOS_AGREED"] = "1"

def get_binary_path(binary_name):
    """Locates FFmpeg/FFprobe in local path (portable) or system PATH."""
    local_path = os.path.join(script_dir, f"{binary_name}.exe")
    if os.path.exists(local_path):
        return local_path
    return binary_name

FFMPEG_PATH = get_binary_path("ffmpeg")
FFPROBE_PATH = get_binary_path("ffprobe")

def format_duration(seconds):
    """Formats raw seconds into readable HH:MM:SS."""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    seconds = int(seconds % 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"
    return f"{minutes:02d}:{seconds:02d}"

print(" completed!")

# Configuration Constants
BATCH_SIZE = 30           # Audio segment processing batch size
SAMPLE_RATE = 16000        # Standardization sample rate
THRESHOLD_DRJSON = 0.8     # Speaker analysis sensitivity

# Performance Tracking
time_tracker = {}

# Model Identifiers
whisper_model_id = "openai/whisper-large-v3"
xtts_v2_model_id = "tts_models/multilingual/multi-dataset/xtts_v2"
spkr_dyryjson_model_id = "pyannote/speaker-diarization-3.1"
# Security: Access HF_TOKEN from environment for protected models (e.g., Pyannote)
# User should set this using 'set HF_TOKEN=your_token_here' or via OS settings.
hf_use_auth_token = os.getenv("HF_TOKEN", "REPLACE_WITH_YOUR_HF_TOKEN")
facebook_nllb_model_name = "facebook/nllb-200-distilled-600M"

# Hardware Initialization
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch_dtype = torch.float16 if torch.cuda.is_available() and torch.cuda.get_device_capability(device)[0] >= 7 else torch.float32
print(f"Using device: {device} & torch dtype: {torch_dtype}")

def log_me(error, log_path="log.txt"):
    """Appends errors to a local log file."""
    mode = "a" if os.path.exists(log_path) else "x"
    with open(log_path, mode, encoding="utf-8") as f:
        f.write(error + "\n")

def clean_subtitle_text(text):
    """Filters out stylistic tags and complex formatting from subtitles."""
    if re.search(r"{\\an\d+}|{.*?Kara Effector.*?}", text):
        return None
    clean_text = re.sub(r"<[^>]+>|{.*?}", "", text)
    clean_text = re.sub(r"\.{2,}", ".", clean_text)
    return clean_text.strip() or None

def get_subtitles(video_path, srt_path, csv_path, log_path):
    """Automatically probes and extracts the best English subtitle track."""
    try:
        cmd = [
            FFPROBE_PATH, "-v", "error", "-select_streams", "s",
            "-show_entries", "stream=index:stream_tags=language",
            "-of", "json", video_path
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        streams = json.loads(result.stdout).get("streams", [])
        
        if not streams:
            return None

        english_streams = [s for s in streams if s.get("tags", {}).get("language", "").lower() in ["eng", "en", "english"]]
        if not english_streams:
            return None

        # Prioritize tracks that aren't SDH or CC
        def score_stream(s):
            title = s.get("tags", {}).get("title", "").lower()
            return 1 if any(word in title for word in ["signs", "songs", "lyrics", "sdh", "cc"]) else 0

        english_streams.sort(key=score_stream)
        selected_index = english_streams[0]["index"]

        cmd = [FFMPEG_PATH, "-y", "-i", video_path, "-map", f"0:{selected_index}", srt_path, "-loglevel", "error"]
        subprocess.run(cmd, check=True)

        if os.path.exists(srt_path):
            with open(srt_path, "r", encoding="utf-8") as srt_file:
                srt_content = srt_file.read()
            pattern = re.compile(r"(\d+)\n(\d{2}:\d{2}:\d{2},\d{3}) --> (\d{2}:\d{2}:\d{2},\d{3})\n(.*?)\n\n", re.DOTALL)
            subtitles = pattern.findall(srt_content)
            
            if not subtitles:
                return None

            with open(csv_path, "w", newline="", encoding="utf-8") as csv_file:
                writer = csv.writer(csv_file)
                writer.writerow(["start", "end", "text"])
                for _, start, end, text in subtitles:
                    cleaned_text = clean_subtitle_text(text.replace("\n", " "))
                    if cleaned_text:
                        def srt_to_sec(ts):
                            h, m, s_ms = ts.split(':')
                            s, ms = s_ms.split(',')
                            return int(h)*3600 + int(m)*60 + int(s) + int(ms)/1000.0
                        writer.writerow([srt_to_sec(start), srt_to_sec(end), cleaned_text])
            return csv_path
    except Exception as e:
        log_me(f"Subtitle extraction error: {e}", log_path)
        return None

def suppress_output(func):
    """Decorator to silence function output."""
    def wrapper(*args, **kwargs):
        sys.stdout = open(os.devnull, 'w')
        result = func(*args, **kwargs)
        sys.stdout = sys.__stdout__
        return result
    return wrapper

def extract_audio(video_path, output_audio_path, log_path):
    """Extracts raw audio from the source video."""
    if os.path.exists(output_audio_path):
        print(f"Audio already exists at: {output_audio_path}")
        return
    start_time = time.time()
    video = VideoFileClip(video_path)
    video.audio.write_audiofile(output_audio_path)
    video.close()
    print(f"\n✅ Audio extracted to: {output_audio_path}")
    time_tracker["Extract Audio"] = time.time() - start_time

def separate_audio_with_openunmix(audio_path, vocals_path, bgm_path, log_path):
    """Separates vocals from background music using Open-Unmix (UMX)."""
    if os.path.exists(vocals_path) and os.path.exists(bgm_path):
        print(f"Separated audio files already exist at: {vocals_path} and {bgm_path}")
        return
    start_time = time.time()
    waveform, sample_rate = torchaudio.load(audio_path)
    samples_per_batch = int(sample_rate * BATCH_SIZE)
    num_batches = int(waveform.shape[1] / samples_per_batch) + 1
    
    vocals = torch.zeros_like(waveform, device='cpu')
    bgm = torch.zeros_like(waveform, device='cpu')

    for i in tqdm(range(num_batches), desc="Processing batches", unit="batch"):
        start = i * samples_per_batch
        end = min((i + 1) * samples_per_batch, waveform.shape[1])
        batch = waveform[:, start:end]
        if batch.shape[1] == 0: continue
        
        batch = batch.to(device)
        with open(os.devnull, 'w') as devnull:
            with contextlib.redirect_stdout(devnull), contextlib.redirect_stderr(devnull):
                estimates = predict.separate(
                    batch, rate=sample_rate, device=device,
                    model_str_or_path="umxhq", targets=["vocals", "drums", "bass", "other"], niter=1,
                )
        
        vocals[:, start:end] = estimates["vocals"].cpu()
        bgm[:, start:end] = (estimates["drums"] + estimates["bass"] + estimates["other"]).cpu()
        torch.cuda.empty_cache()

    torchaudio.save(vocals_path, vocals, sample_rate)
    torchaudio.save(bgm_path, bgm, sample_rate)
    print("\n✅ Vocals and Background music Separated using Open-Unmix...")
    time_tracker["Separate Vocals and BGM"] = time.time() - start_time

def split_and_save_audio_segments(vocals_path, segments_folder_name, log_path):
    """Segments vocals based on speaker diarization."""
    print(f"Processing file: {vocals_path}")
    segments_folder = os.path.join(os.path.dirname(vocals_path), segments_folder_name)
    os.makedirs(segments_folder, exist_ok=True)
    if sorted([f for f in os.listdir(segments_folder) if f.endswith('.wav')]):
        print("Split segments already exist")
        return []
    
    print("Loading speaker diarization model...")
    pipe = SpeakerDiarization.from_pretrained(spkr_dyryjson_model_id, use_auth_token=hf_use_auth_token)
    pipe.to(device)
    
    waveform, sample_rate = torchaudio.load(vocals_path)
    waveform = waveform.to(device)
    if waveform.shape[0] > 1: waveform = waveform.mean(0, keepdim=True)
    if sample_rate != SAMPLE_RATE:
        waveform = T.Resample(sample_rate, SAMPLE_RATE).to(device)(waveform)
        sample_rate = SAMPLE_RATE

    pipe.embedding_batch_size = 8
    with ProgressHook() as hook:
        diarization = pipe({'uri': 'audio', 'waveform': waveform, 'sample_rate': sample_rate}, hook=hook)
    
    segments = []
    for idx, (turn, _, speaker) in enumerate(diarization.itertracks(yield_label=True)):
        start, end = turn.start, turn.end
        if (end - start) < 0.5: continue
        
        start_sample, end_sample = int(start * sample_rate), int(end * sample_rate)
        seg_wave = waveform[:, start_sample:end_sample]
        segments.append((start, end, seg_wave))
        out_p = os.path.join(segments_folder, f"segment_{idx + 1}_start_{start:.2f}_end_{end:.2f}.wav")
        torchaudio.save(out_p, seg_wave.cpu(), sample_rate)
    
    del pipe
    torch.cuda.empty_cache()
    print(f"\n✅ Saved {len(segments)} segments to {segments_folder}")

def split_audio_by_timings(audio_path, csv_path, segments_folder_name, log_path):
    """Splits audio using external timing data (e.g., from subtitle tracks)."""
    segments_folder = os.path.join(os.path.dirname(audio_path), segments_folder_name)
    os.makedirs(segments_folder, exist_ok=True)
    df = pd.read_csv(csv_path)
    waveform, sr = torchaudio.load(audio_path)
    results = []

    print(f"Splitting audio into {len(df)} segments based on subtitles...")
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Splitting audio"):
        start, end = float(row['start']), float(row['end'])
        s_smpl, e_smpl = int(start * sr), min(int(end * sr), waveform.shape[1])
        seg = waveform[:, s_smpl:e_smpl]
        seg_file = f"segment_{idx + 1}_start_{start:.2f}_end_{end:.2f}.wav"
        out_p = os.path.join(segments_folder, seg_file)
        torchaudio.save(out_p, seg, sr)
        results.append({"segment_id": idx+1, "text": row['text'], "start": start, "end": end, "speaker_id": 1, "segment_path": out_p})
    
    pd.DataFrame(results).to_csv(csv_path, index=False)
    return csv_path

def transcribe(vocals_path, output_csv_path, segments_folder_name, log_path):
    """Transcribes audio segments using Whisper large-v3."""
    if os.path.exists(output_csv_path):
        print(f"CSV already exists at: {output_csv_path}")
        return
    start_time = time.time()
    seg_f = os.path.join(os.path.dirname(vocals_path), segments_folder_name)
    files = sorted(f for f in os.listdir(seg_f) if f.endswith('.wav'))
    if not files: return []

    print("Loading Whisper model...")
    model = AutoModelForSpeechSeq2Seq.from_pretrained(whisper_model_id, torch_dtype=torch_dtype, low_cpu_mem_usage=True, use_safetensors=True).to(device)
    proc = AutoProcessor.from_pretrained(whisper_model_id)
    pipe = pipeline("automatic-speech-recognition", model=model, tokenizer=proc.tokenizer, feature_extractor=proc.feature_extractor, torch_dtype=torch_dtype, device=device, return_timestamps=True)
    
    results = []
    for f in tqdm(files, desc="Analyzing segments"):
        match = re.search(r'segment_(\d+)_start_(\d+\.\d+)_end_(\d+\.\d+)\.wav', f)
        if not match: continue
        sid, start, end = match.groups()
        p = os.path.join(seg_f, f)
        wv, sr = torchaudio.load(p)
        dur = wv.shape[1] / sr
        wv = torch.mean(wv, dim=0).cpu().numpy()
        
        spk_id = 0
        try:
            with open(os.devnull, 'w') as devnull:
                with contextlib.redirect_stdout(devnull):
                    text = pipe(wv)
            if len(text["text"]) < 300 and dur > 1: spk_id = 1
        except Exception as e:
            log_me(f"ASR error {f}: {e}", log_path)
            text = {"text": ""}
            
        results.append({"segment_id": sid, "text": text["text"], "start": start, "end": end, "speaker_id": spk_id, "segment_path": p})

    if results:
        df = pd.DataFrame(results)
        df['segment_id'] = df['segment_id'].astype(int)
        df.sort_values(by='segment_id').to_csv(output_csv_path, index=False)
        print("\n✅ CSV saved successfully")
    
    del model; torch.cuda.empty_cache()
    time_tracker["Analyze Vocals"] = time.time() - start_time

def speaker_analyze(input_csv_path, output_csv_path, output_folder, log_path):
    """Clusters speakers based on voice embeddings."""
    if os.path.exists(output_csv_path):
        print(f"CSV already exists at: {output_csv_path}")
        return
    df = pd.read_csv(input_csv_path)
    df_f = df[df["speaker_id"] == 1].copy()
    audio_files = df_f["segment_path"].tolist()
    if not audio_files: return

    s_time = time.time()
    encoder = VoiceEncoder()
    embeddings = {}
    for p in tqdm(audio_files, desc="Extracting embeddings"):
        if not os.path.exists(p): continue
        embeddings[p] = encoder.embed_utterance(preprocess_wav(p))

    files = list(embeddings.keys())
    matrix = np.zeros((len(files), len(files)))
    for i in tqdm(range(len(files)), desc="Computing similarity"):
        for j in range(i, len(files)):
            sim = torch.dot(torch.tensor(embeddings[files[i]], device=device), torch.tensor(embeddings[files[j]], device=device)).item()
            matrix[i, j] = matrix[j, i] = sim

    cluster = AgglomerativeClustering(n_clusters=None, metric="precomputed", linkage="average", distance_threshold=1-THRESHOLD_DRJSON).fit(1-matrix)
    labels = {files[i]: cluster.labels_[i] + 1 for i in range(len(files))}
    
    os.makedirs(output_folder, exist_ok=True)
    spk_audio = {}
    for p, spk in labels.items():
        wav = AudioSegment.from_wav(p)
        spk_audio[spk] = spk_audio.get(spk, AudioSegment.empty()) + wav
    
    for spk, aud in spk_audio.items(): aud.export(os.path.join(output_folder, f"Speaker_{spk}.wav"), format="wav")
    for idx, row in df_f.iterrows():
        if row["segment_path"] in labels: df.loc[df["segment_path"] == row["segment_path"], "speaker_id"] = labels[row["segment_path"]]

    df.to_csv(output_csv_path, index=False)
    time_tracker["Analyze speaker"] = time.time() - s_time
    print(f"\n✅ Updated CSV saved at: {output_csv_path}")

def translate(input_csv_path, output_csv_path, tgt_lang, log_path):
    """Translates text content using NLLB-200."""
    if os.path.exists(output_csv_path):
        print(f"CSV already exists at: {output_csv_path}")
        return
    s_time = time.time()
    print("Loading translation model...")
    tok = AutoTokenizer.from_pretrained(facebook_nllb_model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(facebook_nllb_model_name).to(device)
    
    df = pd.read_csv(input_csv_path)
    def trans_text(text):
        if not isinstance(text, str) or not text.strip(): return ""
        try:
            inputs = tok(text, return_tensors="pt", padding=True, truncation=True).to(device)
            i_len = inputs.input_ids.shape[1]
            mx = min(int(i_len * (2 if i_len <= 5 else 1.5 if i_len <= 20 else 1.2)), 200)
            params = {"max_length": mx, "min_length": max(1, min(i_len, mx-5)) if i_len > 5 else None, "num_beams": 5, "repetition_penalty": 1.2}
            res = model.generate(**inputs, forced_bos_token_id=tok.convert_tokens_to_ids([tgt_lang])[0], **{k: v for k, v in params.items() if v is not None})
            return tok.batch_decode(res, skip_special_tokens=True)[0]
        except Exception as e:
            log_me(f"Translation error: {e}", log_path)
            return ""

    tqdm.pandas(desc="Translating")
    df["translated_text"] = df["text"].progress_apply(trans_text)
    df.to_csv(output_csv_path, index=False)
    time_tracker["Translation"] = time.time() - s_time

def generate_audio(vocals_path, csv_path, ref_f, gen_f, lang, log_path):
    """Generates cloned voices for translated segments using XTTS-v2."""
    out_dir = os.path.join(os.path.dirname(vocals_path), gen_f)
    os.makedirs(out_dir, exist_ok=True)
    if sorted([f for f in os.listdir(out_dir) if f.endswith('.wav')]):
        print("Generated audio segments already exist")
        return []
    
    time_start = time.time()
    df = pd.read_csv(csv_path)
    print("Loading model XTTS-V2")
    tts = TTS(xtts_v2_model_id).to(device)
    
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Generating Audio Segments", unit="segment"):
        sid, text, trans = row["segment_id"], row["text"], row["translated_text"]
        if len(str(text)) > 300 or not text or not text.strip(): continue
        
        spk_id, start, end = row["speaker_id"], float(row["start"]), float(row["end"])
        ref_p = os.path.join(ref_f, f"Speaker_{spk_id}.wav") if spk_id else row["segment_path"]
        
        if not os.path.exists(ref_p) or (torchaudio.load(ref_p)[0].shape[1] / torchaudio.load(ref_p)[1] < 1): continue
        
        out_p = os.path.join(out_dir, f"generated_segment_{sid}.wav")
        try:
            with open(os.devnull, 'w') as devnull:
                with contextlib.redirect_stdout(devnull):
                    tts.tts_to_file(text=trans, speaker_wav=ref_p, file_path=out_p, language=lang, length_penalty=4.0, gpt_cond_chunk_len=1)
        except Exception as e: log_me(f"Audio gen error {sid}: {e}", log_path)
        
    time_tracker["Generate Audio"] = time.time() - time_start

def stitch_generated_audio_segments(v_p, b_p, csv_p, seg_f, gen_f, out_a, log_p):
    """Stitches segments into a single track, adjusting speed to fit video timing."""
    if os.path.exists(out_a):
        print(f"Export Audio already exists at: {out_a}")
        return
    s_time = time.time()
    v_wv, sr = torchaudio.load(v_p)
    if sr != SAMPLE_RATE: v_wv = T.Resample(sr, SAMPLE_RATE).to(device)(v_wv.to(device)); sr = SAMPLE_RATE
    
    stitched = torch.zeros_like(v_wv)
    df = pd.read_csv(csv_p)
    prev_end = 0
    
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Stitching Segments"):
        sid, s, e = row["segment_id"], float(row["start"]), float(row["end"])
        p = os.path.join(gen_f, f"generated_segment_{sid}.wav")
        if not os.path.exists(p): p = os.path.join(seg_f, f"segment_{sid}_start_{s:.2f}_end_{e:.2f}.wav")
        if not os.path.exists(p): continue
        
        nxt_s = float(df.iloc[idx+1]["start"]) if idx < len(df)-1 else v_wv.shape[1]/sr
        sw, ssr = torchaudio.load(p)
        if sw.shape[0] > 1: sw = torch.mean(sw, dim=0, keepdim=True)
        if ssr != sr: sw = T.Resample(ssr, sr).to(device)(sw.to(device))
        
        dur, alloc = sw.shape[1]/sr, e - s
        if dur > alloc:
            avail = (nxt_s - e) + (s - prev_end) + alloc
            if dur > avail:
                factor = dur / avail
                log_me(f"Stretch {sid}: {factor:.2f}x", log_p)
                sw = torch.from_numpy(rubberband.time_stretch(sw.cpu().squeeze().numpy(), sr, factor)).unsqueeze(0).to(device)
            e = s + sw.shape[1]/sr

        s_idx = int(s * sr); fit = min(sw.shape[1], stitched.shape[1] - s_idx)
        if fit > 0:
            sw = sw.to(stitched.device)
            if sw.shape[0] != stitched.shape[0]: sw = sw.repeat(stitched.shape[0], 1)
            stitched[:, s_idx:s_idx+fit] = sw[:, :fit]
        prev_end = e

    bgm, bsr = torchaudio.load(b_p)
    if bsr != sr: bgm = T.Resample(bsr, sr).to(device)(bgm.to(device))
    if bgm.shape[1] < stitched.shape[1]: bgm = torch.nn.functional.pad(bgm, (0, stitched.shape[1]-bgm.shape[1]))
    else: bgm = bgm[:, :stitched.shape[1]]
    
    final = (stitched + bgm).cpu()
    torchaudio.save(out_a, final / torch.max(torch.abs(final)), sr)
    time_tracker["Stitch and Merge Audio"] = time.time() - s_time

def export_video(video_path, final_audio_path, output_video_path, log_path):
    """Muxes video and audio using FFmpeg NVENC acceleration."""
    if os.path.exists(output_video_path): return
    try:
        res = subprocess.run([FFPROBE_PATH, "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", video_path], capture_output=True, text=True, check=True)
        dur = float(res.stdout.strip())
    except: return

    cmd = [FFMPEG_PATH, "-hwaccel", "cuda", "-i", video_path, "-i", final_audio_path, "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-y", output_video_path, "-progress", "pipe:1", "-nostats"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    pbar = tqdm(total=dur, unit="s", desc="Exporting video", bar_format="{l_bar}{bar} {n_fmt}/{total_fmt} sec")

    for line in proc.stdout:
        match = re.search(r'time=(\d+:\d+:\d+\.\d+)', line)
        if match:
            h, m, s = map(float, match.group(1).split(":"))
            pbar.n = h * 3600 + m * 60 + s
            pbar.refresh()
    proc.wait(); pbar.close()
    if proc.returncode == 0: print(f"\n✅ Final video exported to: {output_video_path}")

def main():
    Tk().withdraw()
    print("Select a Video File")
    video_path = filedialog.askopenfilename(title="Select a Video File", filetypes=[("Video Files", "*.mp4;*.avi;*.mkv;*.mov;*.flv")])
    if not video_path: return
    
    total_start = time.time()
    tgt_lang, gen_lang = "eng_Latn", "en"
    v_dir, v_name = os.path.split(video_path)
    file_name = os.path.splitext(v_name)[0]
    
    # Path Definitions
    paths = {
        "log": os.path.join(v_dir, f"{file_name}_log.txt"),
        "audio": os.path.join(v_dir, f"{file_name}_audio.wav"),
        "vocals": os.path.join(v_dir, f"{file_name}_vocals.wav"),
        "bgm": os.path.join(v_dir, f"{file_name}_bgm.wav"),
        "seg_f": os.path.join(v_dir, f"{file_name}_split_segments"),
        "gen_f": os.path.join(v_dir, f"{file_name}_generated_audio_segments"),
        "trans_csv": os.path.join(v_dir, f"{file_name}_transcribe.csv"),
        "spk_csv": os.path.join(v_dir, f"{file_name}_speaker_analysis.csv"),
        "trans_csv_out": os.path.join(v_dir, f"{file_name}_translate.csv"),
        "ref_f": os.path.join(v_dir, f"{file_name}_reference_segments"),
        "final_a": os.path.join(v_dir, f"{file_name}_xport_audio.wav"),
        "final_v": os.path.join(v_dir, f"{file_name}_xport_video.mp4")
    }

    extract_audio(video_path, paths["audio"], paths["log"])
    separate_audio_with_openunmix(paths["audio"], paths["vocals"], paths["bgm"], paths["log"])
    
    srt_p = os.path.join(v_dir, f"{file_name}.srt")
    sub_csv = get_subtitles(video_path, srt_p, paths["trans_csv"], paths["log"])
    
    if sub_csv:
        print("✅ Found English subtitles. Using them for transcription.")
        split_audio_by_timings(paths["vocals"], sub_csv, paths["seg_f"], paths["log"])
    else:
        print("ℹ️ No English subtitles found. Proceeding with Whisper...")
        split_and_save_audio_segments(paths["vocals"], paths["seg_f"], paths["log"])
        transcribe(paths["vocals"], paths["trans_csv"], paths["seg_f"], paths["log"])

    speaker_analyze(paths["trans_csv"], paths["spk_csv"], paths["ref_f"], paths["log"])
    
    if sub_csv and gen_lang == "en":
        df = pd.read_csv(paths["spk_csv"])
        df['translated_text'] = df['text']
        df.to_csv(paths["trans_csv_out"], index=False)
        time_tracker["Translation"] = 0
    else:
        translate(paths["spk_csv"], paths["trans_csv_out"], tgt_lang, paths["log"])

    generate_audio(paths["vocals"], paths["trans_csv_out"], paths["ref_f"], paths["gen_f"], gen_lang, paths["log"])
    stitch_generated_audio_segments(paths["vocals"], paths["bgm"], paths["trans_csv_out"], paths["seg_f"], paths["gen_f"], paths["final_a"], paths["log"])
    export_video(video_path, paths["final_a"], paths["final_v"], paths["log"])

    time_tracker["Total Time"] = time.time() - total_start
    print("\n" + "="*40 + "\n      PERFORMANCE SUMMARY\n" + "="*40)
    print(tabulate([[s, format_duration(t)] for s, t in time_tracker.items()], headers=["Step", "Duration"], tablefmt="pretty") + "\n" + "="*40)

if __name__ == "__main__":
    main()
