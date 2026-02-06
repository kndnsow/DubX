"""
DubX - Project Dub Graphical User Interface
Created by: kndnsow
License: MIT
Copyright (c) 2026 kndnsow

Description: A professional PyQt6 interface for visual subtitle editing,
            speaker diarization adjustment, and manual voice generation.
            Provides synchronized video/vocal playback and frame capture.
"""

import os
import re
import sys
import cv2
import csv
import math
import json
import torch
import subprocess
import torchaudio
import numpy as np
import pandas as pd
import soundfile as sf
import time
from TTS.api import TTS
from openunmix import predict
import torchaudio.transforms as T
import pyrubberband as rubberband
from sklearn.cluster import AgglomerativeClustering
from resemblyzer import VoiceEncoder, preprocess_wav
from moviepy.video.io.VideoFileClip import VideoFileClip
from PyQt6.QtMultimediaWidgets import QVideoWidget
from PyQt6.QtCore import Qt, QUrl, QTimer, QEvent
from PyQt6.QtGui import QAction, QPixmap, QIcon
from PyQt6.QtMultimedia import QMediaPlayer, QAudioOutput
from PyQt6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout, QPushButton,
    QLabel, QTableWidget, QTableWidgetItem, QFileDialog, QComboBox,
    QMenuBar, QMainWindow, QCheckBox, QScrollArea, QGridLayout,
    QMessageBox, QDialog, QProgressDialog
)

# Set STDOUT to UTF-8 for emoji support in console
sys.stdout.reconfigure(encoding='utf-8')

# Constants
BATCH_SIZE = 30
SAMPLE_RATE = 16000
THRESHOLD_DRJSON = 0.8

# Environment Portability Setup
if getattr(sys, 'frozen', False):
    script_dir = os.path.dirname(os.path.abspath(sys.executable))
else:
    script_dir = os.path.dirname(os.path.abspath(__file__))

models_dir = os.path.join(script_dir, "Models")
os.environ["HF_HOME"] = os.path.join(models_dir, "huggingface")
os.environ["TORCH_HOME"] = os.path.join(models_dir, "torch")
os.environ["TTS_HOME"] = os.path.join(models_dir, "tts")
os.environ["COQUI_TOS_AGREED"] = "1"

# Hardware Acceleration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch_dtype = torch.float16 if torch.cuda.is_available() and torch.cuda.get_device_capability(device)[0] >= 7 else torch.float32
print(f"Using device: {device} & torch dtype: {torch_dtype}")

# Model Config
xtts_v2_model_id = "tts_models/multilingual/multi-dataset/xtts_v2"
tts = None

class VideoEditorGUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("DubX - Project Dub Professional Editor")
        self.setGeometry(100, 100, 1200, 600)
        self.showMaximized()
        
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)
        
        self.setup_menu_bar()
        self.setup_left_panel(main_layout)
        self.setup_right_panel(main_layout)
        
        # Audio/Video Player Initialization
        self.media_player = QMediaPlayer()
        self.audio_output = QAudioOutput()
        self.media_player.setAudioOutput(self.audio_output)
        self.media_player.setVideoOutput(self.video_widget)
        self.video_widget.installEventFilter(self)
        
        # Performance Tracking
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.highlight_active_row)
        
        self.video_path = ""
        self.csv_data = None

    def setup_menu_bar(self):
        """Initializes the top application menu."""
        menu_bar = QMenuBar(self)
        self.setMenuBar(menu_bar)
        file_menu = menu_bar.addMenu("File")
        
        load_video_action = QAction("Load Video", self)
        load_video_action.triggered.connect(self.load_video)
        file_menu.addAction(load_video_action)
        
        save_csv_action = QAction("Save CSV", self)
        save_csv_action.triggered.connect(self.save_csv)
        file_menu.addAction(save_csv_action)
        
        clear_all_action = QAction("Clear All", self)
        clear_all_action.triggered.connect(self.clear_all)
        file_menu.addAction(clear_all_action)
        
        export_video_action = QAction("Export", self)
        export_video_action.triggered.connect(self.post_production)
        menu_bar.addAction(export_video_action)

    def setup_left_panel(self, main_layout):
        """Creates the subtitle table and playback controls."""
        left_layout = QVBoxLayout()
        controls_layout = QHBoxLayout()
        
        # Navigation Buttons
        rewind_5s_btn = QPushButton("⇐")
        rewind_5s_btn.clicked.connect(self.rewind_5s)
        rewind_frame_btn = QPushButton("⟪")
        rewind_frame_btn.clicked.connect(self.rewind_frame)
        forward_frame_btn = QPushButton("⟫")
        forward_frame_btn.clicked.connect(self.forward_frame)
        forward_5s_btn = QPushButton("⇒")
        forward_5s_btn.clicked.connect(self.forward_5s)
        
        for btn in [rewind_5s_btn, rewind_frame_btn, forward_frame_btn, forward_5s_btn]:
            btn.setFixedSize(50, 30)
            btn.setStyleSheet("font-size: 16px;")
            controls_layout.addWidget(btn)
        
        # Speed Control
        self.speed_selector = QComboBox()
        self.speed_selector.addItems(["1.0x", "1.5x", "2.0x", "2.25x"])
        self.speed_selector.currentIndexChanged.connect(self.change_playback_speed)
        controls_layout.addWidget(QLabel("Speed:"))
        controls_layout.addWidget(self.speed_selector)
        
        # Data Table
        self.table = QTableWidget()
        self.table.setColumnCount(6)
        self.table.setHorizontalHeaderLabels(["segment_id", "subtitle", "speaker_id", "Is Ref?", "Actions", "info"])
        
        left_layout.addLayout(controls_layout)
        left_layout.addWidget(self.table)
        main_layout.addLayout(left_layout, 2)

    def setup_right_panel(self, main_layout):
        """Creates the video preview and speaker gallery."""
        right_layout = QVBoxLayout()
        self.video_widget = QVideoWidget()
        self.video_widget.setFixedSize(426, 240)
        right_layout.addWidget(self.video_widget)
        
        self.speaker_scroll_area = QScrollArea()
        self.speaker_scroll_area.setWidgetResizable(True)
        self.speaker_widget = QWidget()
        self.speaker_grid_layout = QGridLayout()
        self.speaker_widget.setLayout(self.speaker_grid_layout)
        self.speaker_scroll_area.setWidget(self.speaker_widget)
        right_layout.addWidget(self.speaker_scroll_area)
        main_layout.addLayout(right_layout, 1)

    def load_video(self):
        """Standard PyQt video loader with automated pre-production trigger."""
        path, _ = QFileDialog.getOpenFileName(self, "Open Video", "", "Videos (*.mp4 *.avi *.mov *.mkv)")
        if not path: return
        self.video_path = path
        
        # Automated Pre-production
        self.pre_production()
        self.load_csv()
        
        v_dir = os.path.dirname(self.video_path)
        base = os.path.splitext(os.path.basename(self.video_path))[0]
        self.vocals_path = os.path.join(v_dir, f"{base}_vocals.wav")
        
        # Sync Players
        self.media_player.setSource(QUrl.fromLocalFile(path))
        if not hasattr(self, "video_audio_output"): self.video_audio_output = QAudioOutput()
        self.media_player.setAudioOutput(self.video_audio_output)
        self.video_audio_output.setVolume(0) # Mute primary
        self.media_player.play()
        
        if hasattr(self, 'audio_player'): self.audio_player.stop()
        self.audio_player = QMediaPlayer()
        self.audio_player_output = QAudioOutput()
        self.audio_player.setAudioOutput(self.audio_player_output)
        self.audio_player.setSource(QUrl.fromLocalFile(self.vocals_path))
        self.audio_player_output.setVolume(1.0)
        self.audio_player.play()
        
        self.media_player.positionChanged.connect(self.sync_audio)
        self.timer.start(100)

    def load_csv(self):
        """Hydrates the UI with transcription and speaker identification data."""
        if not self.video_path: return
        v_dir = os.path.dirname(self.video_path)
        base = os.path.splitext(os.path.basename(self.video_path))[0]
        csv_p = os.path.join(v_dir, f"{base}_updated_speaker_analysis.csv")
        
        if os.path.exists(csv_p):
            print("Loading updated analysis.")
            self.load_old_btns()
        else:
            csv_p = os.path.join(v_dir, f"{base}_speaker_analysis.csv")
            if not os.path.exists(csv_p): return
        
        self.csv_data = pd.read_csv(csv_p)
        self.csv_data.columns = [c.lower() for c in self.csv_data.columns]
        self.table.setRowCount(len(self.csv_data))
        
        for i, row in self.csv_data.iterrows():
            self.table.setItem(i, 0, QTableWidgetItem(str(row["segment_id"])))
            self.table.setItem(i, 1, QTableWidgetItem(str(row["subtitle"])))
            self.table.setItem(i, 2, QTableWidgetItem(str(row["speaker_id"])))
            
            check = QCheckBox()
            check.setChecked(row["is_reference"] != 0)
            check.stateChanged.connect(lambda s, idx=i: self.update_reference_state(idx, s))
            c_w = QWidget(); c_l = QHBoxLayout(c_w); c_l.addWidget(check)
            c_l.setAlignment(Qt.AlignmentFlag.AlignCenter); c_l.setContentsMargins(0, 0, 0, 0)
            self.table.setCellWidget(i, 3, c_w)
            
            # Action Cluster
            p_b = QPushButton("▶️"); c_b = QPushButton("📷"); s_b = QPushButton("🔄️"); g_b = QPushButton("🤖"); gp_b = QPushButton("🔊")
            for b_ in (p_b, c_b, s_b, g_b, gp_b):
                b_.setFixedSize(25, 25); b_.setStyleSheet("font-size: 16px;")
            
            p_b.clicked.connect(lambda _, sid=row["segment_id"]: self.play_segment(sid))
            c_b.clicked.connect(lambda _, r=row: self.capture_frame(r))
            s_b.clicked.connect(lambda _, r=row: self.sync_speaker_id(r))
            g_b.clicked.connect(lambda _, sid=row["segment_id"]: self.generate_audio(sid))
            gp_b.clicked.connect(lambda _, sid=row["segment_id"]: self.play_generated_audio(sid))
            
            l = QHBoxLayout(); l.setContentsMargins(0, 0, 0, 0); l.setSpacing(5)
            for b in [p_b, c_b, s_b, g_b, gp_b]: l.addWidget(b)
            w = QWidget(); w.setLayout(l)
            self.table.setCellWidget(i, 4, w)
            
        self.table.resizeColumnsToContents()
        self.table.setSortingEnabled(True)

    def generate_audio(self, segment_id):
        """Fidelity cloning: XTTS-V2 generation with UI progress blocking."""
        global tts
        v_dir, v_name = os.path.split(self.video_path)
        base = os.path.splitext(v_name)[0]
        log_p = os.path.join(v_dir, f"{base}_log.txt")
        ref_dir = os.path.join(v_dir, f"{base}_reference_segments")
        gen_dir = os.path.join(v_dir, f"{base}_generated_audio_segments")
        
        self.save_csv()
        df = pd.read_csv(os.path.join(v_dir, f"{base}_updated_speaker_analysis.csv"))
        row = df[df['segment_id'] == segment_id].iloc[0]
        
        os.makedirs(gen_dir, exist_ok=True)
        spk_id = str(row['speaker_id'])
        self.marge_reference(spk_id, ref_dir, log_p)
        
        ref_path = os.path.join(ref_dir, f"speaker_{spk_id}.wav")
        out_path = os.path.join(gen_dir, f"generated_segment_{segment_id}.wav")
        
        msg = "Initial Loading XTTS-V2..." if tts is None else "Generating Speech..."
        prog = QProgressDialog(msg, None, 0, 0, self)
        prog.setWindowTitle("AI Synthesis"); prog.setWindowModality(Qt.WindowModality.ApplicationModal)
        prog.show(); QApplication.processEvents()
        
        if tts is None: tts = TTS(xtts_v2_model_id).to(device)
        try:
            tts.tts_to_file(
                text=str(row['subtitle']), speaker_wav=ref_path, file_path=out_path, language="en", length_penalty=1.0, gpt_cond_chunk_len=1
            )
        except Exception as e:
            self.log_me(f"Error {segment_id}: {e}", log_p)
            QMessageBox.critical(self, "Synthesizer Error", str(e))
        finally: prog.close()

    def play_generated_audio(self, segment_id):
        """Logic parity: Plays AI voice while jumping video to correct timeline."""
        v_dir = os.path.dirname(self.video_path); base = os.path.splitext(os.path.basename(self.video_path))[0]
        gen_dir = os.path.join(v_dir, f"{base}_generated_audio_segments")
        start = self.csv_data[self.csv_data['segment_id'] == segment_id]['start'].iloc[0]
        p = os.path.join(gen_dir, f"generated_segment_{segment_id}.wav")
        
        if not os.path.exists(p): self.generate_audio(segment_id)
        
        if hasattr(self, "audio_player"): self.audio_player.stop()
        if not hasattr(self, "gp_player"):
            self.gp_player = QMediaPlayer(); self.gp_out = QAudioOutput()
            self.gp_player.setAudioOutput(self.gp_out); self.gp_out.setVolume(1.0)
        
        self.gp_player.setSource(QUrl.fromLocalFile(p))
        self.gp_player.play()
        self.media_player.setPosition(int(float(start) * 1000)); self.media_player.play()
        self.gp_player.mediaStatusChanged.connect(self.restore_original_audio)

    def restore_original_audio(self, status):
        """Fidelity fix: Restores source audio sync once AI preview ends."""
        if status == QMediaPlayer.MediaStatus.EndOfMedia:
            self.gp_player.stop()
            if hasattr(self, "audio_player"):
                self.audio_player.setSource(QUrl.fromLocalFile(self.vocals_path))
                self.audio_player.setPosition(self.media_player.position())
                self.audio_player.play()

    def marge_reference(self, speaker_id, output_folder, log_path):
        """Combines all 'is_reference' marked segments for targeted voice cloning."""
        os.makedirs(output_folder, exist_ok=True)
        ref_group = self.csv_data[(self.csv_data["is_reference"] == 1) & (self.csv_data["speaker_id"].astype(str) == str(speaker_id))]
        
        combined = []; sr_set = None
        for _, row in ref_group.iterrows():
            try:
                a, sr = sf.read(row["segment_path"])
                if sr_set is None: sr_set = sr
                combined.append(a)
            except Exception as e: self.log_me(f"Read error {row['segment_path']}: {e}", log_path)
            
        if combined:
            wav = np.concatenate(combined, axis=0)
            if (len(wav) / sr_set) > 10:
                s = 1.3 if len(wav)/sr_set >= 15 else math.log(len(wav)/sr_set + 5)
                try: wav = rubberband.time_stretch(wav, sr_set, s)
                except: pass
            sf.write(os.path.join(output_folder, f"speaker_{speaker_id}.wav"), wav, sr_set)

    def load_old_btns(self):
        """Gallery restoration: Reloads existing speaker thumbnails into the browser."""
        v_dir = os.path.dirname(self.video_path); base = os.path.splitext(os.path.basename(self.video_path))[0]
        t_dir = os.path.join(v_dir, f"{base}_speaker_thumbnail")
        os.makedirs(t_dir, exist_ok=True)
        for f in os.listdir(t_dir):
            if f.endswith(".png"):
                sid = os.path.splitext(f)[0]
                px = QPixmap(os.path.join(t_dir, f)).scaled(100, 100, Qt.AspectRatioMode.KeepAspectRatio)
                self.create_speaker_btn(sid, px)
        self.refresh_speaker_labels()

    def update_reference_state(self, row, state):
        self.csv_data.at[row, "is_reference"] = int(state == Qt.CheckState.Checked)
        self.refresh_speaker_labels()

    def save_csv(self):
        """Persistence: Writes table state back to the 'updated' tracking file."""
        if self.csv_data is None: return
        for r in range(self.table.rowCount()):
            self.csv_data.at[r, "subtitle"] = self.table.item(r, 1).text()
            self.csv_data.at[r, "speaker_id"] = self.table.item(r, 2).text()
            cw = self.table.cellWidget(r, 3)
            if cw: self.csv_data.at[r, "is_reference"] = int(cw.findChild(QCheckBox).isChecked())

        self.csv_data['segment_id'] = self.csv_data['segment_id'].astype(int)
        v_dir = os.path.dirname(self.video_path); base = os.path.splitext(os.path.basename(self.video_path))[0]
        self.csv_data.to_csv(os.path.join(v_dir, f"{base}_updated_speaker_analysis.csv"), index=False)

    def rewind_5s(self): p = self.media_player.position(); self.media_player.setPosition(max(0, p - 5000))
    def forward_5s(self): p = self.media_player.position(); self.media_player.setPosition(p + 5000)
    def rewind_frame(self): self.media_player.pause(); self.media_player.setPosition(max(0, self.media_player.position() - 100))
    def forward_frame(self): self.media_player.pause(); self.media_player.setPosition(self.media_player.position() + 100)
    
    def highlight_active_row(self):
        """Auto-scroll logic: Follows playback to highlight currently active subtitle row."""
        if self.csv_data is None: return
        curr = self.media_player.position() / 1000
        for r in range(self.table.rowCount()):
            sid = int(self.table.item(r, 0).text())
            sr = self.csv_data[self.csv_data['segment_id'] == sid].iloc[0]
            if sr['start'] <= curr <= sr['end']:
                self.table.selectRow(r); break

    def play_segment(self, sid):
        s = self.csv_data[self.csv_data['segment_id'] == sid]['start'].iloc[0]
        self.media_player.setPosition(int(float(s) * 1000)); self.media_player.play(); self.audio_player.play()

    def capture_frame(self, row):
        """Social gallery feature: Visual thumbnail capture and button generation."""
        cap = cv2.VideoCapture(self.video_path); cap.set(cv2.CAP_PROP_POS_MSEC, self.media_player.position())
        rt, f = cap.read(); cap.release()
        if not rt: return
        v_dir = os.path.dirname(self.video_path); base = os.path.splitext(os.path.basename(self.video_path))[0]
        t_dir = os.path.join(v_dir, f"{base}_speaker_thumbnail"); os.makedirs(t_dir, exist_ok=True)
        p = os.path.join(t_dir, f"{row['speaker_id']}.png"); cv2.imwrite(p, f)
        px = QPixmap(p).scaled(100, 100, Qt.AspectRatioMode.KeepAspectRatio)
        self.create_speaker_btn(str(row["speaker_id"]), px)

    def create_speaker_btn(self, sid, px):
        """Injects a speaker selector bubble into the right panel."""
        for i in range(self.speaker_grid_layout.count()):
            w_ = self.speaker_grid_layout.itemAt(i).widget()
            if w_ and w_.property("sid") == sid: return
        
        w = QWidget(); ly = QVBoxLayout(w); ly.setSpacing(0); ly.setContentsMargins(0, 0, 0, 0)
        btn = QPushButton(); btn.setIcon(QIcon(px)); btn.setIconSize(px.size()); btn.setFixedSize(110, 70)
        lbl = QLabel(); self.update_speaker_label(sid, lbl)
        ly.addWidget(btn); ly.addWidget(lbl)
        w.setProperty("sid", sid); w.setProperty("label", lbl); btn.clicked.connect(lambda: self.update_selected_speaker_id(sid))
        
        c = self.speaker_grid_layout.count()
        self.speaker_grid_layout.addWidget(w, c // 4, c % 4)

    def update_selected_speaker_id(self, sid):
        r = self.table.currentRow()
        if r >= 0:
            self.table.setItem(r, 2, QTableWidgetItem(str(sid)))
            self.sync_speaker_id(r); self.refresh_speaker_labels()

    def update_speaker_label(self, sid, label):
        """Calculates global occurrences for a specific speaker identity."""
        c = ref = 0
        for r in range(self.table.rowCount()):
            if self.table.item(r, 2).text() == str(sid):
                c += 1
                if self.table.cellWidget(r, 3).findChild(QCheckBox).isChecked(): ref += 1
        label.setText(f"Spk {sid} [{ref}]/({c})")

    def refresh_speaker_labels(self):
        for i in range(self.speaker_grid_layout.count()):
            w = self.speaker_grid_layout.itemAt(i).widget()
            if w: self.update_speaker_label(w.property("sid"), w.property("label"))

    def change_playback_speed(self, i): self.media_player.setPlaybackRate([1.0, 1.5, 2.0, 2.25][i])

    def sync_audio(self, p):
        if hasattr(self, "audio_player") and abs(self.audio_player.position() - p) > 500: self.audio_player.setPosition(p)

    def sync_speaker_id(self, idx):
        """Global update: Re-diarizes all segments matching the changed speaker ID."""
        r = idx if isinstance(idx, int) else idx.name
        old = str(self.csv_data.at[r, "speaker_id"]); new = self.table.item(r, 2).text()
        if old == new: return
        self.csv_data.loc[self.csv_data["speaker_id"].astype(str) == old, "speaker_id"] = new
        for r_ in range(self.table.rowCount()):
            if self.table.item(r_, 2).text() == old: self.table.setItem(r_, 2, QTableWidgetItem(new))

    def remove_speaker_button(self, widget):
        """Deletion logic: Removes speaker identity from gallery and deletes its disk thumbnail."""
        sid = widget.property("sid")
        v_dir = os.path.dirname(self.video_path); base = os.path.splitext(os.path.basename(self.video_path))[0]
        t_dir = os.path.join(v_dir, f"{base}_speaker_thumbnail")
        img_p = os.path.join(t_dir, f"{sid}.png")
        for i in reversed(range(self.speaker_grid_layout.count())):
            item = self.speaker_grid_layout.itemAt(i)
            if item.widget() == widget:
                widget.deleteLater(); self.speaker_grid_layout.removeItem(item); break
        if os.path.exists(img_p):
            try: os.remove(img_p)
            except: pass
        self.refresh_speaker_labels()

    def play_pause_video(self):
        """Standard playback toggle shared by spacebar and mouse click events."""
        if self.media_player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            self.media_player.pause()
            if hasattr(self, "audio_player"): self.audio_player.pause()
            if hasattr(self, "gp_player"): self.gp_player.pause()
        else:
            self.media_player.play()
            if hasattr(self, "audio_player"): self.audio_player.play()

    def eventFilter(self, obj, event):
        """Interprets visual clicks on the video widget as play/pause toggles."""
        if obj == self.video_widget and event.type() == QEvent.Type.MouseButtonPress:
            self.play_pause_video(); return True
        return super().eventFilter(obj, event)

    def clear_all(self):
        if self.media_player: self.media_player.stop()
        self.video_path = ""; self.csv_data = None; self.table.setRowCount(0)

    def log_me(self, err, path="log.txt"):
        with open(path, "a" if os.path.exists(path) else "x", encoding="utf-8") as f: f.write(err + "\n")

    def clean_subtitle_text(self, t):
        if re.search(r"{\\an\d+}|{.*?Kara Effector.*?}", t): return None
        c = re.sub(r"<[^>]+>|{.*?}", "", t); return re.sub(r"\.{2,}", ".", c).strip() or None

    def get_subtitle(self, v_p, s_p, c_p, l_p):
        """FFmpeg probing for subtitle track 1:1 extraction."""
        if os.path.exists(c_p): return
        subprocess.run(["ffmpeg", "-i", v_p, "-map", "0:s:0", s_p, "-y", "-loglevel", "error"])
        if os.path.exists(s_p):
            with open(s_p, "r", encoding="utf-8") as f: content = f.read()
            p = re.compile(r"(\d+)\n(\d{2}:\d{2}:\d{2},\d{3}) --> (\d{2}:\d{2}:\d{2},\d{3})\n(.*?)\n\n", re.DOTALL)
            subs = p.findall(content)
            with open(c_p, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f); w.writerow(["start_time", "end_time", "subtitle"])
                for _, s, e, t in subs:
                    cl = self.clean_subtitle_text(t.replace("\n", " "))
                    if cl: w.writerow([s, e, cl])

    def extract_audio(self, v_p, a_p, l_p):
        if os.path.exists(a_p): return
        vc = VideoFileClip(v_p); vc.audio.write_audiofile(a_p); vc.close()

    def separate_audio_vocal(self, a_p, v_p, b_p, l_p):
        """Batch-optimized UMX separation with PyQt progress visibility."""
        if os.path.exists(v_p): return
        w, sr = torchaudio.load(a_p); w = w.to(device)
        b_count = (w.shape[1] + int(sr*BATCH_SIZE)-1) // int(sr*BATCH_SIZE)
        vo = torch.zeros_like(w); bg = torch.zeros_like(w)
        
        pr = QProgressDialog("Vocal Separation...", "Cancel", 0, b_count, self)
        pr.setWindowTitle("Separating Channels"); pr.show()
        
        for i in range(b_count):
            if pr.wasCanceled(): return
            pr.setValue(i); QApplication.processEvents()
            s, e = i*int(sr*BATCH_SIZE), min((i+1)*int(sr*BATCH_SIZE), w.shape[1])
            est = predict.separate(w[:, s:e], rate=sr, device=device, model_str_or_path="umxhq", niter=1)
            vo[:, s:e], bg[:, s:e] = est["vocals"].cpu(), (est["drums"]+est["bass"]+est["other"]).cpu()
        torchaudio.save(v_p, vo.cpu(), sr); torchaudio.save(b_p, bg.cpu(), sr)

    def split_and_save_audio_segments(self, v_p, sc_p, tc_p, s_f, l_p):
        """Slices the source vocal track into analyzed segments with full metadata preservation."""
        sd = os.path.join(os.path.dirname(v_p), s_f); os.makedirs(sd, exist_ok=True)
        if os.path.exists(tc_p): return
        w, sr = torchaudio.load(v_p); w = w.to(device)
        with open(sc_p, "r", encoding="utf-8") as f: subs = list(csv.DictReader(f))
        
        pr = QProgressDialog("Splitting Segments...", "Cancel", 0, len(subs), self); pr.show()
        res = []
        for i, r in enumerate(subs):
            if pr.wasCanceled(): return
            pr.setValue(i); QApplication.processEvents()
            def t_ (ts): return sum(x*float(t) for x,t in zip([3600,60,1,1/1000], ts.replace(","," : ").split(" : ")))
            s, e = t_(r["start_time"]), t_(r["end_time"])
            torchaudio.save(os.path.join(sd, f"segment_{i+1}.wav"), w[:, int(s*sr):int(e*sr)].cpu(), sr)
            res.append({"segment_id": i+1, "start": s, "end": e, "subtitle": r["subtitle"], "speaker_id": 1, "is_reference": 1, "segment_path": os.path.join(sd, f"segment_{i+1}.wav")})
        pd.DataFrame(res).to_csv(tc_p, index=False)

    def speaker_analyze(self, i_c, o_c, l_p):
        """Automated Agglomerative Clustering with progress dialog feedback."""
        if os.path.exists(o_c): return
        df = pd.read_csv(i_c); fs = df[df["speaker_id"] == 1]["segment_path"].tolist()
        if not fs: return
        pr = QProgressDialog("Analyzing Voice Similarity...", "Cancel", 0, len(fs), self); pr.show()
        en = VoiceEncoder(); ems = {}
        for i, p in enumerate(fs):
            if pr.wasCanceled(): return
            pr.setValue(i); QApplication.processEvents(); ems[p] = en.embed_utterance(preprocess_wav(p))
        pl = list(ems.keys()); c = len(pl); m = np.zeros((c,c))
        for i in range(c):
            for j in range(i,c):
                sv = torch.dot(torch.tensor(ems[pl[i]]), torch.tensor(ems[pl[j]])).item(); m[i,j]=m[j,i]=sv
        cl = AgglomerativeClustering(n_clusters=None, metric="precomputed", linkage="average", distance_threshold=0.25).fit(1-m)
        ls = {pl[i]: cl.labels_[i]+1 for i in range(c)}
        for idx, r in df.iterrows():
            if r["segment_path"] in ls: df.at[idx, "speaker_id"] = ls[r["segment_path"]]
        df.to_csv(o_c, index=False)

    def pre_production(self):
        """Batch-mode initialization: Subtitle, Audio, Vocal Separation, Segmentation, and Analysis."""
        p = self.video_path; d = os.path.dirname(p); b = os.path.splitext(os.path.basename(p))[0]
        pts = { "log": os.path.join(d, f"{b}_log.txt"), "srt": os.path.join(d, f"{b}_subtitle.srt"), "sc": os.path.join(d, f"{b}_subtitle.csv"),
                "au": os.path.join(d, f"{b}_audio.wav"), "vo": os.path.join(d, f"{b}_vocals.wav"), "bg": os.path.join(d, f"{b}_bgm.wav"),
                "tc": os.path.join(d, f"{b}_transcribe.csv"), "oc": os.path.join(d, f"{b}_speaker_analysis.csv") }
        self.get_subtitle(p, pts["srt"], pts["sc"], pts["log"])
        self.extract_audio(p, pts["au"], pts["log"])
        self.separate_audio_vocal(pts["au"], pts["vo"], pts["bg"], pts["log"])
        self.split_and_save_audio_segments(pts["vo"], pts["sc"], pts["tc"], f"{b}_split_segments", pts["log"])
        self.speaker_analyze(pts["tc"], pts["oc"], pts["log"])

    def post_production(self):
        """Finalization sequence: Audio stitching followed by full-fidelity video muxing."""
        p = self.video_path; d = os.path.dirname(p); b = os.path.splitext(os.path.basename(p))[0]
        pts = { "log": os.path.join(d, f"{b}_log.txt"), "vo": os.path.join(d, f"{b}_vocals.wav"), "bg": os.path.join(d, f"{b}_bgm.wav"),
                "cs": os.path.join(d, f"{b}_updated_speaker_analysis.csv"), "sf": f"{b}_split_segments", "gf": f"{b}_generated_audio_segments",
                "oa": os.path.join(d, f"{b}_xport_audio.wav"), "ov": os.path.join(d, f"{b}_xport_video.mp4"), "st": os.path.join(d, f"{b}_subtitle.srt"), "ag": os.path.join(d, f"{b}_audio.wav") }
        self.stitch_generated_audio_segments(pts["vo"], pts["bg"], pts["cs"], os.path.join(d, pts["sf"]), os.path.join(d, pts["gf"]), pts["oa"], pts["log"])
        self.export_video(p, pts["st"], pts["ag"], pts["oa"], pts["ov"], pts["log"])

    def stitch_generated_audio_segments(self, v_p, b_p, csv_p, seg_d, gen_d, out_a, log_p):
        """Audio assembler: Merges original clips and AI synthesis into a final broadcast-ready track."""
        if os.path.exists(out_a): return
        w, sr = torchaudio.load(v_p); st = torch.zeros_like(w); df = pd.read_csv(csv_p)
        pr = QProgressDialog("Mastering Audio...", None, 0, len(df), self); pr.show()
        for i, r in enumerate(df.itertuples(), 1):
            pr.setValue(i); QApplication.processEvents()
            p = os.path.join(gen_d, f"generated_segment_{r.segment_id}.wav")
            if not os.path.exists(p): p = os.path.join(seg_d, f"segment_{r.segment_id}.wav")
            if os.path.exists(p):
                sw, ssr = torchaudio.load(p)
                if ssr != sr: sw = T.Resample(ssr, sr).to(device)(sw.to(device))
                idx, ex = int(float(r.start)*sr), int(float(r.start)*sr)+sw.shape[1]
                if ex <= st.shape[1]: st[:, idx:ex] = sw.cpu()
        bg, _ = torchaudio.load(b_p); bg = bg[:, :st.shape[1]]; fn = (st + bg); fn /= torch.max(torch.abs(fn))
        torchaudio.save(out_a, fn.cpu(), sr); pr.close()

    def export_video(self, v_p, s_p, og_a, out_a, out_v, log_p):
        """Professional Muxer: Combines all streams with metadata titles and real-time GUI progress."""
        if os.path.exists(out_v): return
        try:
            res = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", v_p], capture_output=True, text=True, check=True)
            dur = float(res.stdout.strip())
        except: return
        
        # High-Fidelity Commands with Metata and Progress Parsing
        cmd = ["ffmpeg", "-hwaccel", "cuda", "-i", v_p, "-i", out_a, "-i", og_a, "-i", s_p, "-map", "0:v:0", "-map", "1:a:0", "-map", "2:a:0", "-map", "3:s:0", "-c:v", "copy", "-c:a", "aac", "-c:s", "mov_text", "-metadata:s:a:0", "title=DubX AI Audio", "-metadata:s:a:1", "title=Original Audio", "-y", out_v, "-progress", "pipe:1", "-nostats"]
        pr = QProgressDialog("Exporting Final Master...", "Cancel", 0, dur, self)
        pr.setWindowTitle("Rendering Production Video"); pr.show()
        
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for ln in proc.stdout:
            m = re.search(r'time=(\d+):(\d+):(\d+\.\d+)', ln)
            if m:
                h, m_, s = map(float, m.groups()); pr.setValue(h*3600+m_*60+s); QApplication.processEvents()
                if pr.wasCanceled(): proc.terminate(); return
        proc.wait(); pr.setValue(dur); pr.close()
        if proc.returncode == 0: QMessageBox.information(self, "Export Complete", f"Saved to: {out_v}")

if __name__ == "__main__":
    app = QApplication(sys.argv); win = VideoEditorGUI(); win.show(); sys.exit(app.exec())
