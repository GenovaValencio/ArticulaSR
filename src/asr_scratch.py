import difflib
import json
import math
import subprocess
import wave
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SAMPLE_RATE = 16000
N_FFT = 400          # 25 ms @ 16 kHz
HOP_LENGTH = 160     # 10 ms @ 16 kHz
N_MELS = 80
CHARS = list(" abcdefghijklmnopqrstuvwxyz")  # index 0 = CTC blank ("<blank>")

COMMON_LEXICON_ID = {
    "halo", "selamat", "pagi", "siang", "sore", "malam", "semuanya", "nama", "saya",
    "kami", "dari", "kelompok", "akan", "mempresentasikan", "menjelaskan", "tentang",
    "proyek", "sistem", "aplikasi", "ini", "adalah", "untuk", "membantu", "pengguna",
    "dalam", "melakukan", "analisis", "data", "hasil", "penelitian", "metode", "yang",
    "digunakan", "pertama", "kedua", "ketiga", "kesimpulan", "terima", "kasih",
    "satu", "dua", "tiga", "empat", "lima", "baik", "perkenalkan", "hari", "ini",
}

COMMON_LEXICON_EN = {
    "hello", "good", "morning", "afternoon", "evening", "everyone", "my", "name", "is",
    "we", "are", "from", "group", "today", "will", "present", "explain", "about",
    "our", "project", "system", "application", "this", "to", "help", "users", "with",
    "data", "analysis", "results", "research", "method", "used", "first", "second",
    "third", "conclusion", "thank", "you", "one", "two", "three", "four", "five",
}


class CharTokenizer:
    """Tokenizer karakter sederhana tanpa kosakata pre-trained."""

    def __init__(self, chars=None):
        self.chars = list(chars) if chars is not None else list(CHARS)
        self.blank_id = 0
        self.char_to_id = {c: i + 1 for i, c in enumerate(self.chars)}
        self.id_to_char = {i + 1: c for i, c in enumerate(self.chars)}

    @property
    def vocab_size(self) -> int:
        return len(self.chars) + 1  # +1 untuk CTC blank

    def encode(self, text: str) -> list[int]:
        return [self.char_to_id[c] for c in text if c in self.char_to_id]

    def decode_ids(self, ids) -> str:
        out = []
        prev = None
        for idx in ids:
            idx = int(idx)
            if idx != self.blank_id and idx != prev:
                out.append(self.id_to_char.get(idx, ""))
            prev = idx
        return "".join(out).strip()

    def decode_with_timestamps(self, log_probs: torch.Tensor, frame_sec: float):
        """Greedy CTC decoding sekaligus mengestimasi timestamp & confidence per kata."""
        probs = log_probs.exp()
        max_probs, pred_ids = probs.max(dim=-1)
        pred_ids = pred_ids.tolist()
        max_probs = max_probs.tolist()

        words = []
        cur_chars = []
        cur_probs = []
        word_start = None
        word_end = None
        prev = None

        for t, (idx, p) in enumerate(zip(pred_ids, max_probs)):
            t_start = t * frame_sec
            t_end = (t + 1) * frame_sec
            if idx != self.blank_id and idx != prev:
                ch = self.id_to_char.get(idx, "")
                if ch == " ":
                    if cur_chars:
                        words.append({
                            "word": "".join(cur_chars),
                            "start": round(word_start, 3),
                            "end": round(word_end, 3),
                            "probability": round(float(np.mean(cur_probs)), 3),
                        })
                        cur_chars, cur_probs = [], []
                        word_start, word_end = None, None
                elif ch:
                    if word_start is None:
                        word_start = t_start
                    word_end = t_end
                    cur_chars.append(ch)
                    cur_probs.append(p)
            elif idx == prev and idx != self.blank_id and word_end is not None:
                word_end = t_end
                cur_probs.append(p)
            prev = idx

        if cur_chars:
            words.append({
                "word": "".join(cur_chars),
                "start": round(word_start, 3),
                "end": round(word_end, 3),
                "probability": round(float(np.mean(cur_probs)), 3),
            })

        text = " ".join(w["word"] for w in words).strip()
        return text, words

    def to_dict(self):
        return {"chars": self.chars}

    @classmethod
    def from_dict(cls, d):
        return cls(chars=d.get("chars", CHARS))


def load_audio_mono_16k(path, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Memuat audio (.wav/.mp3/.webm/dll) menjadi float32 mono 16kHz."""
    path = str(path)

    # 1. Baca langsung jika sudah berbentuk WAV PCM 16-bit mono 16kHz (tanpa ffmpeg)
    if path.lower().endswith(".wav"):
        try:
            with wave.open(path, "rb") as wf:
                if wf.getnchannels() == 1 and wf.getsampwidth() == 2 and wf.getframerate() == sr:
                    raw = wf.readframes(wf.getnframes())
                    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        except Exception:
            pass

    # 2. Coba librosa
    try:
        import librosa
        y, _ = librosa.load(path, sr=sr, mono=True)
        return y.astype(np.float32)
    except Exception:
        pass

    # 3. Fallback menggunakan binary mandiri dari imageio-ffmpeg
    try:
        import imageio_ffmpeg
        ffmpeg_bin = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        ffmpeg_bin = "ffmpeg"

    cmd = [
        ffmpeg_bin, "-nostdin", "-threads", "0", "-i", path,
        "-f", "s16le", "-ac", "1", "-acodec", "pcm_s16le", "-ar", str(sr), "-"
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, check=True)
        audio = np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0
        return audio
    except Exception as e:
        raise RuntimeError(f"Gagal membaca audio '{path}': {e}")


def correct_words_with_lexicon(words: list[dict], language: str = "id", script_text: str = "") -> list[dict]:
    """Koreksi ejaan kata mentah hasil greedy CTC memakai naskah & kamus dasar (tanpa pre-trained LM)."""
    vocab = set(COMMON_LEXICON_EN if language == "en" else COMMON_LEXICON_ID)
    if script_text:
        for tok in script_text.lower().split():
            clean_tok = "".join(ch for ch in tok if ch.isalpha())
            if len(clean_tok) >= 2:
                vocab.add(clean_tok)

    corrected = []
    for w in words:
        raw = w["word"].strip().lower()
        if len(raw) >= 3 and raw not in vocab:
            matches = difflib.get_close_matches(raw, vocab, n=1, cutoff=0.62)
            if matches:
                w = {**w, "word": matches[0]}
        corrected.append(w)
    return corrected


def extract_log_mel(audio: np.ndarray, sr: int = SAMPLE_RATE, n_mels: int = N_MELS,
                    n_fft: int = N_FFT, hop_length: int = HOP_LENGTH) -> torch.Tensor:
    """Ekstraksi fitur Log-Mel Spectrogram (T, n_mels) murni dengan PyTorch + NumPy."""
    if len(audio) == 0:
        audio = np.zeros(n_fft, dtype=np.float32)
    wav = torch.from_numpy(np.asarray(audio, dtype=np.float32))
    if wav.numel() < n_fft:
        wav = F.pad(wav, (0, n_fft - wav.numel()))

    window = torch.hann_window(n_fft)
    stft = torch.stft(wav, n_fft=n_fft, hop_length=hop_length, window=window, return_complex=True)
    power_spec = stft.abs().pow(2.0)  # (n_fft//2 + 1, T)

    fb = _mel_filterbank(sr, n_fft, n_mels)
    mel_spec = torch.matmul(fb, power_spec)  # (n_mels, T)
    log_mel = torch.log(torch.clamp(mel_spec, min=1e-10)).transpose(0, 1)  # (T, n_mels)

    # Normalisasi per-utterance (CMVN)
    mean = log_mel.mean(dim=0, keepdim=True)
    std = log_mel.std(dim=0, keepdim=True).clamp(min=1e-5)
    return (log_mel - mean) / std


_FB_CACHE = {}


def _mel_filterbank(sr: int, n_fft: int, n_mels: int) -> torch.Tensor:
    key = (sr, n_fft, n_mels)
    if key in _FB_CACHE:
        return _FB_CACHE[key]

    def hz_to_mel(hz):
        return 2595.0 * math.log10(1.0 + hz / 700.0)

    def mel_to_hz(mel):
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

    m_min, m_max = hz_to_mel(0.0), hz_to_mel(sr / 2.0)
    m_pts = np.linspace(m_min, m_max, n_mels + 2)
    hz_pts = mel_to_hz(m_pts)
    bins = np.floor((n_fft + 1) * hz_pts / sr).astype(int)

    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for m in range(1, n_mels + 1):
        f_left, f_center, f_right = bins[m - 1], bins[m], bins[m + 1]
        if f_center > f_left:
            for k in range(f_left, f_center):
                fb[m - 1, k] = (k - f_left) / (f_center - f_left)
        if f_right > f_center:
            for k in range(f_center, f_right):
                fb[m - 1, k] = (f_right - k) / (f_right - f_center)

    tensor_fb = torch.from_numpy(fb)
    _FB_CACHE[key] = tensor_fb
    return tensor_fb


class ScratchCTCASR(nn.Module):
    """Arsitektur ASR From Scratch: 2D-CNN Subsampling + BiGRU + Linear CTC Head."""

    def __init__(self, n_mels: int = N_MELS, vocab_size: int = len(CHARS) + 1,
                 hidden_size: int = 256, num_layers: int = 3, dropout: float = 0.2):
        super().__init__()
        self.n_mels = n_mels
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        # Subsampling waktu & frekuensi sebesar 4x (stride 2 + stride 2)
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.GELU(),
        )
        freq_out = math.ceil(math.ceil(n_mels / 2) / 2)
        rnn_in = 64 * freq_out

        self.rnn = nn.GRU(
            input_size=rnn_in,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_size * 2),
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 2, vocab_size),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def output_lengths(self, input_lengths: torch.Tensor) -> torch.Tensor:
        # Dua lapisan Conv2d dengan kernel=3, stride=2, padding=1 -> floor((L - 1)/2) + 1
        l1 = torch.div(input_lengths - 1, 2, rounding_mode="floor") + 1
        l2 = torch.div(l1 - 1, 2, rounding_mode="floor") + 1
        return torch.clamp(l2, min=1)

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        # feats: (B, T, n_mels) -> (B, 1, T, n_mels)
        x = feats.unsqueeze(1)
        x = self.conv(x)                     # (B, C, T', F')
        b, c, t, f = x.shape
        x = x.permute(0, 2, 1, 3).reshape(b, t, c * f)
        x, _ = self.rnn(x)                   # (B, T', 2*H)
        logits = self.classifier(x)          # (B, T', vocab_size)
        return F.log_softmax(logits, dim=-1)


class ScratchASREngine:
    """Wrapper inferensi untuk memuat checkpoint hasil training sendiri."""

    def __init__(self, checkpoint_path: str, device: str = "cpu"):
        self.device = torch.device(device)
        ckpt_path = Path(checkpoint_path)
        if not ckpt_path.exists():
            raise FileNotFoundError(
                f"Checkpoint model tidak ditemukan di '{ckpt_path}'. "
                "Jalankan 'python -m src.train_scratch --cv-dir <folder_common_voice>' terlebih dahulu."
            )
        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        cfg = ckpt["model_config"]
        self.tokenizer = CharTokenizer.from_dict(ckpt["tokenizer"])
        self.model = ScratchCTCASR(
            n_mels=cfg["n_mels"],
            vocab_size=self.tokenizer.vocab_size,
            hidden_size=cfg["hidden_size"],
            num_layers=cfg["num_layers"],
            dropout=0.0,
        ).to(self.device)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()
        # Subsampling 4x dari hop 10ms = 40ms per frame output CTC
        self.frame_sec = (HOP_LENGTH * 4) / SAMPLE_RATE

    @torch.inference_mode()
    def transcribe_array(self, audio: np.ndarray):
        feats = extract_log_mel(audio).unsqueeze(0).to(self.device)  # (1, T, n_mels)
        log_probs = self.model(feats)[0].cpu()                        # (T', V)
        text, words = self.tokenizer.decode_with_timestamps(log_probs, self.frame_sec)
        dur = len(audio) / SAMPLE_RATE
        return text, words, float(dur)

    def transcribe_file(self, path: str):
        audio = load_audio_mono_16k(path, sr=SAMPLE_RATE)
        return self.transcribe_array(audio)