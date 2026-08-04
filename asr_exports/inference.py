"""Runs speech-to-text transcription against a loaded QuantizedIndicConformer engine.

Accepts either a language name ("Hindi") or its ISO-ish code ("hi") -- INDIC_LANG_CODES
below maps every supported name to its code. This model has **no English support**
(confirmed directly against its own language_masks.json -- 22 Indic codes, no "en") --
passing "English" raises a clear error rather than silently mistranscribing.

Two decoding heads are available, `decoding="ctc"` (default) or `"rnnt"` -- both read
from the same shared encoder (see quantization_plan/00-architecture.md), so there's no
extra load cost to having both available; pick per-call based on what you need.
Empirically RNNT was as good as or slightly better than CTC on WER across the full eval
set, at roughly 1.5-2x the CPU inference time (quantization_plan/00-baseline.md,
02-onnx-dynamic-int8.md) -- CTC is the safer default for latency-sensitive use, RNNT
if you want the best available accuracy and can afford it.
"""
from pathlib import Path

import torch
import soundfile as sf

INDIC_LANG_CODES = {
    "Assamese": "as", "Bengali": "bn", "Bodo": "brx", "Dogri": "doi",
    "Gujarati": "gu", "Hindi": "hi", "Kannada": "kn", "Kashmiri": "ks",
    "Konkani": "kok", "Maithili": "mai", "Malayalam": "ml", "Manipuri": "mni",
    "Marathi": "mr", "Nepali": "ne", "Odia": "or", "Punjabi": "pa",
    "Sanskrit": "sa", "Santali": "sat", "Sindhi": "sd", "Tamil": "ta",
    "Telugu": "te", "Urdu": "ur",
}
ASR_SAMPLE_RATE = 16000
# IndicConformer's preprocessor reflect-pads by 256 samples before framing; reflect-pad
# requires input longer than the pad, so anything shorter crashes outright. Same floor
# used throughout this project's eval harness.
MIN_ASR_SAMPLES = 1600  # 100ms at 16kHz


def _resolve_lang_code(language):
    if language == "English":
        raise ValueError(
            "This model has no English support (not in its language_masks.json) -- "
            "use a separate ASR model for English."
        )
    if language in INDIC_LANG_CODES:
        return INDIC_LANG_CODES[language]
    if language in INDIC_LANG_CODES.values():
        return language
    raise ValueError(f"Unknown language {language!r} -- expected one of {sorted(INDIC_LANG_CODES)} "
                      f"(name) or {sorted(INDIC_LANG_CODES.values())} (code)")


def load_and_prepare_audio(audio, sample_rate=None, target_sr=ASR_SAMPLE_RATE):
    """Accepts a path (str/Path) or an in-memory (np.ndarray, sample_rate) pair.
    Downmixes to mono, resamples to the model's expected 16kHz, pads short clips."""
    import torchaudio
    import numpy as np

    if isinstance(audio, (str, Path)):
        array, sr = sf.read(str(audio), dtype="float32")
    else:
        array, sr = audio, sample_rate
        if sr is None:
            raise ValueError("sample_rate= is required when passing an array instead of a file path")

    array = np.asarray(array, dtype="float32")
    if array.ndim > 1:
        array = array.mean(axis=1)
    wav = torch.from_numpy(array).float().unsqueeze(0)
    if sr != target_sr:
        wav = torchaudio.transforms.Resample(sr, target_sr)(wav)
    if wav.shape[-1] < MIN_ASR_SAMPLES:
        wav = torch.nn.functional.pad(wav, (0, MIN_ASR_SAMPLES - wav.shape[-1]))
    return wav


class ASRTranscriber:
    """Transcribes speech using a loaded QuantizedIndicConformer engine.

    Usage:
        engine = QuantizedIndicConformer()
        engine.load()
        asr = ASRTranscriber(engine)
        text = asr.transcribe_file("audio.wav", language="Hindi")                # CTC, default
        text = asr.transcribe_file("audio.wav", language="hi", decoding="rnnt")  # RNNT
        text = asr.transcribe(audio_array, sample_rate=16000, language="Tamil")
    """

    def __init__(self, engine):
        self.engine = engine

    def transcribe(self, audio, sample_rate=None, language="Hindi", decoding="ctc"):
        """audio: a file path, or an (np.ndarray, sample_rate) pair passed as
        audio=array, sample_rate=sr. Returns the transcript string."""
        if not self.engine.is_loaded:
            raise RuntimeError("Model not loaded -- call engine.load() first")
        if decoding not in ("ctc", "rnnt"):
            raise ValueError(f'decoding must be "ctc" or "rnnt", got {decoding!r}')

        lang_code = _resolve_lang_code(language)
        wav = load_and_prepare_audio(audio, sample_rate)
        return self.engine.model(wav, lang_code, decoding)

    def transcribe_file(self, wav_path, language="Hindi", decoding="ctc"):
        return self.transcribe(wav_path, language=language, decoding=decoding)
