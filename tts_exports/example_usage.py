"""Minimal usage example / smoke test for the QuantizedParlerTTS inference module.

Requires: transformers==4.46.1, torchao, parler-tts, torch, huggingface_hub, python-dotenv,
soundfile. `ai4bharat/indic-parler-tts` is a gated repo -- set an `hf_token` environment
variable (or a .env file with `hf_token=...`) with a token that's accepted its terms.

Run from the repo root with a suitable venv active:
    python3 -m tts_exports.example_usage
"""
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent.parent / ".env")

from tts_exports import QuantizedParlerTTS, TTSInferencer

if __name__ == "__main__":
    engine = QuantizedParlerTTS()
    print("Loading model...")
    engine.load()
    print(f"Loaded. VRAM allocated: {engine.vram_allocated_gb():.3f} GB")

    tts = TTSInferencer(engine)

    audio, sr = tts.synthesize("This is a quick test of the quantized text to speech model.", language="English")
    print(f"English: generated {len(audio) / sr:.2f}s of audio at {sr}Hz")

    out_path = tts.synthesize_to_file("नमस्ते, यह एक परीक्षण है।", "/tmp/tts_exports_example_hindi.wav", language="Hindi")
    print(f"Hindi: wrote {out_path}")

    engine.unload()
    print("Unloaded.")
