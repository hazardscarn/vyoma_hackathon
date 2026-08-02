"""Minimal usage example / smoke test for the QuantizedParlerTTS inference module.

Install dependencies from requirements.txt first (see that file's own notes on the
torch/torchao platform-specific wheels). `ai4bharat/indic-parler-tts` is a gated Hugging Face
repo -- set an `hf_token` environment variable (or a .env file with `hf_token=...`) with a
token that's accepted its terms.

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

    # speak() is the main entry point: output="play" (default) plays directly through the
    # system's audio output (needs `pip install sounddevice`); output="file" writes a .wav.
    # Using output="file" here so this script runs on headless machines with no audio device.
    out_path = tts.speak(
        "This is a quick test of the quantized text to speech model.",
        language="English", output="file", out_path="/tmp/tts_exports_example_english.wav",
    )
    print(f"English: wrote {out_path}")

    out_path = tts.speak(
        "नमस्ते, यह एक परीक्षण है।", language="Hindi", output="file",
        out_path="/tmp/tts_exports_example_hindi.wav",
    )
    print(f"Hindi: wrote {out_path}")

    # tts.speak("Hello world", language="English")  # uncomment to hear it directly instead

    engine.unload()
    print("Unloaded.")
