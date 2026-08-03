"""Minimal usage example / smoke test for the QuantizedParlerTTS inference module.

Install dependencies from requirements.txt first (see that file's own notes on the
torch/torchao platform-specific wheels). No Hugging Face token or account needed -- the
checkpoint repo (hazardscarn10/indic-parler-tts-awq-int4) is public, and the model skeleton
is built on a meta device from that same checkpoint's own config (no weight download at all,
real or random), then quantized and filled in from the checkpoint's own state_dict. See
model_loader.py's module docstring for why this is safe (and why an earlier version of this
module got it wrong in a way that "0 missing/0 unexpected keys" didn't catch).

Run from the repo root with a suitable venv active:
    python3 -m tts_exports.example_usage
"""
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
