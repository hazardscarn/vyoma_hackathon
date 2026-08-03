"""Minimal usage example / smoke test for the QuantizedParlerTTS inference module.

Install dependencies from requirements.txt first (see that file's own notes on the
torch/torchao platform-specific wheels). Requires a Hugging Face token with access to the
gated `ai4bharat/indic-parler-tts` repo -- set the `hf_token` environment variable, or pass
hf_token= directly to QuantizedParlerTTS(). The checkpoint itself
(hazardscarn10/indic-parler-tts-awq-int4) is a public, non-gated repo and downloads without
a token, but the pre-quantization model structure must still be built from the base repo's
real pretrained weights (see model_loader.py's module docstring for why).

Run from the repo root with a suitable venv active:
    python3 -m tts_exports.example_usage
"""
import os

from tts_exports import QuantizedParlerTTS, TTSInferencer

if __name__ == "__main__":
    if "hf_token" not in os.environ:
        print("Warning: hf_token env var not set -- QuantizedParlerTTS() needs a Hugging "
              "Face token with access to the gated ai4bharat/indic-parler-tts repo. Set it "
              "via `export hf_token=...` or pass hf_token= directly.")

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
