# vyoma_hackathon — Indic Parler-TTS Quantization

Quantizing [`ai4bharat/indic-parler-tts`](https://huggingface.co/ai4bharat/indic-parler-tts) (a 23-language — 22 scheduled Indian languages + English — text-to-speech model) for edge deployment on memory-constrained devices.

**Result**: an int4-quantized checkpoint combining AWQ's calibration-aware scaling with TorchAO's real int4 packing — ~54% smaller load-time memory, ~13% smaller peak memory during generation, comparable speed, and a word-error-rate tax more than 3x smaller than naive int4 quantization at the identical bit-width.

Developed by David Babu.

## Contents

- **[`TECHNICAL_REPORT.md`](TECHNICAL_REPORT.md)** — full methodology and results: base model architecture, every quantization method tried (bitsandbytes, HQQ, TorchAO, AWQ — hand-implemented after every off-the-shelf AWQ/GPTQ library failed to integrate with this architecture), the evaluation harness, and complete per-language results.
- **[`tts_exports/`](tts_exports/)** — a minimal, ready-to-use inference module. Load the quantized model, give it text, get audio back.
  - **[`example_notebook.ipynb`](tts_exports/example_notebook.ipynb)** — interactive walkthrough with inline audio players (view it directly on GitHub to hear the pre-rendered outputs without running anything, or run it yourself with `jupyter notebook`).
- **[`sample_audio/`](sample_audio/)** — example generations, 2 per language across all 23 languages, with a manifest of the spoken text and per-example word error rate.

Checkpoint weights (~820MB) are hosted on Hugging Face Hub, not in this repo: [hazardscarn10/indic-parler-tts-awq-int4](https://huggingface.co/hazardscarn10/indic-parler-tts-awq-int4) — a **public, non-gated** repo, no token needed for that part. `tts_exports` downloads and caches it automatically.

You do still need a Hugging Face token with access to the original (gated) `ai4bharat/indic-parler-tts` repo, though: the pre-quantization model structure must be built from that base model's real pretrained weights before the checkpoint is loaded on top of it. Set the `hf_token` environment variable, or pass `hf_token=` directly to `QuantizedParlerTTS()`. An earlier version of this module tried to skip this by building the structure from config alone (no token needed at all) — that looked correct (a clean `load_state_dict` key match) but was silently broken on some real-world inputs; see `tts_exports/model_loader.py`'s module docstring for the full incident writeup.

## Quick start

```bash
pip install -r tts_exports/requirements.txt
```

`requirements.txt` is written to be portable across platforms and Python versions (verified importable under Python 3.10, e.g. Jetson's JetPack-provided interpreter, not just this project's dev-machine Python 3.12) rather than pinned to one machine:
- `torch`/`torchao` are deliberately **not** listed — they need a platform-specific build regardless of any version pinned here (Jetson needs NVIDIA's own JetPack-provided wheel, not a plain PyPI install). See the comments at the top of `requirements.txt` for install links and the functional minimum versions this was verified against (`torch>=2.10`, `torchao>=0.17.0`).
- `transformers==4.46.1` is pinned **exactly**, not a range — this one is a correctness requirement independent of platform: `parler_tts`'s own generation code breaks under newer major versions (see TECHNICAL_REPORT.md §5.6).
- Everything else uses loose minimum-version bounds so pip can resolve whatever wheel is actually available for your platform.
- `sounddevice` (needed only for direct audio playback via `play()`/`speak()`'s default) wasn't verified in this project's own headless dev environment — omit it and always use `output="file"`, or use `example_notebook.ipynb`'s inline audio players instead, if it doesn't install cleanly on your target machine.

To run the notebook, additionally: `pip install jupyter`.

```python
import os
os.environ["hf_token"] = "hf_..."  # needs access to the gated ai4bharat/indic-parler-tts repo

from tts_exports import QuantizedParlerTTS, TTSInferencer

engine = QuantizedParlerTTS()
engine.load()

tts = TTSInferencer(engine)
tts.speak("Hello world", language="English")                                        # plays it (default), needs `pip install sounddevice`
tts.speak("नमस्ते दुनिया", language="Hindi", output="file", out_path="out.wav")        # or write to a file instead
tts.speak("Bonjour", language="Hindi", gender="female", output="file", out_path="out_female.wav")

# lower-level methods are also available directly if you don't want the speak() indirection:
audio, sample_rate = tts.synthesize("Hello world", language="English")
for chunk, sr in tts.synthesize_stream("Hello world", language="English"):
    ...  # feed a queue/socket/player instead of writing a file

engine.unload()
```

**Note on `synthesize_stream`**: it does not reduce time-to-first-audio — `model.generate()` produces the complete waveform internally in one pass (the DAC codec needs the full predicted token sequence to decode cleanly), so generation still finishes before any chunk is yielded. It just reshapes the result into a streaming-shaped interface for feeding to a websocket, audio queue, etc.

### Running with no internet access

`huggingface_hub` itself isn't avoidable (`transformers`/`parler_tts` depend on it internally even for purely local loading), but network calls at runtime are. Two ways to run fully offline:

1. Run once with internet available (which populates the local Hugging Face cache, including the gated base repo — your `hf_token` needs access at least for this first run), then set `HF_HUB_OFFLINE=1` before running again — every load will use only the local cache and fail with a clear error instead of hanging if something isn't cached, rather than trying the network.
2. Download [the checkpoint repo](https://huggingface.co/hazardscarn10/indic-parler-tts-awq-int4) and the base `ai4bharat/indic-parler-tts` repo to local directories some other way (e.g. `huggingface-cli download <repo> --local-dir <dir>` on a machine with internet and token access, then copy both directories onto the target device), then pass `checkpoint_dir="/path/to/checkpoint"` and `base_model_id="/path/to/base_model"` to `QuantizedParlerTTS()` — this skips the Hugging Face Hub entirely, though you still need `hf_token`-level access to have downloaded the base repo in the first place.

See `tts_exports/example_usage.py` for a complete runnable example.
