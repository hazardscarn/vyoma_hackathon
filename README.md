# vyoma_hackathon — Indic Parler-TTS Quantization

Quantizing [`ai4bharat/indic-parler-tts`](https://huggingface.co/ai4bharat/indic-parler-tts) (a 23-language — 22 scheduled Indian languages + English — text-to-speech model) for edge deployment on memory-constrained devices.

**Result**: an int4-quantized checkpoint combining AWQ's calibration-aware scaling with TorchAO's real int4 packing — ~54% smaller load-time memory, ~13% smaller peak memory during generation, comparable speed, and a word-error-rate tax more than 3x smaller than naive int4 quantization at the identical bit-width.

Developed by David Babu.

## Contents

- **[`TECHNICAL_REPORT.md`](TECHNICAL_REPORT.md)** — full methodology and results: base model architecture, every quantization method tried (bitsandbytes, HQQ, TorchAO, AWQ — hand-implemented after every off-the-shelf AWQ/GPTQ library failed to integrate with this architecture), the evaluation harness, and complete per-language results.
- **[`tts_exports/`](tts_exports/)** — a minimal, ready-to-use inference module. Load the quantized model, give it text, get audio back.
  - **[`example_notebook.ipynb`](tts_exports/example_notebook.ipynb)** — interactive walkthrough with inline audio players (view it directly on GitHub to hear the pre-rendered outputs without running anything, or run it yourself with `jupyter notebook`).
- **[`sample_audio/`](sample_audio/)** — example generations, 2 per language across all 23 languages, with a manifest of the spoken text and per-example word error rate.

Checkpoint weights (~820MB) are hosted on Hugging Face Hub, not in this repo: [hazardscarn10/indic-parler-tts-awq-int4](https://huggingface.co/hazardscarn10/indic-parler-tts-awq-int4) — a **public, non-gated** repo, so no Hugging Face account or token is needed. `tts_exports` downloads and caches it automatically. The model skeleton is built on a meta device straight from the checkpoint's own saved config (no weight download of any kind, real or random) and filled in from the checkpoint's own `state_dict.pt` — the original (gated) `ai4bharat/indic-parler-tts` repo is never contacted, and `load()` takes roughly 2-5 seconds.

This is the second version of this loading path. The first tried something similar (building the skeleton from config, no token needed) but got it wrong in a way a clean `load_state_dict` key match didn't catch: it never set the checkpoint's own `generation_config` (`do_sample=True`, correct stop tokens), which isn't a model parameter and so is invisible to any state-dict check, and generation silently degenerated into near-silent output on some real inputs. Explicitly loading the checkpoint's `generation_config.json` fixed it, with output now verified numerically identical to a from-scratch reload under matched seeds. See `tts_exports/model_loader.py`'s module docstring for the full incident writeup.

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

1. Run once with internet available (which populates the local Hugging Face cache), then set `HF_HUB_OFFLINE=1` before running again — every load will use only the local cache and fail with a clear error instead of hanging if something isn't cached, rather than trying the network.
2. Download [the checkpoint repo](https://huggingface.co/hazardscarn10/indic-parler-tts-awq-int4) to a local directory some other way (e.g. `huggingface-cli download hazardscarn10/indic-parler-tts-awq-int4 --local-dir ./checkpoint` on a machine with internet, then copy that directory onto the target device), then pass `checkpoint_dir="/path/to/checkpoint"` to `QuantizedParlerTTS()` — this skips the Hugging Face Hub entirely. Nothing from `ai4bharat/indic-parler-tts` is ever needed, online or offline.

See `tts_exports/example_usage.py` for a complete runnable example.
