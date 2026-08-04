# vyoma_hackathon — Indic Speech Model Quantization

Quantizing AI4Bharat's Indic speech models for edge deployment on memory-constrained devices (target: NVIDIA Jetson Orin 8GB, sharing memory with an Ollama-served LLM). Two models covered so far:

- **[Text-to-speech](#text-to-speech-indic-parler-tts)** — [`ai4bharat/indic-parler-tts`](https://huggingface.co/ai4bharat/indic-parler-tts), int4 (AWQ + TorchAO)
- **[Speech-to-text](#speech-to-text-indicconformer-600m)** — [`ai4bharat/indic-conformer-600m-multilingual`](https://huggingface.co/ai4bharat/indic-conformer-600m-multilingual), INT8 (ONNX Runtime dynamic quantization)

Developed by David Babu.

---

## Text-to-speech (Indic Parler-TTS)

Quantizing [`ai4bharat/indic-parler-tts`](https://huggingface.co/ai4bharat/indic-parler-tts) (a 23-language — 22 scheduled Indian languages + English — text-to-speech model) for edge deployment on memory-constrained devices.

**Result**: an int4-quantized checkpoint combining AWQ's calibration-aware scaling with TorchAO's real int4 packing — ~54% smaller load-time memory, ~13% smaller peak memory during generation, comparable speed, and a word-error-rate tax more than 3x smaller than naive int4 quantization at the identical bit-width.

### Contents

- **[`TECHNICAL_REPORT.md`](TECHNICAL_REPORT.md)** — full methodology and results: base model architecture, every quantization method tried (bitsandbytes, HQQ, TorchAO, AWQ — hand-implemented after every off-the-shelf AWQ/GPTQ library failed to integrate with this architecture), the evaluation harness, and complete per-language results.
- **[`tts_exports/`](tts_exports/)** — a minimal, ready-to-use inference module. Load the quantized model, give it text, get audio back.
  - **[`example_notebook.ipynb`](tts_exports/example_notebook.ipynb)** — interactive walkthrough with inline audio players (view it directly on GitHub to hear the pre-rendered outputs without running anything, or run it yourself with `jupyter notebook`).
- **[`sample_audio/`](sample_audio/)** — example generations, 2 per language across all 23 languages, with a manifest of the spoken text and per-example word error rate.

Checkpoint weights (~820MB) are hosted on Hugging Face Hub, not in this repo: [hazardscarn10/indic-parler-tts-awq-int4](https://huggingface.co/hazardscarn10/indic-parler-tts-awq-int4) — a **public, non-gated** repo, so no Hugging Face account or token is needed. `tts_exports` downloads and caches it automatically. The model skeleton is built on a meta device straight from the checkpoint's own saved config (no weight download of any kind, real or random) and filled in from the checkpoint's own `state_dict.pt` — the original (gated) `ai4bharat/indic-parler-tts` repo is never contacted, and `load()` takes roughly 2-5 seconds.

This is the second version of this loading path. The first tried something similar (building the skeleton from config, no token needed) but got it wrong in a way a clean `load_state_dict` key match didn't catch: it never set the checkpoint's own `generation_config` (`do_sample=True`, correct stop tokens), which isn't a model parameter and so is invisible to any state-dict check, and generation silently degenerated into near-silent output on some real inputs. Explicitly loading the checkpoint's `generation_config.json` fixed it, with output now verified numerically identical to a from-scratch reload under matched seeds. See `tts_exports/model_loader.py`'s module docstring for the full incident writeup.

### Quick start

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

#### Running with no internet access

`huggingface_hub` itself isn't avoidable (`transformers`/`parler_tts` depend on it internally even for purely local loading), but network calls at runtime are. Two ways to run fully offline:

1. Run once with internet available (which populates the local Hugging Face cache), then set `HF_HUB_OFFLINE=1` before running again — every load will use only the local cache and fail with a clear error instead of hanging if something isn't cached, rather than trying the network.
2. Download [the checkpoint repo](https://huggingface.co/hazardscarn10/indic-parler-tts-awq-int4) to a local directory some other way (e.g. `huggingface-cli download hazardscarn10/indic-parler-tts-awq-int4 --local-dir ./checkpoint` on a machine with internet, then copy that directory onto the target device), then pass `checkpoint_dir="/path/to/checkpoint"` to `QuantizedParlerTTS()` — this skips the Hugging Face Hub entirely. Nothing from `ai4bharat/indic-parler-tts` is ever needed, online or offline.

See `tts_exports/example_usage.py` for a complete runnable example.

---

## Speech-to-text (IndicConformer-600M)

Quantizing [`ai4bharat/indic-conformer-600m-multilingual`](https://huggingface.co/ai4bharat/indic-conformer-600m-multilingual) (a 600M-parameter hybrid CTC+RNNT Conformer ASR model covering 22 scheduled Indian languages) for the same edge deployment target — full credit to AI4Bharat for the base model; this work only quantizes the released weights.

**Result**: INT8 dynamic quantization (`onnxruntime.quantization.quantize_dynamic`) of the model's shared Conformer encoder (97.5% of its parameters) — WER essentially unchanged on both decoding heads, ~25% less resident memory, ~69% smaller on disk, and CPU inference got *faster*, not just smaller.

| Metric | fp32 baseline | INT8 |
|---|---|---|
| WER vs. text (CTC / RNNT) | 0.2081 / 0.1966 | 0.2053 / 0.1998 |
| Resident memory after load | 3.34 GB | 2.50 GB |
| On-disk size | ~2.4 GB | 0.74 GB |

### Contents

- **[`TECHNICAL_REPORT_ASR.md`](TECHNICAL_REPORT_ASR.md)** — full methodology and results: base model architecture, why this model's ONNX-native distribution format rules out typical PyTorch-side quantization tooling, the quantization method used, evaluation harness, and complete per-language results.
- **[`asr_exports/`](asr_exports/)** — a minimal, ready-to-use inference module. Load the quantized model, give it audio, get a transcript back.
- **[`sample_transcripts/`](sample_transcripts/)** — example transcriptions, 2 per language across all 22 supported languages, with a manifest of the source audio, reference text, and both decoding heads' transcripts + WER.

Checkpoint weights (~735MB) are hosted on Hugging Face Hub, not in this repo: [hazardscarn10/indic-conformer-600m-int8](https://huggingface.co/hazardscarn10/indic-conformer-600m-int8) — a **public, non-gated** repo, no token needed. `asr_exports` downloads and caches it automatically.

**Note on the base model's own glue code**: `ai4bharat/indic-conformer-600m-multilingual` isn't a standard `transformers` architecture — it's served through ONNX Runtime sessions plus a TorchScript preprocessor, wired together by the base repo's own `model_onnx.py` (`trust_remote_code=True`). That base repo is **gated** (requires an approved Hugging Face account to download, even just that glue code) — `asr_exports` vendors a local copy of `model_onnx.py` (unmodified, MIT-licensed, full credit to AI4Bharat) rather than fetching it live, specifically so this package doesn't inherit that gate. Confirmed directly: a fresh environment with no Hugging Face token can load and run this checkpoint end to end.

### Quick start

```bash
pip install -r asr_exports/requirements.txt
```

- `torch` is a hard requirement of the base model's own architecture (the preprocessor is a TorchScript module) — needs a platform-specific build, same Jetson/JetPack caveat as `tts_exports` above.
- `onnxruntime` is CPU-only unless you install a GPU-enabled build for your platform. This project's own dev machine (aarch64 + CUDA 13) has no such wheel available on PyPI or NVIDIA's own indices, so all numbers in `TECHNICAL_REPORT_ASR.md` are CPU numbers — still comfortably faster than realtime. On Jetson, NVIDIA publishes CUDA/TensorRT-EP `onnxruntime-gpu` wheels via the Jetson Zoo for the JetPack-matched version.

```python
from asr_exports import QuantizedIndicConformer, ASRTranscriber

engine = QuantizedIndicConformer()
engine.load()

asr = ASRTranscriber(engine)
text = asr.transcribe_file("audio.wav", language="Hindi", decoding="ctc")    # or decoding="rnnt"
print(text)

engine.unload()
```

Supports all 22 languages the base model covers (Assamese, Bengali, Bodo, Dogri, Gujarati, Hindi, Kannada, Kashmiri, Konkani, Maithili, Malayalam, Manipuri, Marathi, Nepali, Odia, Punjabi, Sanskrit, Santali, Sindhi, Tamil, Telugu, Urdu) — **no English support**, same as the base model; passing `language="English"` raises a clear error rather than silently mistranscribing.

`decoding="rnnt"` is slightly more accurate than the default `"ctc"` in this project's own evaluation (both read from the same shared encoder, so there's no extra load cost to having both available), at roughly 1.5-2x the inference time — pick per call based on your latency budget.

#### Load/unload for memory-constrained, multi-model deployment

`QuantizedIndicConformer` is built around **quick load/unload cycles**, for devices (like the Jetson Orin 8GB target) that need to swap this model in and out of memory alongside others rather than keeping everything resident:

```python
with QuantizedIndicConformer() as engine:   # context-manager form, unloads automatically
    asr = ASRTranscriber(engine)
    text = asr.transcribe_file("audio.wav", language="Hindi")
# engine.unload() already called here

# or explicitly:
engine = QuantizedIndicConformer()
engine.load()      # ~3-15s depending on OS cache warmth
...
engine.unload()    # ~0.4s -- drops the ~29 ONNX Runtime sessions and forces a gc pass
```

#### Running with no internet access

Same two options as `tts_exports` above:

1. Run once with internet available (populates the local Hugging Face cache), then set `HF_HUB_OFFLINE=1` for fully offline runs afterward.
2. Download [the checkpoint repo](https://huggingface.co/hazardscarn10/indic-conformer-600m-int8) to a local directory ahead of time (`huggingface-cli download hazardscarn10/indic-conformer-600m-int8 --local-dir ./checkpoint`), then pass `checkpoint_dir="./checkpoint"` to `QuantizedIndicConformer()` — this skips the Hugging Face Hub entirely on every subsequent load. Nothing from the (gated) base model repo is ever contacted, online or offline, since its glue code is vendored locally.

See `asr_exports/example_usage.py` for a complete runnable example.
