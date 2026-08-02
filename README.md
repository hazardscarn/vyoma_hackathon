# vyoma_hackathon — Indic Parler-TTS Quantization

Quantizing [`ai4bharat/indic-parler-tts`](https://huggingface.co/ai4bharat/indic-parler-tts) (a 23-language — 22 scheduled Indian languages + English — text-to-speech model) for edge deployment on memory-constrained devices.

**Result**: an int4-quantized checkpoint combining AWQ's calibration-aware scaling with TorchAO's real int4 packing — ~54% smaller load-time memory, ~13% smaller peak memory during generation, comparable speed, and a word-error-rate tax more than 3x smaller than naive int4 quantization at the identical bit-width.

Developed by David Babu.

## Contents

- **[`TECHNICAL_REPORT.md`](TECHNICAL_REPORT.md)** — full methodology and results: base model architecture, every quantization method tried (bitsandbytes, HQQ, TorchAO, AWQ — hand-implemented after every off-the-shelf AWQ/GPTQ library failed to integrate with this architecture), the evaluation harness, and complete per-language results.
- **[`tts_exports/`](tts_exports/)** — a minimal, ready-to-use inference module. Load the quantized model, give it text, get audio back.
- **[`sample_audio/`](sample_audio/)** — example generations, 2 per language across all 23 languages, with a manifest of the spoken text and per-example word error rate.

Checkpoint weights (~820MB) are hosted on Hugging Face Hub, not in this repo: [hazardscarn10/indic-parler-tts-awq-int4](https://huggingface.co/hazardscarn10/indic-parler-tts-awq-int4) — `tts_exports` downloads and caches them automatically.

## Quick start

```bash
pip install torch torchao "transformers==4.46.1" parler-tts huggingface_hub soundfile python-dotenv
```

```python
from tts_exports import QuantizedParlerTTS, TTSInferencer

engine = QuantizedParlerTTS()
engine.load()

tts = TTSInferencer(engine)
audio, sample_rate = tts.synthesize("Hello world", language="English")
tts.synthesize_to_file("नमस्ते दुनिया", "out.wav", language="Hindi")
tts.synthesize_to_file("Bonjour", "out_female.wav", language="Hindi", gender="female")

tts.play("Hello world", language="English")  # direct playback, needs `pip install sounddevice`
for chunk, sr in tts.synthesize_stream("Hello world", language="English"):
    ...  # feed a queue/socket/player instead of writing a file

engine.unload()
```

`ai4bharat/indic-parler-tts` is a gated Hugging Face repo — set an `hf_token` environment variable (or a `.env` file with `hf_token=...`) to a token that's accepted its terms.

**Note on `synthesize_stream`**: it does not reduce time-to-first-audio — `model.generate()` produces the complete waveform internally in one pass (the DAC codec needs the full predicted token sequence to decode cleanly), so generation still finishes before any chunk is yielded. It just reshapes the result into a streaming-shaped interface for feeding to a websocket, audio queue, etc.

### Running with no internet access

`huggingface_hub` itself isn't avoidable (`transformers`/`parler_tts` depend on it internally even for purely local loading), but network calls at runtime are. Two ways to run fully offline:

1. Run once with internet available (which populates the local Hugging Face cache), then set `HF_HUB_OFFLINE=1` before running again — every load will use only the local cache and fail with a clear error instead of hanging if something isn't cached, rather than trying the network.
2. Download [the checkpoint](https://huggingface.co/hazardscarn10/indic-parler-tts-awq-int4) and the [base model](https://huggingface.co/ai4bharat/indic-parler-tts) to local directories some other way (e.g. copy them onto the target device), then pass `checkpoint_dir="/path/to/checkpoint"` and `base_model_id="/path/to/base/model"` to `QuantizedParlerTTS()` — this skips the Hugging Face Hub entirely.

See `tts_exports/example_usage.py` for a complete runnable example.
