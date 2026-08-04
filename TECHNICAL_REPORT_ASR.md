# Quantizing IndicConformer-600M for Edge Deployment: Methodology and Results

**Developed by:** David Babu

**Base model:** [`ai4bharat/indic-conformer-600m-multilingual`](https://huggingface.co/ai4bharat/indic-conformer-600m-multilingual) · **Dev hardware:** NVIDIA GB10 (DGX Spark, Blackwell, aarch64, CUDA 13.0) · **Deployment target:** NVIDIA Jetson Orin 8GB · **Date:** 2026-08-03

## Executive Summary

This report documents a quantization study of `ai4bharat/indic-conformer-600m-multilingual`, a 600M-parameter hybrid CTC+RNNT Conformer ASR model covering 22 scheduled Indian languages, with the goal of shrinking its footprint for a Jetson Orin 8GB that must share memory with an Ollama-served LLM and a sibling quantized TTS model, using dynamic load/unload rather than keeping everything resident at once.

The model is 97.5% one shared 24-layer Conformer encoder (607M of ~624M params), distributed as an ONNX Runtime + TorchScript bundle — not a standard `transformers` architecture. That op profile (encoder dominated by `MatMul`/`Conv`) is a strong match for `onnxruntime.quantization.quantize_dynamic`: INT8, weight-only, no calibration data needed. Applied to the encoder alone:

| Metric | fp32 baseline | INT8 |
|---|---|---|
| WER vs. text (CTC) | 0.2081 | 0.2053 |
| WER vs. text (RNNT) | 0.1966 | 0.1998 |
| Resident memory after load | 3.34 GB | 2.50 GB (-25%) |
| On-disk size | ~2.4 GB | 0.74 GB (-69%) |
| CPU inference time / audio duration (CTC / RNNT) | 0.319 / 0.561 | 0.286 / 0.448 (faster) |

Aggregate WER is essentially unchanged on both decoding heads, and quantization made CPU inference *faster*, not just smaller — unlike a naive weight-only pass on the sibling TTS project, this isn't a memory-for-speed trade. This is the checkpoint carried forward as the current recommendation; full credit to AI4Bharat for the base model and its 22-language coverage, which this work only compresses.

---

## 1. Background and Objective

IndicConformer-600M-Multi is being evaluated for the same Jetson Orin 8GB deployment as the sibling `indic-parler-tts` quantization work, where it must coexist in memory with an LLM (served via Ollama — llama.cpp/GGUF under the hood) and a quantized TTS model, using **dynamic load/unload** so not everything is resident simultaneously. That reframes the objective beyond a pure memory-footprint minimization: cold-load latency and resident-idle overhead matter as much as steady-state size, and the actual GPU target (Orin, Ampere, INT8-ceiling) is not the same hardware as the GB10 dev box (Blackwell) this work ran on — see §8.

## 2. Base Model Architecture

`ai4bharat/indic-conformer-600m-multilingual` is a **multilingual Conformer encoder with a hybrid CTC + RNNT decoding head** — architecturally distinct from both the TTS project's T5-encoder/custom-decoder stack and from plain encoder-decoder ASR models like Whisper:

- **Encoder**: a shared 24-layer Conformer (`d_model=1024`), 607.7M parameters — confirmed directly by summing ONNX graph initializer tensors, not estimated. This is **97.5% of the model's total weight mass**.
- **CTC head**: a single Conv1d classifier (5.8M params, ~23MB), projecting to the full multilingual vocabulary (5633 tokens), masked per-language at inference via `language_masks.json`.
- **RNNT head**: a 2-layer LSTM predictor network (10.2M params, ~41MB) plus a small joint network (encoder-projection + predictor-projection + pre-net, ~4MB combined) and 22 tiny per-language output projections (~14MB total, ~165K params each).
- **Preprocessor**: a TorchScript log-mel filterbank frontend (92KB, no learned weights worth quantizing).
- **Distribution format**: an ONNX Runtime + TorchScript bundle (`trust_remote_code=True`, a custom `IndicASRModel` class wrapping 7 ONNX `InferenceSession`s plus 22 per-language heads), **not** a standard `transformers` architecture — there is no PyTorch `nn.Module` graph to attach typical PyTorch-side quantization libraries (bitsandbytes, HQQ, AWQ, TorchAO) to directly at the HF-repo level. A native NeMo `.nemo` checkpoint of the same model is separately downloadable from AI4Bharat's own release (`github.com/AI4Bharat/IndicConformerASR`), which does expose a real `nn.Module` — not used for the checkpoint in this report, but the natural path if PyTorch-side PTQ tooling is needed later.
- **Language coverage**: 22 officially scheduled Indian languages. **No English support** — confirmed directly against `language_masks.json` (22 Indic codes, no `en`).

All initializers are plain `FLOAT` (fp32) in the released checkpoint — no existing quantization.

## 3. Quantization Background

This is a **weight-only, post-training** quantization (PTQ): `onnxruntime.quantization.quantize_dynamic` converts weights to INT8 ahead of time; activations are quantized dynamically per-op at inference. No calibration data or forward-pass procedure is required — quantization parameters are derived purely from each weight tensor's own value distribution. This targets exactly the ops that dominate the encoder (`MatMul`, `Gemm`, `Conv`; the tool also has explicit `LSTM` support, relevant to the RNNT predictor if extended later).

`k2-fsa/sherpa-onnx` ships an equivalent (`quantize-model.py`, `onnxruntime.quantization`-based) pipeline for NeMo Conformer transducer models generally, and distributes pre-quantized `encoder.int8.onnx` releases — this project's approach and the sherpa-onnx ecosystem's are the same underlying tool applied to the same architecture family, not a novel technique.

## 4. Experimental Methodology

### 4.1 Data

`calibration_data/` and `eval_data/` are reused directly from the sibling TTS project (`ai4bharat/Rasa`, 22 languages, plus `ai4b-hf/GLOBE-annotated` for English — stratified by gender/style, disjoint cal/eval splits). Since this model has no English head, the 24 English rows per split are filtered out (552 → 528 rows, 22 languages) before use. The fp32 baseline and INT8 evaluation both ran on a **stratified 264-row half-sample** (12/language, seed=42) of the 528-row eval set, not the full set — this dev box's `onnxruntime` has no CUDA execution provider (confirmed directly; no aarch64+CUDA13 wheel available on PyPI or NVIDIA's own indices), so CPU-only execution made the half-sample the practical choice for iteration speed. The full 528-row set remains available for a later GPU/TensorRT-backed run.

Chhattisgarhi is not covered — not a constitutionally-scheduled language, and not in Rasa or any AI4Bharat flagship corpus; not introduced as a new gap by this work.

### 4.2 Evaluation Harness

Two WER numbers per checkpoint, computed for both decoding heads independently:

1. **WER vs. ground-truth text** — transcribe eval-set audio, compare against the manifest's own text via `jiwer.wer` (lowercase, punctuation-stripped normalization). The primary, absolute-quality number.
2. **WER vs. the fp32 baseline's own transcription** — every later checkpoint's transcript for the same audio, diffed directly against the baseline's transcript for that file rather than the ground truth. Isolates *how much quantization changed the model's specific output* from *how good the model was to begin with* — a method can match the baseline's aggregate WER while still landing on different wording for individual examples, which only shows up in this direct pairwise diff.

Latency: **xRT** = transcription time / input audio duration (the ASR-direction equivalent of the TTS project's RTF), aggregated as a duration-weighted ratio (`Σtime / Σduration`), not a naive mean of per-row ratios — averaging ratios directly lets a single short clip's noise dominate.

Memory: **process RSS** (`psutil`), not VRAM — `nvidia-smi` reports `Memory-Usage: Not Supported` on this unified-memory GB10 board, and ONNX Runtime allocates through its own arena, invisible to `torch.cuda.*` even when CUDA is available.

Cold-load time (new relative to the sibling TTS report, driven by the dynamic-load/unload deployment requirement): measured via a fresh subprocess per run (3 runs, min/median reported) — in-process repeated loads are biased low by OS page cache / session pooling.

## 5. Method Applied

**ONNX Runtime dynamic INT8** (`onnxruntime.quantization.quantize_dynamic`, `QuantType.QInt8`), applied to `encoder.onnx` only. The CTC decoder, RNNT decoder/joint network, and 22 per-language heads (~90MB combined, ~3.6% of total weight mass) were left unchanged fp32 on this first pass — small enough that the expected further reduction from quantizing them too didn't seem worth the added risk before validating the encoder-only result.

Quantization took 20.6 seconds. `quantize_dynamic` embedded the resulting INT8 weights into a **single self-contained `.onnx` file** (652.6MB, well under the 2GB protobuf limit — `use_external_data_format` wasn't needed), collapsing what was originally ~370 loose external-data blob files (ONNX's per-tensor external-data convention, not a real sharding scheme) for that component down to one file.

Other candidates considered but not pursued in this pass (see the project's `quantization_plan/01-quantization-options.md` for the full survey): NVIDIA TensorRT/Model Optimizer (best fit for actual Orin deployment, but engines are architecture/version-locked and must be built on/for the target device, not GB10 — a natural next step, not a first-pass replacement for validating INT8 is safe here); native NeMo + HQQ/TorchAO PTQ (useful as a fast signal-gathering step on which encoder layers are sensitive, not pursued as a deployment format since a live NeMo/PyTorch process is too heavy for dynamic multi-model load/unload on 8GB); and a GGUF port via a `parakeet.cpp`-style fork (real prior art now exists for the same architecture family — NVIDIA Parakeet, also NeMo FastConformer+RNNT — but porting this model's hybrid CTC+RNNT dual head and 22-way language masking is real additional engineering, tracked as a parallel next step given the Ollama/llama.cpp precedent already running on the target device).

## 6. Results

264-row stratified half-sample (12/language, seed=42), both decoding heads, 0 failures.

| Metric | fp32 baseline | INT8 | Δ |
|---|---|---|---|
| WER vs. text (CTC) | 0.2081 | 0.2053 | -0.0028 |
| WER vs. text (RNNT) | 0.1966 | 0.1998 | +0.0032 |
| WER vs. baseline transcript (CTC) | — | 0.0669 | — |
| WER vs. baseline transcript (RNNT) | — | 0.0550 | — |
| xRT, CPU (CTC / RNNT) | 0.319 / 0.561 | 0.286 / 0.448 | faster, both |
| Resident memory (RSS) after load | 3.341 GB | 2.499 GB | -25% |
| On-disk checkpoint size | ~2.4 GB | 0.736 GB | -69% |
| Cold load (median of 3) | 11.77s | 13.83s | ~flat (mins: 11.63s vs 11.49s — within noise of 3 runs) |

Per-language, both baseline and INT8 show the same pattern: **Kashmiri** is the clear worst-WER outlier (0.65–0.69 across both checkpoints and both decoding heads), followed by **Kannada** (0.49–0.53); **Marathi** and **Urdu** are consistently the strongest (<0.05 WER). Quantization isn't introducing new failure modes — it's perturbing the same weak spots the fp32 model already had, not creating new ones. **RNNT consistently outperforms CTC on WER** in both checkpoints, at roughly 1.5–2x the CPU inference cost.

WER-vs-baseline-transcript, while small, is not zero — Kashmiri, Dogri, and Tamil show the most output drift despite the aggregate WER staying flat, confirming the value of this dual-metric approach: a method can look WER-neutral in aggregate while still changing individual outputs on a real fraction of examples.

## 7. Discussion

The clean result across every axis (smaller, faster, WER-neutral) is a notably different outcome than the sibling TTS project's own naive weight-only quantization attempts, which either broke output correctness outright (bitsandbytes NF4) or traded real speed for memory (also bitsandbytes: -48% VRAM but +35% latency). Two structural reasons this ASR case is more favorable: **this model's encoder is 97.5% of the params by itself**, so a single well-targeted quantization pass captures nearly the entire model, versus the TTS project's more balanced split between a T5 encoder and a custom decoder where uniform quantization damaged decoder-specific behavior (generation stopping, audio amplitude); and **ONNX Runtime's dynamic INT8 is a purpose-built, mature path for exactly this op mix** (MatMul/Conv-dominated), rather than a general-purpose PyTorch quantization library being adapted to an architecture it wasn't primarily validated against.

This also matches the cross-paper signal surveyed before this work started (`quantization_plan/01-quantization-options.md`): INT8 PTQ is consistently reported safe for Conformer/RNNT ASR (≤1% WER cost range across several independent studies), while sub-4-bit approaches need QAT and still show real degradation at production data scale even then. This result is consistent with, not contrary to, that literature.

## 8. Limitations and Future Work

- **CPU-only on this dev box.** No `onnxruntime-gpu` wheel is available for this aarch64+CUDA13 combination (checked directly against PyPI and NVIDIA's own package indices; a from-source build is possible but wasn't attempted). Every xRT number in this report is a CPU number — real latency validation for the actual Orin target requires either an ONNX Runtime CUDA/TensorRT execution provider on that device, or the TensorRT engine path below.
- **Half-sample eval, not the full 528-row set** — a scope reduction made for CPU-bound iteration speed, not a data or methodology limitation; re-running the full set (or on GPU/TensorRT hardware) would tighten the confidence on these numbers, particularly the per-language breakdown for languages with only 12 examples here.
- **GB10 (Blackwell) ≠ Jetson Orin (Ampere).** TensorRT engines don't cross this boundary — a next step targeting actual Orin deployment needs either an on-device engine build (via ONNX Runtime's TensorRT execution provider, which can JIT-build and cache this transparently) or a cross-compiled build matching Orin's exact JetPack/TensorRT version.
- **CTC decoder, RNNT decoder/joint network, and per-language heads remain fp32** — untouched on this first pass; worth revisiting if profiling on real target hardware shows them as a bottleneck, though their combined ~90MB is small relative to the 652.6MB quantized encoder.
- **GGUF path not yet attempted** — real prior art exists for the same architecture family (`mudler/parakeet.cpp`, NVIDIA Parakeet), and the target device already runs its LLM through Ollama/llama.cpp, making a shared-runtime GGUF port a genuinely attractive (if more involved) parallel track to the TensorRT path above.

## 9. Inference Module

See [`asr_exports/`](asr_exports/) — a minimal, ready-to-use module: `QuantizedIndicConformer` (load/unload, resource tracking) and `ASRTranscriber` (transcribe by file path or array, either decoding head). Checkpoint weights are hosted on Hugging Face Hub, not in this repo: [hazardscarn10/indic-conformer-600m-int8](https://huggingface.co/hazardscarn10/indic-conformer-600m-int8) — public, no token needed.

## References

- Base model: [`ai4bharat/indic-conformer-600m-multilingual`](https://huggingface.co/ai4bharat/indic-conformer-600m-multilingual) (MIT license) — AI4Bharat, contacts Tahir Javed and Kaushal Bhogale.
- NeMo checkpoint release: [github.com/AI4Bharat/IndicConformerASR](https://github.com/AI4Bharat/IndicConformerASR)
- sherpa-onnx NeMo export/quantization pipeline: [k2-fsa/sherpa](https://github.com/k2-fsa/sherpa) documentation, `pretrained_models/offline-transducer/nemo-transducer-models`
- GGUF/ggml prior art for the same architecture family: [`mudler/parakeet.cpp`](https://github.com/mudler/parakeet.cpp)
- Integer-only Zero-shot Quantization for Efficient Speech Recognition, ICASSP 2022 — [arXiv:2103.16827](https://arxiv.org/abs/2103.16827)
- 2-bit Conformer quantization for automatic speech recognition — [arXiv:2305.16619](https://arxiv.org/abs/2305.16619)
- Sub-8-Bit Quantization Aware Training (General Quantizer) for RNN-T and Conformer — [arXiv:2206.15408](https://arxiv.org/abs/2206.15408), [arXiv:2210.09188](https://arxiv.org/abs/2210.09188)
