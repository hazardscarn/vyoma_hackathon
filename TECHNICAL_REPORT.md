# Quantizing Indic Parler-TTS for Edge Deployment: Methodology and Results

**Developed by:** David Babu

**Base model:** `ai4bharat/indic-parler-tts` · **Dev hardware:** NVIDIA GB10 (DGX Spark, Blackwell, aarch64, CUDA 13.0) · **Deployment target:** NVIDIA Jetson Orin Nano · **Date:** 2026-08-02

## Executive Summary

This report documents an end-to-end quantization study of `ai4bharat/indic-parler-tts`, a ~0.9B-parameter text-to-speech model covering 22 scheduled Indian languages plus English, with the goal of shrinking its memory footprint for deployment on a Jetson Orin Nano that must share memory with other running models. Five quantization approaches were evaluated (bitsandbytes NF4, HQQ, TorchAO int4, and a hand-implemented AWQ, alone and combined with TorchAO's real packing), judged jointly on VRAM, inference speed (RTF), and transcription quality (WER via ASR), never on VRAM alone.

Two naive/uniform methods (bitsandbytes, HQQ) failed outright — one to an outright audio-content collapse, the other to a catastrophic 11x speed regression. TorchAO's int4 weight-only quantization worked but carried a real, consistent quality tax across nearly every language. Because no off-the-shelf AWQ or GPTQ library could integrate with this model's non-standard encoder-decoder architecture without either a large registry-integration effort or a breaking dependency upgrade, AWQ's core algorithm was hand-implemented and verified against the reference source. Combined with TorchAO's real int4 packing (AWQ's per-channel scales folded through the network so the packing stays mathematically correct), the resulting checkpoint delivers TorchAO's real memory and speed profile with roughly **3.5x less quality degradation**:

| Method | VRAM load | VRAM peak | RTF | WER (vs. ground truth) | WER tax vs. baseline |
|---|---|---|---|---|---|
| fp16 baseline | 1.903 GB | 2.214 GB | 1.12 | 0.2655 | — |
| TorchAO int4 (naive) | 0.872 GB | 1.924 GB | 1.85 | 0.3618 | +0.0963 |
| AWQ (fake-quantization test) | 1.903 GB | 1.903 GB | 1.22 | 0.2768 | +0.0113 |
| **AWQ scales + TorchAO packing** | **0.876 GB** | **1.928 GB** | **1.77** | **0.2920** | **+0.0265** |

The AWQ+TorchAO-packed checkpoint is the recommendation carried forward: a ~54% reduction in load-time weight memory, a ~13% reduction in peak memory during generation, comparable inference speed to plain TorchAO, and the smallest quality cost of any compression method tried.

---

## 1. Background and Objective

Indic Parler-TTS is being evaluated for deployment on a Jetson Orin Nano, where it must coexist in memory with other running models — its current unquantized footprint (~2.2 GB peak) is too large a share of a constrained device's memory budget. The explicit objective was a **three-way tradeoff**, not a VRAM-first optimization: memory, inference speed, and transcription quality (word error rate) were treated as co-primary, and no method was accepted solely for a strong VRAM number if it degraded speed or quality unacceptably. All development and evaluation in this report ran on a GB10 dev machine (Blackwell architecture); portability to the Jetson Orin Nano's Ampere architecture is a separate, not-yet-completed verification step (see §8).

## 2. Base Model Architecture

`ai4bharat/indic-parler-tts` is **not** a decoder-only language model, which matters for tooling compatibility (§5.6) and for how it is quantized:

- **Text encoder**: a `google/flan-t5-large`-derived T5 encoder (24 layers, d_model=1024, d_ff=2816) that encodes the natural-language *voice description* (e.g. "Rohit's voice is clear and natural...") — not the text to be spoken.
- **Decoder**: a custom 24-layer, MusicGen-derived cross-attention decoder (hidden_size=1024, ffn_dim=4096, 16 attention heads) that autoregressively predicts discrete audio codec tokens, conditioned on the text encoder's output via cross-attention and on the text-to-speak via a prepended prompt embedding.
- **Audio codec**: a DAC (Descript Audio Codec) model, `ylacombe/dac_44khz`, with 9 codebooks and a 44.1kHz output sample rate at an 86Hz frame rate. The decoder predicts tokens for all 9 codebooks per frame; the DAC codec's decoder converts these back to a waveform.
- **Language/speaker coverage**: 22 constitutionally-scheduled Indian languages (per the `ai4bharat/Rasa` corpus) plus English, each with one or more officially-documented "recommended" named speakers baked into the model's training data via voice descriptions.

This encoder + custom-decoder + separate-codec structure is why the model isn't a drop-in fit for LLM-oriented quantization tooling (Unsloth, AutoAWQ, GPTQModel) built around a single, uniform decoder-only transformer stack.

## 3. Quantization Background

All methods evaluated here are **weight-only** post-training quantization (PTQ): only the linear layers' weights are compressed; activations remain in bf16/fp16 throughout. This is distinct from weight+activation (W8A8-style) schemes, which were not pursued (see §8 for why).

Key axes that differentiate the methods tried:

- **Granularity**: per-tensor (one scale for an entire weight matrix, crude) vs. per-channel (one scale per output row) vs. per-group (one scale per contiguous block of *N* input-dimension weights within a row — finer-grained, more storage overhead for scales, generally better accuracy). All methods here use **group_size=64**.
- **Calibration**: calibration-free methods (bitsandbytes, HQQ, plain TorchAO) derive quantization parameters purely from the weight tensor's own value distribution. Calibration-based methods (GPTQ, AWQ) additionally use real activation statistics from representative input data to choose better quantization parameters — at the cost of needing a calibration dataset and a forward-pass-based calibration procedure.
- **Rounding strategy**: naive round-to-nearest (bitsandbytes, HQQ, plain TorchAO) treats every weight identically; AWQ's activation-aware scaling treats weights connected to high-activation-magnitude ("salient") input channels specially, protecting them with more effective precision before rounding.

## 4. Experimental Methodology

### 4.1 Data

Two disjoint datasets were built from `ai4bharat/Rasa` (22 languages) and `ai4b-hf/GLOBE-annotated` (English), stratified by gender and speaking style:

- **`calibration_data/`**: 552 examples (24/language × 23 languages) — used only for calibration-based methods (AWQ), never evaluated on.
- **`eval_data/`**: 552 examples (24/language × 23 languages), fully disjoint row indices from calibration data — used for every method's WER/RTF measurement.

Chhattisgarhi is a documented, accepted gap: it is not a constitutionally-scheduled language and appears in no AI4Bharat flagship corpus.

### 4.2 Evaluation Harness (`eval_harness.py`)

Three metrics, measured identically across every method:

- **VRAM**: `torch.cuda.memory_allocated()` after model load (before any ASR model loads, to avoid contaminating the reading), and `torch.cuda.max_memory_allocated()` for peak-during-generation. Note: this machine's unified-memory architecture means `nvidia-smi` cannot report memory usage at all (`Memory-Usage: Not Supported`) — all VRAM figures in this report come from PyTorch's own allocator tracking, not `nvidia-smi`.
- **RTF (real-time factor)**: generation wall-clock time ÷ output audio duration, at a fixed `max_new_tokens=3000` (~35s at DAC's 86Hz frame rate) across all compared runs.
- **WER (word error rate)**: generated audio is transcribed and compared against the input text. `ai4bharat/indic-conformer-600m-multilingual` (CTC decoding) handles all 22 Indic languages; `openai/whisper-large-v3` handles English (IndicConformer does not support English). Two WER numbers are tracked per checkpoint: WER vs. the original ground-truth text, and WER vs. the fp16 baseline's own transcription for the same example (isolating "how much did quantization change the output" from "how good was the model to begin with").

### 4.3 Voice Description / Speaker Selection

Every generation requires a natural-language voice description. An initial small search (n=3 samples/speaker) found that using the model's **officially-documented named speakers** (e.g. "Rohit's voice is clear and natural...") rather than a generic description ("A clear, natural Hindi voice...") roughly halved WER. Given this size effect, a larger, statistically sturdier search (n=8 samples/speaker, random-sampled with a fixed seed, all 17 languages with documented recommended speakers) was run to pick the best speaker per language; 5 of 17 picks changed between the n=3 and n=8 runs, confirming the smaller sample wasn't reliable enough to trust for close calls. English was manually overridden to the automated runner-up ("Mary") over the narrow winner ("Thoma") on the basis of a direct subjective listening comparison — both were near-perfect on WER (<0.03), so listening was the only meaningful tiebreaker left.

### 4.4 Three Methodology Bugs Found via Manual Listening

All three were caught by a human actually listening to generated audio, not by any automated metric — a reminder that WER/VRAM/RTF are proxies, not substitutes for listening:

1. **Generation length truncation**: `max_new_tokens` defaulted to 400 (~4.55s of audio), silently truncating 358/552 (65%) of eval examples whose reference audio ran longer — every truncated example was scored as if the model omitted words it was never given the chance to generate, inflating WER for reasons unrelated to model quality. Fixed by raising the default to 3000.
2. **Generic vs. named-speaker descriptions** (§4.3).
3. **Missing `generation_config` when reloading without `from_pretrained()`** (§9): an attempt to build the pre-quantization model from config alone (skipping the gated base repo download) produced a model that passed `load_state_dict(strict=True)`'s "0 missing, 0 unexpected keys" check but generated 30+ seconds of near-silent audio on certain real-world inputs. Root-caused directly: `from_pretrained()` auto-loads a `generation_config.json` (`do_sample=True`, correct stop tokens); building the model any other way leaves it at library defaults (effectively greedy decoding), which degenerates on this codec-token decoder. `generation_config` isn't a model parameter or buffer, so no state-dict key check catches its absence. Caught only by generating real content and listening to it end-to-end, not by any automated check. Full writeup in §9.

Every result in this report other than the (deliberately unaffected) bitsandbytes and TorchAO-decoder-only rows reflects fixes 1 and 2. Fix 3 affects only the `tts_exports` inference module (§9), not any of the quantization/evaluation results in §5–6, since all of those were generated via the proven-correct `from_pretrained`-first reload path throughout.

## 5. Methods Attempted

### 5.1 fp16 Baseline

The unquantized reference point. **VRAM: 1.903 GB load / 2.214 GB peak. RTF: 1.12. WER: 0.2655** (23-language weighted average). Per-language WER ranges from 0.007 (English) to 0.870 (Kashmiri, one of six languages with no documented recommended speaker, stuck on a generic description).

### 5.2 bitsandbytes NF4 — Failed

Uniform 4-bit NF4 quantization (`BitsAndBytesConfig(load_in_4bit=True)`), no calibration. VRAM was attractive (0.847 GB / 1.159 GB, ~48% peak reduction) and RTF was only modestly worse (1.73), but **WER was ≈1.0 — essentially total unintelligibility**. Root-caused directly, not assumed: 100% of generations hit the length cap (vs. 67% for baseline) with near-clipping amplitude (~0.97-0.999 vs. baseline's ~0.1-0.9) — the decoder loses the ability to predict a stop token and produces corrupted audio. Two independent ASR systems both return empty transcriptions on real, valid (non-silent, correct-duration) audio, confirming the failure is in the generated *content*, not the eval pipeline. This is exactly the kind of blind spot VRAM/RTF alone cannot catch.

### 5.3 HQQ — Failed

4-bit weight-only quantization via the `hqq` library. Required excluding the T5 text encoder (`skip_modules`) due to a known upstream incompatibility (`HQQLinear` replaces the whole module and loses the `.weight` attribute T5's internal code expects — a documented bug, huggingface/transformers#36254). Even after that workaround, and after ruling out every available fused backend (`torchao_int4`: genuine version incompatibility; Marlin: documented Ampere-only, incompatible with this Blackwell GPU by design), **RTF was 11.17 — roughly 10x slower than baseline**, consistent across every language. Speed alone rules this out regardless of quality.

### 5.4 TorchAO int4 (Weight-Only)

`torchao.quantization.quantize_()` with `Int4WeightOnlyConfig(group_size=64, int4_packing_format="tile_packed_to_4d")`. Mechanistically different from HQQ: rather than replacing the whole `nn.Linear` module, TorchAO swaps the `.weight` *tensor* for a quantized tensor subclass (`Int4TilePackedTo4dTensor`) that still passes as a normal `torch.Tensor` to the rest of PyTorch — this is why it doesn't hit HQQ's T5-compatibility crash. The `tile_packed_to_4d` packing format was chosen specifically because the default packing format requires an optional `mslk` kernel package with no aarch64 wheel.

Two configurations were tried: **decoder-only** (T5 encoder protected, kept at bf16) and **full** (encoder + decoder both quantized, only `lm_heads` excluded). Protecting the encoder did **not** measurably help — full-model WER (0.3618) was marginally *better* than decoder-only (0.680, under the pre-fix measurement) while costing ~450MB more VRAM for no benefit, so full-model was carried forward.

**Full-model TorchAO results: VRAM 0.872 GB / 1.924 GB (54% load-time reduction, 13% peak reduction — peak is dominated by activations/KV-cache growth during decoding, which weight quantization doesn't touch). RTF: 1.85 (slightly *worse* than fp16 baseline's 1.12 — there is no fused int4 kernel for this hardware/format combination, so int4 weights must be unpacked back to a compute dtype on every forward pass). WER: 0.3618, a +0.0963 tax vs. baseline, present in every language**, worst in the six languages with no documented recommended speaker (Urdu +0.30, Santali +0.28, Sindhi +0.26) and smallest in English (+0.012).

### 5.5 GPTQ — Skipped

`GPTQModel` (the maintained successor to the now-archived AutoGPTQ) requires the target architecture to be registered in its internal model list (`gptqmodel/models/<name>.py`) — there is no generic entry point for an arbitrary custom encoder-decoder model. It does expose a standalone, architecture-agnostic low-level `GPTQ` primitive class, but building the correct sequential, cascading-error-compensation calibration loop around it for this non-standard architecture was judged a bigger, more bug-prone undertaking than pursuing AWQ instead, and was not attempted.

### 5.6 AWQ — Hand-Implemented

**Why not an off-the-shelf library.** Every AWQ/GPTQ tool investigated hit a real integration blocker, each confirmed directly rather than assumed:

- **AutoAWQ**: requires the same kind of architecture registry as GPTQModel, *and* its base class (`BaseAWQForCausalLM`) is built specifically around decoder-only causal LMs (a single stack of identical transformer blocks) — no encoder-decoder support at all. The project is also deprecated/archived (May 2025).
- **llm-compressor** (the actively maintained vLLM-project successor to both AutoAWQ and AutoGPTQ): the only one of the three demonstrated to work on a comparable encoder-decoder architecture (a working Whisper example, loading via `WhisperForConditionalGeneration.from_pretrained()` directly, no registry). But it requires `transformers==5.10.1`; this project is pinned to `4.46.1` for compatibility with `parler_tts`'s own modeling code. Tested directly in an isolated venv rather than assumed incompatible: `parler_tts`'s own generation code fails immediately (`ImportError: cannot import name 'isin_mps_friendly' from transformers.pytorch_utils`) — `logits_processors.py` is part of the actual generation path, not a peripheral feature, and `parler-tts`'s package metadata pins `transformers<=4.46.1,>=4.46.1` (an exact version), confirming this is a real hard dependency, not an overly conservative pin.

Given this, AWQ's algorithm was implemented directly against the model, in the existing, already-verified `transformers==4.46.1` environment.

**Algorithm** (`awq_quantizer.py`), ported and verified formula-by-formula against the official reference implementation (`mit-han-lab/llm-awq`), not reconstructed from general recollection:

- **Per-channel scale search**: for each target layer, grid-search 21 values of a ratio parameter (0 to 1 in steps of 1/20). Candidate scale `s = x_max^ratio`, normalized by `s / sqrt(s.max() · s.min())`, where `x_max` is the mean absolute calibration activation per input channel. The weight is scaled (`W·s`), quantized, and divided back by `s`; the ratio minimizing output reconstruction error (MSE against real cached calibration activations) is kept.
- **Per-group clipping** (a secondary refinement, included in full rather than skipped for expedience): grid-searches a clip ratio (100% down to 50% of the original per-group max, 20 steps) that further minimizes reconstruction MSE, applied after scaling. Query/key attention projections are excluded from clipping, matching the reference — this caught a real implementation gap during development: the T5 text encoder's attention layers are named `SelfAttention.q`/`.k` (no `_proj` suffix, unlike the decoder's `q_proj`/`k_proj`), which a naive substring check silently missed, leaving encoder attention layers unprotected until corrected.
- **Verified on synthetic data** with realistic outlier-channel structure before ever touching the real model: AWQ's scale search reduced reconstruction MSE 39% vs. naive round-to-nearest; clipping added a further ~9.5%.

**Calibration data pipeline**: every calibration example is a real audio file, resampled to 44.1kHz, encoded to genuine DAC discrete codes via the model's own `audio_encoder.encode()`, and used as `labels` in a single teacher-forced `model(..., labels=...)` forward call (the model's own documented training interface, which right-shifts labels into `decoder_input_ids` internally). This is what lets the decoder's self-attention and cross-attention layers see realistic activations during calibration — calibrating on the model's own uncalibrated, potentially-degenerate generated audio would be circular. Forward-pre-hooks on all 408 target `nn.Linear` layers (every layer except `lm_heads`, matching TorchAO's full-model config) capture real input activations during these passes.

**Deliberate, disclosed deviation from the reference**: the reference implementation calibrates sequentially, block-by-block, with each block's calibration inputs coming from the *previous* block already being quantized (cascading error compensation). This implementation calibrates every layer independently, off the original unquantized model's activations, in a single pass — a standard simplification that loses some cross-layer error compensation but keeps the implementation tractable and verifiable for this non-standard architecture.

**Fake-quantization results**: run first as a "fake-quantization" test — weights scaled, quantized, dequantized, and un-scaled back to plain bf16 tensors in place, so the checkpoint is structurally identical to baseline (no packing, no tensor subclass) and VRAM/RTF are unaffected by design. This isolates one question: does AWQ's smarter rounding beat TorchAO's naive rounding at the *same* bit-width? Full 552-example run, 0 failures: **WER 0.2768, a +0.0113 tax vs. baseline — roughly 9x smaller than TorchAO's +0.0963**, and better than TorchAO in every single language, several by 5-20x (Urdu: AWQ *improves* on baseline by −0.063 vs. TorchAO's +0.302 collapse).

### 5.7 AWQ Scales + TorchAO Real Packing (Final Method)

The fake-quantization result decisively answered the algorithm question but produced no deployable memory or speed benefit. The natural next step: apply AWQ's per-channel scale to each weight *before* handing it to TorchAO's `quantize_()`, so the resulting `Int4TilePackedTo4dTensor` genuinely inherits AWQ's channel protection — a real, compressed, deployable checkpoint.

**Why this isn't a trivial swap.** TorchAO's `quantize_()` computes its own group-wise quantization parameters from whatever weight values it's given; it doesn't accept an externally-supplied scale. And unlike the fake-quantization version, a packed int4 tensor can't have a scale "divided back out" afterward — packing *is* the weight used in the real forward pass. So the reciprocal scale correction has to be folded into whatever module produces that layer's *input* instead, so the computation stays correct at inference time.

**Structural facts established before implementing, not assumed:**

- Layers sharing an input (e.g., a Q/K/V triple all reading the same preceding LayerNorm output) must share **one** scale, since only one correction can be folded into that one shared module. Empirically confirmed (not just architecturally reasoned): every one of the 24 decoder layers' cross-attention K/V projections reads the *bit-identical* encoder output tensor (verified via forward-hook comparison across layers 0, 5, and 23) — so all 48 of those layers share one global scale, folded into the T5 encoder's own final LayerNorm.
- T5's `LayerNorm` is RMSNorm-style with **no bias**; the decoder's is a standard `nn.LayerNorm` **with bias** — both weight and bias must be divided by the scale for the decoder's norms.
- Attention output projections (`o`/`out_proj`) have no preceding norm — their input is the attention-weighted sum over V. Because attention is a linear combination (weights sum to 1, no nonlinearity), the correction folds exactly into that same attention's V-projection output rows instead.
- FFN down-projections (T5's `wo`, the decoder's `fc2`) read their input *after* a GELU nonlinearity — `GELU(a·x) ≠ a·GELU(x)`, so no clean weight-level fold exists. Rather than carry a persistent runtime-hook correction through save/reload (a real, silent-failure risk if a hook is ever not re-registered exactly right), these two layer types (48 of 408 target layers, ~12%) are quantized with plain TorchAO — no AWQ protection. A deliberate, disclosed simplification, not an oversight.

This reduces 408 individually-quantized layers to 193 scale-search groups plus 48 unprotected "plain" layers.

**Verification before trusting the full run**: smoke-tested first on a small calibration subset — the implementation asserts that every purportedly shared-input group's calibration statistics actually match within 1% across members, which held for every one of 193 groups (a wrong architectural assumption would have raised a warning here, not silently produced bad output). Then, critically, **teacher-forced loss was compared directly against the original unmodified model** on real held-out data before scaling up:

| Language | Original loss | Transformed loss | Δ |
|---|---|---|---|
| Bengali | 6.9635 | 6.9740 | +0.0104 |
| English | 6.9618 | 6.9653 | +0.0035 |
| Hindi | 7.0521 | 7.0764 | +0.0243 |
| Tamil | 6.9757 | 6.9983 | +0.0226 |

Small, consistent increases are the signature of correct fold math — a wrong sign, wrong axis, or wrong fold target would blow the loss up by orders of magnitude or produce NaN, not shift it by hundredths.

**Full results**: 552/552 calibration passes and 552/552 eval generations, 0 failures at either stage. Mean weight reconstruction error 0.0804 — roughly half the fake-quantization version's 0.1614, encouraging even before quantization noise is reintroduced.

| Metric | Value |
|---|---|
| VRAM after load | 0.876 GB |
| VRAM peak (generation) | 1.928 GB |
| RTF | 1.769 |
| WER vs. ground truth | 0.2920 |
| WER vs. baseline's own output | 0.2905 |
| WER tax vs. baseline | +0.0265 |

VRAM/RTF land almost exactly where predicted — essentially identical to plain TorchAO full, since the same 408 layers are packed with the same int4/group_size=64 format; this combination changes *what's inside* the compressed weights, not how much gets compressed. The WER tax (+0.0265) is roughly 3.5x smaller than TorchAO's naive +0.0963, though somewhat worse than the fake-quantization version's idealized +0.0113 — the real cost of folding scales through the network and leaving 12% of layers (the FFN down-projections) unprotected, rather than the fake-quant version's fully self-contained, every-layer-protected approach.

**A methodology note surfaced by this run's own numbers, corrected before reporting**: the first computed overall RTF was a nonsensical 30.6. Root cause: one example (`Dogri_eval_1.wav`) generated essentially zero-length audio (0.000023s); dividing a real generation time by that near-zero duration produced a single-example RTF of 15,904, which dominated a naive per-example mean. Every language's actual RTF was a normal ~1.75-1.85 (confirmed individually per language, and by recomputing the aggregate as total-time/total-duration rather than a mean-of-ratios — both the technically correct way to aggregate a rate and naturally immune to one near-zero-duration outlier). Checked all four checkpoints' raw per-example data for the same flaw: only this one had any near-zero-duration examples, so no other reported RTF in this report is affected. Fixed permanently in `eval_harness.py`'s aggregation logic.

## 6. Final Comparative Results

**Overall (23-language weighted average):**

| Method | VRAM load | VRAM peak | RTF | WER (text) | WER tax vs. baseline |
|---|---|---|---|---|---|
| fp16 baseline | 1.903 GB | 2.214 GB | 1.12 | 0.2655 | — |
| bitsandbytes NF4 | 0.847 GB | 1.159 GB | 1.73 | ≈1.00 | **FAILED** |
| HQQ | 1.308 GB | 1.31–1.62 GB | 11.17 | 0.564 | **FAILED** (speed) |
| TorchAO int4 (naive, full-model) | 0.872 GB | 1.924 GB | 1.85 | 0.3618 | +0.0963 |
| AWQ (fake-quantization test) | 1.903 GB | 1.903 GB | 1.22 | 0.2768 | +0.0113 |
| **AWQ scales + TorchAO packing** | **0.876 GB** | **1.928 GB** | **1.77** | **0.2920** | **+0.0265** |

**Per-language WER, sorted by AWQ+TorchAO's degradation vs. baseline:**

| Language | Baseline | TorchAO (naive) | AWQ (fake-quant) | AWQ+TorchAO packed | Δ (AWQ+TorchAO) | Δ (TorchAO) |
|---|---|---|---|---|---|---|
| Konkani | 0.355 | 0.562 | 0.375 | 0.492 | +0.137 | +0.207 |
| Sindhi | 0.402 | 0.661 | 0.481 | 0.530 | +0.128 | +0.259 |
| Santali | 0.376 | 0.659 | 0.431 | 0.477 | +0.102 | +0.283 |
| Tamil | 0.280 | 0.390 | 0.310 | 0.355 | +0.074 | +0.110 |
| Urdu | 0.282 | 0.584 | 0.219 | 0.354 | +0.072 | +0.302 |
| Dogri | 0.252 | 0.328 | 0.260 | 0.296 | +0.044 | +0.077 |
| Malayalam | 0.184 | 0.180 | 0.186 | 0.223 | +0.039 | −0.003 |
| Kashmiri | 0.870 | 1.060 | 0.931 | 0.901 | +0.031 | +0.190 |
| Odia | 0.167 | 0.220 | 0.187 | 0.194 | +0.026 | +0.052 |
| English | 0.007 | 0.019 | 0.008 | 0.032 | +0.026 | +0.012 |
| Marathi | 0.078 | 0.097 | 0.127 | 0.098 | +0.020 | +0.019 |
| Kannada | 0.463 | 0.505 | 0.495 | 0.483 | +0.019 | +0.042 |
| Bodo | 0.226 | 0.273 | 0.235 | 0.240 | +0.015 | +0.047 |
| Maithili | 0.439 | 0.679 | 0.454 | 0.454 | +0.014 | +0.240 |
| Hindi | 0.108 | 0.136 | 0.120 | 0.119 | +0.011 | +0.028 |
| Punjabi | 0.111 | 0.163 | 0.106 | 0.121 | +0.011 | +0.052 |
| Nepali | 0.114 | 0.157 | 0.092 | 0.123 | +0.009 | +0.042 |
| Assamese | 0.320 | 0.325 | 0.332 | 0.319 | −0.001 | +0.005 |
| Telugu | 0.181 | 0.216 | 0.174 | 0.170 | −0.010 | +0.035 |
| Gujarati | 0.107 | 0.178 | 0.112 | 0.090 | −0.016 | +0.071 |
| Bengali | 0.257 | 0.333 | 0.263 | 0.235 | −0.022 | +0.076 |
| Manipuri | 0.317 | 0.412 | 0.308 | 0.271 | −0.045 | +0.095 |
| Sanskrit | 0.212 | 0.185 | 0.160 | 0.139 | −0.073 | −0.027 |

Six of 23 languages improve over baseline under AWQ+TorchAO packing, plausibly noise at n=24/language rather than a real effect, but notable that TorchAO shows this pattern in only two languages (both marginal). Degradation, where present, is smallest in exactly the languages that already have a documented named speaker; the worst-hit languages under both quantized methods (Konkani, Sindhi, Santali, Kashmiri, Maithili, Urdu) are the six with no documented recommended speaker.

## 7. Discussion

**Why the bit-width isn't the main driver of quality loss.** The single most important empirical result in this study is the comparison between TorchAO's naive round-to-nearest and AWQ's calibration-aware scaling *at the identical 4-bit/group_size=64 target*: WER tax dropped from +0.0963 to +0.0265 (packed) or +0.0113 (fake-quant), purely from changing *how* the rounding is chosen, not how much compression is applied. This suggests that for this model, most of the quality cost commonly attributed to "going to 4-bit" is actually attributable to the quantization *algorithm's* sophistication, and is substantially recoverable with better calibration.

**Measurement rigor mattered as much as the quantization work itself.** Several distinct measurement bugs were found and fixed over the course of this study, each of which would have silently corrupted a reported result had it gone unnoticed: VRAM readings contaminated by ASR models loaded before the TTS-only snapshot; a harness field (`vram_peak_gb`) that was snapshotted before the generation loop even ran and so never reflected true peak usage; a checkpoint-reload pattern (`torch.load(map_location=device)`) that transiently doubles memory before `load_state_dict()` cleans it up, inflating one reported peak to 3.8GB when the true figure was 1.9GB; and the naive-mean RTF aggregation bug described in §5.7. In every case, the fix was to verify the suspicious number against an independent, controlled measurement rather than report it at face value.

**VRAM headline numbers can be misleading.** Weight-only quantization shrinks *load-time* memory dramatically (54% for both TorchAO configurations) but *peak* memory during actual generation shrinks far less (13%), because peak is dominated by activations and KV-cache growth during autoregressive decoding, which weight quantization does not touch. The 54% figure is the more attention-grabbing one, but the 13% figure is the one that determines whether this model actually fits alongside other models on a memory-constrained device.

## 8. Limitations and Future Work

- **Jetson Orin Nano portability is not yet verified.** All quantization and evaluation in this report ran on the GB10 dev machine's Blackwell GPU. The Jetson Orin Nano is Ampere-architecture; compiled/fused kernels (including TorchAO's `tile_packed_to_4d` int4 kernel) are not guaranteed to transfer as-is, and package/wheel availability for aarch64 + Ampere specifically has not been checked. This is the next concrete step before considering the quantization work deployment-complete.
- **The FFN down-projections (12% of layers) carry no AWQ protection** in the packed checkpoint, by deliberate choice (§5.7) rather than oversight — a persistent runtime-hook correction was judged too much silent-failure risk relative to its benefit. A future iteration could revisit this with more investment in hook-persistence correctness if the quality gap in the six worst-affected languages (Konkani, Sindhi, Santali, Kashmiri, Maithili, Urdu) needs closing further.
- **RTF is not improved over the fp16 baseline** by either TorchAO configuration or the combined AWQ+TorchAO checkpoint — none of the int4 formats tried have a fused kernel that dequantizes-and-matmuls in one pass for this hardware, so int4 weights are unpacked to a compute dtype every forward pass. GPTQ's typical fused kernels (Marlin, ExLlama) were not evaluated in practice (§5.5) and have their own documented gaps on newer Blackwell hardware, so it's unclear whether pursuing GPTQ further would have resolved this.
- **Batched/parallel generation was not implemented.** Every eval run in this study processes one example at a time; batching multiple examples per `generate()` call (validated for correctness first) is a promising, unexplored lever for faster future evaluation cycles, orthogonal to the quantization work itself.
- **Weight+activation quantization (W8A8) and KV-cache quantization were considered but not pursued.** The former risks real accuracy loss from activation outliers without a demonstrated need (peak VRAM is dominated by KV-cache, not matmul activation buffers, for this workload); the latter was found to be explicitly unsupported for encoder-decoder architectures in the pinned `transformers` version (`_supports_quantized_cache = False` for T5, with the comment "enc-dec models don't support yet").

## 9. Inference Module

A minimal, self-contained inference module ships alongside this report in `tts_exports/`. The checkpoint weights (~820MB, too large for a plain GitHub file) are hosted separately on Hugging Face Hub at [hazardscarn10/indic-parler-tts-awq-int4](https://huggingface.co/hazardscarn10/indic-parler-tts-awq-int4) — a **public, non-gated** repo — and downloaded automatically (and cached) on first use. No Hugging Face token or account is needed for anything: the model skeleton is built on a meta device (via `accelerate.init_empty_weights()`) straight from the checkpoint's own saved `config.json` — no weight download of any kind, real or random — then quantized with `quantize_()` and filled in from the checkpoint's own `state_dict.pt`. The gated `ai4bharat/indic-parler-tts` repo is never contacted. `load()` takes roughly 2-5 seconds this way, versus ~24-26 seconds routing through the base model's `from_pretrained()` (even with a warm cache) — relevant for deployment on memory-constrained devices that need to load and unload the model repeatedly.

**This wasn't the first attempt, and the first two were both wrong in instructive ways.** An earlier version built the pre-quantization skeleton from config alone with real (non-meta) random initialization. `load_state_dict()` reported "0 missing, 0 unexpected keys" — which looked like a clean, fully verified reload — but the resulting model was **silently broken**: on certain real-world inputs it generated 30+ seconds of near-silent audio that never found a natural stopping point, while the same checkpoint reloaded via `from_pretrained()` first (real base-model weights, then quantize, then overwrite via `load_state_dict`) produced correct, healthy audio for the identical input. This was caught only by generating real content and listening to it, not by any automated check.

The investigation ruled out several plausible-sounding explanations before landing on the real one:
- **Not a tensor-subclass reload/serialization bug.** Building the skeleton on a true meta device (no values at all, not even random ones) reproduced the identical failure — ruling out "quantized values need to be computed from realistic data" as the mechanism.
- **Not solvable by transplanting the exact correct tensor objects.** Extracting `state_dict(keep_vars=True)` (live tensor objects, no `.detach()`) from a known-good model and attaching them via `load_state_dict(..., assign=True)` onto a fresh meta skeleton *still* reproduced the failure.
- **The actual cause**: `model.generate()` reads its sampling behavior from `model.generation_config` (`do_sample`, `eos_token_id`, `decoder_start_token_id`, etc.). `from_pretrained()` auto-populates this from a `generation_config.json`; building the model any other way leaves it at library defaults (effectively greedy decoding), which degenerates into near-silent runaway output on this codec-token decoder. `generation_config` is not a parameter or buffer, so it's invisible to `load_state_dict()` and to any state-dict-key-based check. Confirmed directly: explicitly setting `model.generation_config = GenerationConfig.from_pretrained(checkpoint_dir)` on a meta-built skeleton produces output numerically identical to the proven-correct `from_pretrained` path under matched seeds, across every test case that previously failed.

A whole-model pickling approach was also investigated as a way to skip rebuilding the quantized structure entirely, but was abandoned after hitting a reproducible `functools.partial` pickling error deep in the object graph — not something to trust in a shipped path, and unnecessary once the real fix was found. See `tts_exports/model_loader.py`'s module docstring for the full incident writeup.

```python
from tts_exports import QuantizedParlerTTS, TTSInferencer

engine = QuantizedParlerTTS()   # downloads/caches checkpoint from HF Hub; no token needed
engine.load()

tts = TTSInferencer(engine)
tts.speak("Hello world", language="English")   # plays it directly (default)
tts.speak("नमस्ते दुनिया", language="Hindi", output="file", out_path="out.wav")

engine.unload()                # frees GPU memory
```

`QuantizedParlerTTS` owns the model and its GPU memory (`load()`/`unload()`, or use as a context manager); `TTSInferencer` runs generation against a loaded engine. Voice is controlled by `language=` (uses that language's empirically-best named speaker from the n=8 search in §4.3), `speaker=` (any named speaker directly), `description=` (full manual control), or `gender="female"` (a named female speaker where one is confirmed, otherwise a gender-worded generic description — see `tts_exports/feminine_speakers.json`). `speak()` is the single entry point covering the common cases — `output="play"` (default, direct audio-device playback via the optional `sounddevice` package) or `output="file"` (writes to `out_path=`) — with `synthesize()`, `synthesize_to_file()`, `play()`, and `synthesize_stream()` (yields chunked audio for feeding a queue/socket — note this doesn't reduce time-to-first-audio, since `model.generate()` produces the complete waveform in one internal pass before anything is returned) available directly for more control. For no-internet deployment, `huggingface_hub` network calls (not the package itself, which `transformers`/`parler_tts` depend on regardless) can be avoided via `HF_HUB_OFFLINE=1` once the cache is populated, or by passing a local directory path to `checkpoint_dir=` directly. See `tts_exports/example_usage.py` for a runnable end-to-end example, or `tts_exports/example_notebook.ipynb` for an interactive walkthrough with inline audio players (viewable directly on GitHub without running anything) — both re-verified working after this fix, including 3 full load/generate/unload cycles confirming no VRAM leak (0.86-0.90 GB on load, consistent with §5.7's measured figure).

## References

- Lin, J., Tang, J., et al. "AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration." MLSys 2024. [arXiv:2306.00978](https://arxiv.org/abs/2306.00978). Reference implementation: [github.com/mit-han-lab/llm-awq](https://github.com/mit-han-lab/llm-awq).
- Frantar, E., et al. "GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers." [arXiv:2210.17323](https://arxiv.org/abs/2210.17323).
- PyTorch TorchAO: [pytorch.org/blog/pytorch-native-architecture-optimization](https://pytorch.org/blog/pytorch-native-architecture-optimization/).
- Indic Parler-TTS: [huggingface.co/ai4bharat/indic-parler-tts](https://huggingface.co/ai4bharat/indic-parler-tts).
- IndicConformer ASR: [huggingface.co/ai4bharat/indic-conformer-600m-multilingual](https://huggingface.co/ai4bharat/indic-conformer-600m-multilingual).
- Full internal documentation: `quantization_plan/00-masterplan.md` (scoreboard and final verdict), `quantization_plan/04-awq.md` (complete AWQ methodology and results), `quantization_plan/02-torchao-selective.md`, `quantization_plan/00-baseline.md`, `quantization_plan/eval-metrics.md`, `quantization_plan/data-strategy.md`.
