---
license: apache-2.0
base_model:
  - EleutherAI/pythia-70m
  - openai-community/gpt2
  - m-a-p/neo_scalinglaw_250M
  - BAAI/Aquila-135M-Intermediate
  - bigscience/bloom-560m
  - HuggingFaceTB/SmolLM2-135M
  - Qwen/Qwen3-0.6B
  - facebook/opt-125m
  - google/gemma-3-270m
tags:
  - onnx
  - interpretability
  - logit-lens
  - training-dynamics
  - lenslapse
  - multilingual
---

# LensLapse ONNX checkpoints

![LensLapse interface showing the logit-lens grid, training-step slider, and trajectory panel for "The capital of Japan is the city of," at step 8,000](https://raw.githubusercontent.com/iamtatsuki05/lenslapse/main/docs/assets/readme-hero.png)

This repository holds browser-runnable ONNX checkpoints for [LensLapse](https://lenslapse.iamtatsuki05.com/), an interactive logit-lens viewer that shows how a language model's next-token predictions change across layers and training steps.

The core suite provides 20 log-spaced training checkpoints each for [EleutherAI/pythia-14m](https://huggingface.co/EleutherAI/pythia-14m), [EleutherAI/pythia-70m](https://huggingface.co/EleutherAI/pythia-70m), and [EleutherAI/pythia-160m](https://huggingface.co/EleutherAI/pythia-160m). Three multilingual suites (`mapneo-250m/`, `aquila-135m/`, and `bloom-560m/`) add intermediate training checkpoints beyond English. Five single-checkpoint directories (`gpt2/`, `smollm2-135m/`, `qwen3-0.6b/`, `opt-125m/`, and `gemma3-270m/`) ship final weights only to test and demonstrate the ONNX export pipeline across additional decoder families.

- [Paper (AACL 2026 Demo)](https://aclanthology.org/2026.aacl-demo.9/)
- [Code (GitHub)](https://github.com/iamtatsuki05/lenslapse)
- [PyPI](https://pypi.org/project/lenslapse/)
- [Documentation](https://lenslapse.iamtatsuki05.com/docs/)
- [Project page](https://lenslapse.iamtatsuki05.com/about/)
- [Demo video (YouTube)](https://www.youtube.com/watch?v=OBnvG9Ru3j8)

## Contents

Each model lives in its own directory alongside a `manifest.json` file that records available steps, per-file sizes, and export-time parity metrics.

| Directory | Checkpoints | Backbone / lens size | Architecture |
|---|---|---|---|
| `pythia-14m/` | 20 (`step0` to `step143000`) | ~16 MB / ~13 MB | GPT-NeoX |
| `pythia-70m/` | 20 (`step0` to `step143000`) | ~91 MB / ~52 MB | GPT-NeoX |
| `pythia-160m/` | 20 (`step0` to `step143000`) | ~249 MB / ~77 MB | GPT-NeoX |
| `gpt2/` | 1 (`step0`, final) | ~250 MB / ~77 MB | GPT-2 LayerNorm |
| `mapneo-250m/` | 8 (`step16780` to `step1002650`) | ~372 MB / ~131 MB | hidden 1024, 8 layers, vocab 64128, Llama-style RMSNorm |
| `aquila-135m/` | 6 (`step250000` to `step1410844`) | ~392 MB / ~175 MB | hidden 576, 30 layers, vocab 151851, Llama-style RMSNorm |
| `bloom-560m/` | 8 (`step1000` to `step600000`) | ~1120 MB / ~514 MB | hidden 1024, 24 layers, vocab 250880, GPT-2-style LayerNorm |
| `smollm2-135m/` | 1 (`step0`, final) | ~273 MB / ~57 MB | hidden 576, 30 layers, vocab 49152, Llama-style RMSNorm |
| `qwen3-0.6b/` | 1 (`step0`, final) | ~1197 MB / ~311 MB | hidden 1024, 28 layers, vocab 151936, Llama-style RMSNorm |
| `opt-125m/` | 1 (`step0`, final) | ~252 MB / ~77 MB | hidden 768, 12 layers, vocab 50272, GPT-2-style LayerNorm |
| `gemma3-270m/` | 1 (`step0`, final) | ~540 MB / ~336 MB | hidden 640, 18 layers, vocab 262144, Gemma-style RMSNorm |

### Checkpoint file interface

Each `step{N}/` subdirectory holds two fp16 ONNX graphs.

| File | Interface | Role |
|---|---|---|
| `step{N}/backbone.f16.onnx` | `input_ids, attention_mask -> hidden_states [L+1, B, T, H]` | Embedding plus all transformer blocks |
| `step{N}/lens.f16.onnx` | `hidden [N, H] -> logits [N, V]` | Final norm plus unembedding |

The backbone outputs the **pre-final-layer-norm residual stream** after the embedding and after each transformer block. Applying `lens.f16.onnx` to any intermediate layer computes the logit lens, and applying it to the final layer reproduces the model's output distribution.

The exporter in `src/lenslapse/arch.py` (in the LensLapse GitHub repository) inspects each model's decoder stack, final norm, and unembedding generically without hard-coding Pythia's GPT-NeoX layout. That identity and its per-checkpoint export assertion hold across GPT-NeoX, Llama/Mistral-style RMSNorm (`mapneo-250m/`, `aquila-135m/`, `smollm2-135m/`, `qwen3-0.6b/`), Gemma 3's plus-one-weight RMSNorm (`gemma3-270m/`), and GPT-2-style LayerNorm (`gpt2/`, `bloom-560m/`, `opt-125m/`).

### Training step axes

- **`pythia-14m/`, `pythia-70m/`, `pythia-160m/`.** 20 training steps with `N` in `{0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1000, 2000, 4000, 8000, 16000, 32000, 64000, 128000, 143000}`.
- **`mapneo-250m/`.** 8 checkpoints with `N` in `{16780, 33550, 67110, 100660, 201330, 402650, 704640, 1002650}`. These integers represent **millions of cumulative training tokens**, since MAP-Neo labels its checkpoints by token count (for example, `16.78B`) and the LensLapse slider expects an increasing integer axis.
- **`aquila-135m/`.** 6 checkpoints at published training iterations with `N` in `{250000, 500000, 750000, 1000000, 1300000, 1410844}`. Only the pretrain phase is included. Aquila also publishes a separate, non-contiguous 3-checkpoint annealing phase at lower iteration numbers, which is omitted to keep the step axis monotonic.
- **`bloom-560m/`.** 8 checkpoints at published training steps with `N` in `{1000, 10000, 100000, 200000, 300000, 400000, 500000, 600000}`. BLOOM names its checkpoint revisions `global_step{N}`, so no step relabeling was needed.
- **`gpt2/`, `smollm2-135m/`, `qwen3-0.6b/`, `opt-125m/`, `gemma3-270m/`.** A single `step0/` pair containing the released final weights. None of these five models publishes intermediate training checkpoints.

### Architecture coverage and converter fixes

`smollm2-135m/`, `qwen3-0.6b/`, `opt-125m/`, and `gemma3-270m/` were added to test the converter across decoder families beyond Pythia. Two of them uncovered real exporter bugs.

- **SmolLM2 and Qwen3** resolved through the existing GPT-NeoX, Llama-style, and GPT-2 attribute lookup with no code changes.
- **OPT** broke the original base-module search. Its decoder stack sits at `model.model.decoder`, two attribute hops below `model`, so the older one-hop search failed with `no block list found on OPTModel`. Updating `src/lenslapse/arch.py` to resolve dotted multi-hop base paths fixed OPT and passed regression checks against every other shipped architecture. Note that `opt-125m/` carries a non-commercial license (see License and attribution below).
- **Gemma 3** broke the ONNX RMSNorm reconstruction. Gemma initializes RMSNorm weights near zero for training stability and computes `normalized(x) * (1 + weight)` at call time, whereas every other shipped model computes `normalized(x) * weight`. The previous exporter assumed the plain formula, producing a `23.2` max logit deviation against fp32 PyTorch on a real Gemma 3 checkpoint and failing the pipeline's `assert fp32_diff < 0.05` check. `export_checkpoints.py` now probes the norm module on a fixed random vector against both formulas and emits the matching graph. After the fix, `gemma3-270m/` passes with a `5.34e-5` max logit deviation. Note that `gemma3-270m/` carries Google's Gemma Terms of Use (see License and attribution below).

### Excluded architectures

Two additional model families hit known exporter limits and were left out.

- **Gemma 2.** Unlike Gemma 3, Gemma 2 models apply `tanh`-based final-logit softcapping after `final_norm -> lm_head`. Omitting softcapping causes a raw logit deviation of `~51` on a real checkpoint (top-1 predictions still agree because `tanh` is monotonic). No Gemma 2 model is included here.
- **OLMo 2.** The smallest public OLMo 2 checkpoint has 1B parameters, and its backbone (embedding plus transformer stack, about 1.28B parameters) serializes to about 2.6 GB in fp16. Plain `onnx.save()` enforces a 2 GB single-protobuf limit, and `export_checkpoints.py` does not use ONNX's external-data format yet. No smaller public OLMo 2 checkpoint is available.

## Fidelity

Weights are stored in fp16 and cast to fp32 at session load, so inference compute runs in fp32.

**Pythia suite.** Against fp32 PyTorch, top-1 lens predictions agree on 100.0% of `(layer, position)` cells over a 16-prompt suite at steps 8000, 64000, and 143000 (`src/lenslapse/fidelity_eval.py` in the LensLapse repository). Across all 20 checkpoints, the export-time probe shows a max logit deviation of `0.0087`. Dynamic int8 quantization was tested and rejected because final-layer top-1 agreement at step 143000 drops to `52%` with per-tensor quantization and `71%` with per-channel quantization.

**Other seven models.** MAP-Neo, Aquila, BLOOM, SmolLM2, Qwen3, OPT, and Gemma 3 were validated with the per-checkpoint export-time assertion (separate from the Pythia 16-prompt and int8 sweep). Every shipped checkpoint achieves 100.0% top-1 agreement between fp32 PyTorch and both fp32-ONNX and fp16-ONNX exports at every `(layer, position)` cell of the probe prompt.

| Model | Checkpoints | Max logit deviation vs. fp32 PyTorch |
|---|---|---|
| `mapneo-250m/` | 8 | `2.6e-5` to `1.6e-4` |
| `aquila-135m/` | 6 | `1.1e-4` to `1.8e-4` |
| `bloom-560m/` | 8 | `8.6e-6` to `7.6e-4` |
| `smollm2-135m/` | 1 | `3.03e-4` |
| `qwen3-0.6b/` | 1 | `1.02e-4` |
| `opt-125m/` | 1 | `3.19e-5` |
| `gemma3-270m/` | 1 | `5.34e-5` |

## Reproduce

```bash
uv run python -m lenslapse.export_checkpoints --model EleutherAI/pythia-70m --out ./models
uv run lenslapse add-model --model gpt2 --id gpt2 --label "GPT-2 124M" --final-only --models-root ./models
```

Some multi-checkpoint suites require extra flags in the LensLapse repository (`src/lenslapse/sources.py`, `resolve_subfolder_sources`, `--subfolder-map`, `--revision-template`, and `--tokenizer-ref`).

- MAP-Neo and Aquila publish checkpoints as subfolders inside a single git revision. Aquila's tokenizer also requires `trust_remote_code`.
- BLOOM's per-revision tokenizer files fail to load under current `transformers` due to a regression in `transformers`. Its tokenizer is loaded from the final `bigscience/bloom-560m` repository, which uses the same tokenizer across checkpoints of that run.
- Five multilingual models (`mapneo-250m/`, `aquila-135m/`, `bloom-560m/`, `qwen3-0.6b/`, and `gemma3-270m/`) use the combined English and Chinese curated prompt set in `src/lenslapse/prompts_zh_en.json`. The other six models use the English-only default.
- In the deployed web app, free-text live probing for `mapneo-250m/` and `aquila-135m/` requires a connected probe server. Both tokenizers rely on custom Python code (`tokenization_neo.py` and `tokenization_qwen.py`) with no fast-tokenizer (`tokenizer.json`) equivalent, so `transformers.js` cannot run them in the browser. Precomputed curated prompts work without client-side tokenization. See the verification checklist in `deployment.md` in the LensLapse repository.

## License and attribution

**Non-permissive license notice.** Three directories (`opt-125m/`, `gemma3-270m/`, and `bloom-560m/`) carry licenses with usage or redistribution restrictions. Read the full license text before deploying or redistributing any of these three models.

- **`opt-125m/` (non-commercial research only).** Derived from [facebook/opt-125m](https://huggingface.co/facebook/opt-125m), copyright Meta Platforms, under the [OPT-175B License Agreement](https://huggingface.co/facebook/opt-125m/blob/main/LICENSE.md). That license grants rights "solely for your non-commercial research purposes." Commercial use is prohibited.
- **`gemma3-270m/` (Gemma Terms of Use).** Derived from [google/gemma-3-270m](https://huggingface.co/google/gemma-3-270m), copyright Google, under the [Gemma Terms of Use](https://ai.google.dev/gemma/terms). Commercial use is permitted, with downstream obligations. Redistributing the weights in ONNX form requires passing the Agreement and its referenced [Prohibited Use Policy](https://ai.google.dev/gemma/prohibited_use_policy) to downstream recipients as enforceable terms, carrying prominent notice of any modification, and remaining subject to Google's unilateral right to restrict usage or terminate the Agreement for a violation.
- **`bloom-560m/` (BigScience RAIL License v1.0).** Derived from [bigscience/bloom-560m-intermediate](https://huggingface.co/bigscience/bloom-560m-intermediate), copyright BigScience Workshop, under the [BigScience RAIL License v1.0](https://huggingface.co/spaces/bigscience/license). Broad use and redistribution, including commercial use, are permitted subject to the use-based behavioral restrictions in Attachment A, which bind downstream recipients. It has no flow-down contract requirement or unilateral termination clause like Gemma's.

Every other directory in this repository uses Apache-2.0 or MIT.

| Model directory | Source repo | License | Attribution and notes |
|---|---|---|---|
| `pythia-14m/`, `pythia-70m/`, `pythia-160m/` | [EleutherAI/pythia-14m](https://huggingface.co/EleutherAI/pythia-14m), [pythia-70m](https://huggingface.co/EleutherAI/pythia-70m), [pythia-160m](https://huggingface.co/EleutherAI/pythia-160m) | Apache-2.0 | Copyright EleutherAI (Biderman et al., 2023, "Pythia: A Suite for Analyzing Large Language Models Across Training and Scaling"). |
| `gpt2/` | [openai-community/gpt2](https://huggingface.co/openai-community/gpt2) | MIT (Modified) | Copyright OpenAI (Radford et al., 2019). |
| `mapneo-250m/` | [m-a-p/neo_scalinglaw_250M](https://huggingface.co/m-a-p/neo_scalinglaw_250M) | Apache-2.0 | Copyright M-A-P community (Zhang et al., 2024, "MAP-Neo: Highly Capable and Transparent Bilingual Large Language Model Series"). Tokenizer redistributed from [m-a-p/neo_7b](https://huggingface.co/m-a-p/neo_7b) under the same license and authors, since the scaling-law repos omit a tokenizer. |
| `aquila-135m/` | [BAAI/Aquila-135M-Intermediate](https://huggingface.co/BAAI/Aquila-135M-Intermediate) | Apache-2.0 | Copyright Beijing Academy of Artificial Intelligence. |
| `bloom-560m/` | [bigscience/bloom-560m-intermediate](https://huggingface.co/bigscience/bloom-560m-intermediate) | [BigScience RAIL License v1.0](https://huggingface.co/spaces/bigscience/license) | Copyright BigScience Workshop. Behavioral restrictions in Attachment A apply downstream. |
| `smollm2-135m/` | [HuggingFaceTB/SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) | Apache-2.0 | Copyright Hugging Face. |
| `qwen3-0.6b/` | [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) | Apache-2.0 | Copyright Alibaba Cloud / Qwen team. |
| `opt-125m/` | [facebook/opt-125m](https://huggingface.co/facebook/opt-125m) | [OPT-175B License Agreement](https://huggingface.co/facebook/opt-125m/blob/main/LICENSE.md) | Copyright Meta Platforms. Non-commercial research only. |
| `gemma3-270m/` | [google/gemma-3-270m](https://huggingface.co/google/gemma-3-270m) | [Gemma Terms of Use](https://ai.google.dev/gemma/terms) | Copyright Google. Commercial use allowed with redistribution flow-down, modification notice, and Prohibited Use Policy. |

Conversion scripts are licensed under MIT. The `license` metadata field at the top of this file names Pythia's Apache-2.0 license, while every other directory keeps its own license. This repository redistributes derived weights unchanged in ONNX form.
