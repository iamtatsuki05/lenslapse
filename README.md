<h1 align="center">LensLapse ⧖</h1>

<p align="center">
  <b>A fully in-browser time-lapse for the logit lens: scrub across Pythia's public training checkpoints and watch next-token predictions crystallize from noise into knowledge — layer by layer, with zero backend.</b>
</p>

<p align="center">
  <a href="https://aclanthology.org/2026.aacl-demo.9/"><img alt="Paper: AACL-IJCNLP 2026 Demo" src="https://img.shields.io/badge/Paper-AACL--IJCNLP%202026%20Demo-ed1c24"></a>
  <a href="https://lenslapse.iamtatsuki05.com/"><img alt="Live demo" src="https://img.shields.io/badge/Live%20demo-lenslapse.iamtatsuki05.com-2ea44f"></a>
  <a href="https://lenslapse.iamtatsuki05.com/about/"><img alt="Project page" src="https://img.shields.io/badge/Project-page-blue"></a>
  <a href="https://lenslapse.iamtatsuki05.com/docs/"><img alt="Documentation" src="https://img.shields.io/badge/Docs-guides%20%2B%20API-informational"></a>
  <a href="https://www.youtube.com/watch?v=OBnvG9Ru3j8"><img alt="Demo video" src="https://img.shields.io/badge/YouTube-demo%20video-FF0000?logo=youtube&logoColor=white"></a>
</p>
<p align="center">
  <a href="https://pypi.org/project/lenslapse/"><img alt="PyPI" src="https://img.shields.io/pypi/v/lenslapse"></a>
  <a href="https://pypi.org/project/lenslapse/"><img alt="Python" src="https://img.shields.io/pypi/pyversions/lenslapse"></a>
  <a href="https://huggingface.co/iamtatsuki05/lenslapse-onnx"><img alt="Hugging Face checkpoints" src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-lenslapse--onnx-yellow"></a>
  <a href="https://github.com/iamtatsuki05/lenslapse/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/iamtatsuki05/lenslapse/actions/workflows/ci.yml/badge.svg"></a>
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/License-MIT-yellow.svg"></a>
</p>

<p align="center">
  <img alt="The LensLapse interface: logit-lens grid, training-step slider, and trajectory panel for &quot;The capital of Japan is the city of,&quot; at step 8,000 — &quot;Tokyo&quot; flashes in and out of the top-1 slot as training progresses." src="https://raw.githubusercontent.com/iamtatsuki05/lenslapse/main/docs/assets/readme-hero.png">
</p>

<p align="center">
  Works in any modern browser (WebGPU when available, WASM otherwise) · <code>pip install lenslapse</code> · <a href="#citation">Citation</a>
</p>

<p align="center">
  <img alt="Clicking play scrubs the whole slider automatically: the grid crystallizes from noise into &quot;Tokyo,&quot; layer by layer." src="https://raw.githubusercontent.com/iamtatsuki05/lenslapse/main/docs/assets/readme-playback.gif">
</p>

## Eleven shipped models, one architecture-generic recipe

| Model | Params | Checkpoints | Languages |
|---|---|---|---|
| Pythia 14M / 70M / 160M | 14M–160M | 38 training steps (14M/70M) or 20 (160M) for curated prompts; 20 each for live probing | English |
| GPT-2 | 124M | final checkpoint | English |
| MAP-Neo | 250M | 8 training steps (Hub subfolders) | Chinese/English |
| BAAI Aquila | 135M | 6 training steps (Hub subfolders) | Chinese/English |
| BLOOM | 560M | 8 training steps (`global_step{N}` revisions) | Multilingual (46 languages) |
| SmolLM2 | 135M | final checkpoint | English |
| Qwen3 | 0.6B | final checkpoint | Multilingual |
| OPT | 125M | final checkpoint | English |
| Gemma 3 | 270M | final checkpoint | Multilingual |

Switchable in the header, each labeled by its documented language support ("Multilingual", "Chinese/English", or untagged for English-only) and offering only the curated prompts it can actually handle. The recipe itself is architecture-generic (GPT-NeoX, GPT-2, Llama-style RMSNorm, Mistral-style RMSNorm, and Gemma-style plus-one-weight RMSNorm models all pass the parity check — see `src/lenslapse/check_arch_parity.py`); a layout the generic heuristic can't reach registers an explicit override in one line via `register_architecture()` (`src/lenslapse/arch.py`), without touching the resolver itself. `opt-125m` and `gemma3-270m` carry non-Apache-2.0/MIT licenses — see `docs/model-card.md` before redistributing or deploying them.

## Highlights

- **One-click figure export**: the current view (grid + trajectory + metadata) downloads as a publication-ready PNG (3× pixel density) or PDF.
- Curated prompts are **instant**: logit-lens grids across training checkpoints are precomputed (fp32) and served as static JSON.
- Free-text prompts run **live**, in your browser or on a connected probe server: one click probes every checkpoint automatically, so the same ▶ playback that animates curated prompts works for anything you type, and comparing two models falls back to a live probe when one of them has no precomputed match for the prompt — your prompt never leaves your device unless a probe server is connected. MAP-Neo and Aquila's tokenizers rely on custom Python code with no browser-compatible fast-tokenizer equivalent, so free-text live probing those two specifically needs a connected probe server; their curated prompts are unaffected.

## Quick start: probe your own models (no checkout needed)

```bash
pip install lenslapse
lenslapse server        # serves the web app AND the probe API on one local port, then opens it
```

Everything runs on `http://localhost:8017/` — the UI is bundled into the package, so this works
fully offline once models are downloaded, with no CORS or browser permission prompts.
Click **⚙ models** in the header, pick a Hugging Face id or press **📁 Browse…** to choose a
checkpoint folder with your OS's file dialog, and probe it live — no ONNX conversion, no config
files. (In a checkout, `uv run lenslapse server` serves your own `web/dist` build instead;
run `scripts/bundle_webapp.sh` after changing `web/` to refresh the packaged shell.)

Models too large for your laptop can run on a GPU machine instead: start `lenslapse server` there
(CUDA is picked up automatically; `--device-map` and `--dtype bfloat16` help with very large models)
and forward port 8017 over SSH. See
[On a remote GPU machine](https://lenslapse.iamtatsuki05.com/docs/advanced-usage.html#on-a-remote-gpu-machine).

## Why

- No public, hosted tool lets you interactively inspect a real LLM's internals *across training time* (Pythia ships 154 checkpoints, but existing views are loss curves and static galleries).
- No logit-lens tool of any kind runs fully client-side; hosted server-side demos rot when their backends die.
- LensLapse makes training time a first-class axis of token-level interpretability, and its zero-backend design means unlimited concurrent users at zero hosting cost — the demo cannot rot.

## Architecture

```
Pythia checkpoint (HF Hub, revision step{N})
   └─ src/lenslapse/export_checkpoints.py
        ├─ backbone.f16.onnx   input_ids → hidden states [L+1, T, H]   (pre-ln, uniform; via forward hooks)
        └─ lens.f16.onnx       hidden [N, H] → logits [N, V]           (final_layer_norm + unembedding)
   └─ src/lenslapse/precompute_lens.py → static JSON shards (top-10 per cell + exact target trajectories)

web/ (Vite, TypeScript)
   ├─ precomputed mode: fetch JSON shard → canvas grid + SVG trajectories (no model download)
   └─ live mode: onnxruntime-web (WebGPU→WASM fallback) + @huggingface/transformers tokenizer
```

Key property: `lens(hidden[-1]) == model logits` **exactly** (validated per checkpoint at export). Weights are stored fp16 and cast to fp32 at session load; dynamic int8 was rejected because its final-layer top-1 agreement with fp32 drops to 52% (per-tensor; 71% per-channel) at late checkpoints (see `src/lenslapse/fidelity_eval.py`).

## Advanced usage

See [Advanced usage](https://lenslapse.iamtatsuki05.com/docs/advanced-usage.html) (`docs/advanced-usage.md`) for: local development setup, converting
checkpoints & precomputing lens data, adding your own model (Hub or local), running the local
probe server for heavy models, scripting every feature from the CLI, probe reproducibility, and
benchmarking. The same guides plus a full API reference are rendered at
https://lenslapse.iamtatsuki05.com/docs/.

## Deploy (zero cost)

1. Upload the converted models to a public Hugging Face model repo and set `HF_DEFAULT` in `web/src/live.ts`.
2. `npm run build`, publish `web/dist/` to GitHub Pages (workflow in `.github/workflows/deploy-pages.yml`).
3. There is no step 3 — no server, no keys, no bills. See `docs/deployment.md`.

## Citation

If you use LensLapse, please cite our AACL-IJCNLP 2026 System Demonstrations paper:

```bibtex
@inproceedings{okada-etal-2026-lenslapse,
    title = "{L}ens{L}apse: In-Browser Logit Lens for Interactive Exploration of Language Model Training Dynamics",
    author = "Okada, Tatsuki  and
      Sakai, Yusuke  and
      Watanabe, Taro",
    editor = "Zhang, Ningyu  and
      Wijaya, Derry",
    booktitle = "Proceedings of the 15th International Joint Conference on Natural Language Processing and the 5th Conference of the {A}sia-Pacific Chapter of the {A}ssociation for {C}omputational {L}inguistics: System Demonstrations",
    month = nov,
    year = "2026",
    address = "Hengqin, China",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2026.aacl-demo.9/",
    pages = "66--73",
    ISBN = "979-8-89176-441-5"
}
```

## License

MIT. Pythia checkpoints are © EleutherAI, Apache-2.0; GPT-2 weights are © OpenAI, MIT (Modified);
MAP-Neo and BAAI Aquila checkpoints are Apache-2.0. **BLOOM checkpoints are © BigScience Workshop,
licensed under the BigScience RAIL License v1.0** — not a plain permissive license like the others
here; it attaches use-based behavioral restrictions to downstream recipients. **`opt-125m` (Meta's
OPT-175B License Agreement) is non-commercial-research-only — no commercial use is permitted at
all.** **`gemma3-270m` (Google's Gemma Terms of Use) permits commercial use but requires passing its
Prohibited Use Policy on to downstream recipients and remains subject to Google's unilateral right
to restrict or terminate use.** See `docs/model-card.md` for the full attribution and license text
for every model.
