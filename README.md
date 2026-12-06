<h1 align="center">LensLapse ⧖</h1>

<p align="center">
  <b>An in-browser logit-lens viewer across language model training checkpoints. Scrub through training steps for 11 shipped models, including Pythia, BLOOM, MAP-Neo, and Aquila, and inspect how each layer's next-token predictions change with zero backend.</b>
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
  <img alt="The LensLapse interface showing the logit-lens grid, training-step slider, and trajectory panel for &quot;The capital of Japan is the city of,&quot; at step 8,000. &quot;Tokyo&quot; moves in and out of the top-1 prediction as training progresses." src="https://raw.githubusercontent.com/iamtatsuki05/lenslapse/main/docs/assets/readme-hero.png">
</p>

<p align="center">
  Works in any modern browser (WebGPU when available, WASM otherwise) · <code>pip install lenslapse</code> · <a href="#citation">Citation</a>
</p>

<p align="center">
  <img alt="Clicking play moves the training-step slider automatically. The logit-lens grid shifts from early uniform predictions to &quot;Tokyo&quot; across layers." src="https://raw.githubusercontent.com/iamtatsuki05/lenslapse/main/docs/assets/readme-playback.gif">
</p>

The logit lens projects each transformer layer's hidden state onto the output vocabulary, so you can see what a model predicts at every layer before the final output.

## Eleven shipped models with one generic export recipe

| Model | Params | Checkpoints | Languages |
|---|---|---|---|
| Pythia 14M / 70M / 160M | 14M-160M | 38 training steps (14M/70M) or 20 (160M) for curated prompts; 20 each for live probing | English |
| GPT-2 | 124M | final checkpoint | English |
| MAP-Neo | 250M | 8 training steps (Hub subfolders) | Chinese/English |
| BAAI Aquila | 135M | 6 training steps (Hub subfolders) | Chinese/English |
| BLOOM | 560M | 8 training steps (`global_step{N}` revisions) | Multilingual (46 languages) |
| SmolLM2 | 135M | final checkpoint | English |
| Qwen3 | 0.6B | final checkpoint | Multilingual |
| OPT | 125M | final checkpoint | English |
| Gemma 3 | 270M | final checkpoint | Multilingual |

You can switch models from the header. Each model is labeled with its documented language support ("Multilingual", "Chinese/English", or untagged for English-only) and shows only the curated prompts in languages it supports.

One architecture-generic export recipe covers all of these models. GPT-NeoX, GPT-2, Llama-style RMSNorm, Mistral-style RMSNorm, and Gemma-style plus-one-weight RMSNorm models all pass the numerical parity check against the original PyTorch outputs (see `src/lenslapse/check_arch_parity.py`). If a new model layout does not match the generic resolver heuristic, register a one-line override with `register_architecture()` in `src/lenslapse/arch.py` without editing the resolver itself.

Three shipped models carry non-Apache-2.0/MIT licenses (`bloom-560m`, `opt-125m`, and `gemma3-270m`). Read `docs/model-card.md` before redistributing or deploying them.

## Highlights

- **One-click figure export.** Download the current view (logit-lens grid, token trajectory, and metadata) as a publication-ready PNG (3× pixel density) or PDF.
- **Instant curated prompts.** Built-in example prompts load from static JSON files containing precomputed fp32 logit-lens grids across training checkpoints.
- **Live free-text probing.** Enter any prompt and run it in your browser or on a connected probe server. One click probes every checkpoint automatically, so the same `▶` play button that animates curated prompts works on any text you type. When you compare two models and one lacks precomputed data for the prompt, LensLapse runs a live probe automatically. Your prompt stays on your device unless you connect a probe server.
- **Custom tokenizer note.** MAP-Neo and Aquila rely on custom Python tokenizer code without a browser-compatible fast tokenizer. Live free-text probing for those two models requires a connected probe server, while their curated prompts work in the browser.

## Quick start for your own models

You do not need a git checkout to probe your own models. Install the package and start the local server.

```bash
pip install lenslapse
lenslapse server        # serves the web app and the probe API on one local port, then opens it
```

The server runs on `http://localhost:8017/`. Because the web UI is bundled in the package, it works offline once your models are downloaded, with no CORS issues or browser permission prompts. Click **⚙ models** in the header, enter a Hugging Face model ID, or click **📁 Browse…** to choose a local checkpoint folder with your OS file dialog. LensLapse probes the model live with no ONNX conversion and no config files.

In a git checkout, `uv run lenslapse server` serves your local `web/dist` build instead. Run `scripts/bundle_webapp.sh` after changing `web/` to refresh the packaged UI.

For models too large for your laptop, run `lenslapse server` on a GPU machine and forward port 8017 over SSH. The server detects CUDA automatically, and `--device-map` and `--dtype bfloat16` help with large models. See [On a remote GPU machine](https://lenslapse.iamtatsuki05.com/docs/advanced-usage.html#on-a-remote-gpu-machine).

## Why LensLapse

- No public hosted tool lets you interactively inspect a language model's internal layer predictions across training steps. Pythia publishes 154 checkpoints, yet existing views are limited to loss curves and static galleries.
- Existing logit-lens tools depend on a backend server, so public demos stop working once hosting ends.
- LensLapse tracks token-level predictions across training steps directly in the browser. Because it needs no backend, it supports unlimited concurrent users at zero hosting cost and stays available as a static site.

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

At export time, LensLapse verifies for every checkpoint that `lens(hidden[-1]) == model logits` **exactly**. Weights are stored in fp16 and cast to fp32 when a session loads. Dynamic int8 quantization was rejected because final-layer top-1 agreement with fp32 drops to 52% (per-tensor) and 71% (per-channel) at late checkpoints (see `src/lenslapse/fidelity_eval.py`).

## Advanced usage

See [Advanced usage](https://lenslapse.iamtatsuki05.com/docs/advanced-usage.html) (`docs/advanced-usage.md`) for local development setup, converting checkpoints and precomputing lens data, adding your own Hub or local model, running the local probe server for heavy models, scripting every feature from the CLI, probe reproducibility, and benchmarking. The same guides and a full API reference are published at https://lenslapse.iamtatsuki05.com/docs/.

## Deploy at zero cost

1. Upload the converted models to a public Hugging Face model repository and set `HF_DEFAULT` in `web/src/live.ts`.
2. Run `npm run build` and publish `web/dist/` to GitHub Pages using `.github/workflows/deploy-pages.yml`.

No backend server, API keys, or hosting fees are required. See `docs/deployment.md`.

## Citation

If you use LensLapse, cite our AACL-IJCNLP 2026 System Demonstrations paper.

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

The codebase is licensed under MIT. Pythia checkpoints are © EleutherAI (Apache-2.0). GPT-2 weights are © OpenAI (MIT, Modified). MAP-Neo and BAAI Aquila checkpoints are Apache-2.0.

Three shipped models carry additional license restrictions.

- **BLOOM (`bloom-560m`)** is © BigScience Workshop under the **BigScience RAIL License v1.0**, which attaches use-based behavioral restrictions to downstream recipients.
- **`opt-125m`** uses **Meta's OPT-175B License Agreement**, which restricts use to non-commercial research and prohibits commercial use.
- **`gemma3-270m`** uses **Google's Gemma Terms of Use**, which permits commercial use, requires passing its Prohibited Use Policy on to downstream recipients, and remains subject to Google's unilateral right to restrict or terminate use.

See `docs/model-card.md` for full attribution and license text for every model.
