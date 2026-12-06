# Zero-cost deployment

The live LensLapse site is a static bundle on GitHub Pages that loads ONNX model weights from the Hugging Face Hub. Nothing runs server-side, so hosting is free, permanent, and scales with each visitor's device.

## 1. Upload converted checkpoints to Hugging Face Hub

Install the Hugging Face CLI, log in, and upload the converted model directory to a public model repository.

```bash
pip install huggingface_hub
hf auth login
hf upload-large-folder <user>/lenslapse-onnx --repo-type model /path/to/lenslapse-models-multi
```

Keep these repository requirements in mind.

- Use a public **model** repository. Public repositories have free storage and CORS-enabled `resolve/` URLs, and the uploaded ONNX files are converted model weights.
- Organize the repository with one directory per model ID, containing `<model-id>/manifest.json`, `<model-id>/step{N}/backbone.f16.onnx`, and `<model-id>/step{N}/lens.f16.onnx`. Each model ID must match an entry in `web/public/data/models.json` (for example, `pythia-14m`, `pythia-70m`, `pythia-160m`, `gpt2`, `mapneo-250m`, `aquila-135m`, and `bloom-560m`).
- Upload `docs/model-card.md` as the repository `README.md`, and re-upload it whenever `docs/model-card.md` changes because the file in this Git checkout does not sync automatically.

```bash
hf upload iamtatsuki05/lenslapse-onnx docs/model-card.md README.md
```

## 2. Point the app at the repository

Edit `HF_DEFAULT` in `web/src/live.ts` so it points to your Hugging Face repository.

```ts
const HF_DEFAULT = 'https://huggingface.co/<user>/lenslapse-onnx/resolve/main/'
```

At runtime, the app resolves model weights in three steps. It checks the `?models=` URL parameter first, then a same-origin `models/` path, and finally `HF_DEFAULT`. If none of these sources is reachable, the app falls back to precomputed-only mode and displays a status badge without crashing.

## 3. Publish the site on GitHub Pages

1. Push this repository to a public GitHub repository (for example, `lenslapse`).
2. Open **Settings > Pages** in your GitHub repository and set the build source to **GitHub Actions**.
3. Push to `main`. The included `.github/workflows/deploy-pages.yml` workflow builds `web/` and deploys `web/dist` automatically.

When measured with seven shipped models, the built site was ~160 MB, well under the 1 GB GitHub Pages limit. That measurement breaks down into two ONNX Runtime WASM binaries (~44 MB), precomputed shards (~58 MB), tokenizer files (~28 MB), and app assets (~46 MB). Model weights stay on Hugging Face and are excluded from the Pages bundle. The bundle includes the small per-model tokenizer directories needed locally for live probing and the free-text tokenizer feature.

## Verification checklist after deploy

- [ ] The page loads and renders the lens grid for the default prompt using precomputed data, with no weight download.
- [ ] Scrubbing the checkpoint slider updates the lens grid, and slider ticks display diamond markers that indicate live-probing support.
- [ ] The model picker switches between all eleven shipped models. These cover Pythia 14M, 70M, and 160M, GPT-2, the multilingual MAP-Neo-250M, Aquila-135M, and BLOOM-560M suites, and the four architecture-coverage examples SmolLM2-135M, Qwen3-0.6B, OPT-125M, and Gemma-3-270M. Step counts and grid depth update for each model, and every checkpoint for every model shows a live-probing diamond marker.
- [ ] Clicking a grid cell pins it and draws its trajectories. The permalink button reproduces the exact view, including the selected model.
- [ ] Running a live probe on a free-text prompt downloads one checkpoint (~29 MB for Pythia 14M, ~142 MB for Pythia 70M, ~326 MB for Pythia 160M, ~327 MB for GPT-2, once per checkpoint) and completes, with the status badge showing WebGPU or WASM.
- [ ] Without a probe server connected, free-text live probing works for nine of the eleven models. MAP-Neo and Aquila fall back to "precomputed mode only" because their tokenizers use custom Python code with no browser-compatible `tokenizer.json` (see the Reproduce section in `docs/model-card.md`). Connect a probe server to run free-text live probes on those two models.
- [ ] Appending `?ep=wasm` to the URL forces the WASM execution path for browsers without WebGPU.
- [ ] The browser DevTools Network tab shows requests only to the site origin and `huggingface.co` or its CDN.
