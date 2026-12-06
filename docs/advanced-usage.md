# Advanced usage

This guide covers local development, checkpoint conversion, adding custom models, running the local probe server for large models, CLI scripting, probe reproducibility, benchmarking, building the docs, and publishing to PyPI. See the [main README](https://github.com/iamtatsuki05/lenslapse#readme) for the quick start.

## Develop

Run the web app from the `web` directory. `LENSLAPSE_MODELS_DIR` is optional because precomputed mode works without local converted models.

```bash
cd web
npm install
LENSLAPSE_MODELS_DIR=/path/to/converted/models npm run dev
npm run typecheck && npm run test   # TypeScript + Vitest
```

Run the Python pipeline and probe server from the repository root using [uv](https://docs.astral.sh/uv/).

```bash
uv sync        # Creates .venv from uv.lock, including dev tools
uv run tox     # Runs pytest (-n auto), ruff, and mypy
```

Both suites run in CI (`.github/workflows/ci.yml`) on every push.

## Convert checkpoints & precompute

Run `uv sync` first (see Develop), then run these commands per model ID in `web/public/data/models.json`.

The default `--steps` list uses a 20-step set for live mode. The shipped 14m and 70m precomputed datasets use a denser 38-step list. Pass all 38 steps explicitly to reproduce the shipped shards, or the command will overwrite them with the coarser 20-step grid.

```bash
uv run python -m lenslapse.export_checkpoints --model EleutherAI/pythia-70m --out /path/to/models/pythia-70m
uv run python -m lenslapse.precompute_lens --model EleutherAI/pythia-70m \
  --steps 0,1,2,4,8,16,32,64,128,256,512,1000,2000,3000,4000,6000,8000,12000,16000,20000,24000,28000,32000,36000,40000,48000,56000,64000,72000,80000,88000,96000,104000,112000,120000,128000,136000,143000 \
  --out web/public/data/pythia-70m
uv run python -m lenslapse.fidelity_eval --out /tmp/fidelity_report.json   # Weight-format fidelity table
uv run python -m lenslapse.check_arch_parity --model gpt2                  # Lens-identity check on any HF decoder
```

## Add your own model (Hub or local)

Run `add-model` against a Hugging Face checkpoint suite (`step{N}` revisions), a single Hugging Face model, or a local Hugging Face Trainer output directory.

```bash
uv run lenslapse add-model --model EleutherAI/pythia-31m --id pythia-31m --label "Pythia 31M" --steps 0,512,8000,143000 --models-root /path/to/models
uv run lenslapse add-model --model gpt2 --id gpt2 --label "GPT-2 124M" --final-only --models-root /path/to/models
uv run lenslapse add-model --model /path/to/trainer_output --id my-run --label "My run" --models-root /path/to/models
```

Some repositories use non-standard layouts. Pass `--subfolder-map` when a repository stores each checkpoint in a Hub subfolder inside a single revision, as MAP-Neo and BAAI Aquila do. Pass `--revision-template` for custom revision names such as BLOOM's `global_step{N}`, and `--tokenizer-ref` when the tokenizer lives at a different ref than the weights.

```bash
uv run lenslapse add-model --model m-a-p/neo_scalinglaw_250M --id mapneo-250m --label "MAP-Neo 250M" \
  --subfolder-map "16780:hf_ckpt/16.78B,33550:hf_ckpt/33.55B" --models-root /path/to/models
uv run lenslapse add-model --model bigscience/bloom-560m-intermediate --id bloom-560m --label "BLOOM 560M" \
  --steps 1000,10000,100000 --revision-template "global_step{}" --tokenizer-ref bigscience/bloom-560m \
  --models-root /path/to/models
```

A single `add-model` run exports the ONNX pairs (checked against PyTorch for output parity), precomputes the lens shards, installs the tokenizer, and registers the model in `models.json`. Adding a model updates only data files.

Architecture resolution works generically across GPT-NeoX, GPT-2, Llama-style RMSNorm, Mistral-style RMSNorm, and Gemma-style plus-one-weight RMSNorm. If a model nests its decoder layers deeper in the module attribute tree than the generic resolver expects (such as OPT), register an explicit override for its `config.model_type` with `register_architecture(model_type, base_path, ...)` in `src/lenslapse/arch.py`. That override replaces the generic resolver completely for that architecture. Because it never blends with or falls back to the heuristic, a wrong override fails loudly at load time so a broken lens cannot slip through.

## Heavy models: the local probe server

For models too large to download into a browser, run the optional probe server. It ships with the package, so install it with `pip` (see the Quick start) or `uv sync` in a local checkout.

```bash
lenslapse server --extra my-big-model=meta-llama/Llama-3.2-1B:final   # Or: uv run lenslapse server
```

A locally served app (`npm run dev` or `npm run preview`) detects the server on default port `8017` automatically. When you probe any suite step, the status badge switches to `"live · server"`.

From any other origin, such as the public GitHub Pages deployment, append `?probe=http://localhost:8017` to the URL once. The app saves that setting across visits so later sessions need no query parameter. Append `?probe=off` to clear it. On an HTTPS deployment, your browser may prompt for local network permission on the first connection.

When a probe server is connected, a **⚙ models** button appears in the header. Use it to register a Hub model (a single checkpoint or a `step{N}` suite) or a local checkpoint folder. Click **📁 Browse…** to open the server machine's native folder picker, skipping ONNX export and CLI commands. Registered models appear in the picker labeled `"(server)"`, run in live-only mode without precomputed prompts, and persist across restarts (`server/registry.json` in a checkout, or `~/.lenslapse/` for pip installs). The management API (`GET/POST/DELETE /models`, `/pick-folder`) has no authentication by design, so keep the server bound to `localhost`.

Each registered model also has a **convert to ONNX** button. Clicking it runs the full onboarding pipeline (`add_model.py`) in the background on the server machine, taking roughly one minute per sub-200M checkpoint. When the job finishes, the model lands in `web/public` and `models.json` like a shipped model. An app served from source (`npm run dev` with `LENSLAPSE_MODELS_DIR=server/exported-models`) picks it up on reload and runs it **in-browser**. For a deployed site, upload the ONNX pairs from `server/exported-models/<id>/` to your model host and rebuild.

The server runs standard `transformers` on CUDA, MPS, or CPU. Pass `--device-map` to shard large models across devices with `accelerate`. Computing a logit lens requires the hidden state after every layer from a single forward pass over the prompt tokens (batch size 1, with no token-by-token generation loop). Serving engines built for autoregressive text generation do not expose intermediate layer states natively or speed up this workload.

The server reuses the exact hooked-forward and lens code that generates the precomputed shards and computes in `fp32` by default, so its outputs match the precomputed data (verified `56/56` top-1 agreement on Pythia-70M). Half-precision compute changes predictions. An `fp16` forward pass flips `5/56` late-checkpoint top-1 predictions, so `--dtype float16` and `--dtype bfloat16` (which halve memory usage for heavy models) require explicit opt-in. The probe cache keys entries by dtype, so results computed at different dtypes never replay for one another.

### On a remote GPU machine

To probe a model that only fits on a lab GPU server or cluster node, run the server there and forward its port over SSH. The server stays bound to `127.0.0.1`, keeping the unauthenticated management API off the network.

```bash
# On the GPU machine (inside an allocated job on a Slurm cluster)
pip install lenslapse
lenslapse server --dtype bfloat16 --device-map --extra my-big-model=<hf-model-id>:final

# On your laptop, forward local port 8017 to port 8017 on the GPU machine
ssh -N -L 8017:localhost:8017 <gpu-host>
```

Open `http://localhost:8017/` to use the bundled app pre-connected to the server, or open `https://lenslapse.iamtatsuki05.com/?probe=http://localhost:8017` to use the deployed app.

If the server runs on a compute node behind a login node, forward through the login node with `ssh -N -L 8017:<compute-node>:8017 <login-node>`. Start the server with `--host <compute-node-address>` so the login node can reach it. Anyone on that internal network can then reach the unauthenticated management API.

## Script it: the CLI mirrors the UI

Every interactive feature runs headless from the terminal. `probe --json` prints the exact JSON payload the web app receives, and `trace --json` prints a step-by-step trajectory bundle.

```bash
lenslapse models add --ref /path/to/trainer_output --id my-run    # Mirrors the "⚙ models" dialog
lenslapse probe --model my-run --text "The capital of France is"  # Mirrors the "Live probe" button
lenslapse trace --model my-run --text "The capital of France is"  # Mirrors "▶ trace across training"
lenslapse models convert my-run                                   # Mirrors the "convert to ONNX" button
```

When a `lenslapse server` is reachable (default port `8017`), CLI commands talk to it and share its registry, loaded weights, and probe cache. Otherwise, the CLI runs the same code in-process against the same default on-disk state. Pass `--local` to force in-process execution. Both modes write to the shared probe cache, so a trajectory traced in the terminal replays immediately in the browser, and a browser probe replays in the terminal.

`probe` prints the token IDs you can pass back to `--targets`. `trace` locks its tracked tokens from the final checkpoint, matching the UI and the precomputed shards.

While a server is running, run `models add` and `models remove` through the server (the default) and avoid `--local`. Both processes rewrite the same registry file on every change, so whichever finishes writing last overwrites the other process's edits.

## Reproducibility of probes

Every live probe result is cached in the browser (IndexedDB) and on the probe server (`server/probe-cache/*.json`), keyed by model ref, revision, and prompt. Identical requests replay the stored result byte-for-byte, so a shared permalink shows the same numbers across sessions, backends, and model-host outages.

The cache keys on the model *reference* and ignores the underlying weight contents. If you re-export a model under the same ID or retrain a local run in place, cached probes become stale. Open the app with `?fresh` to bypass the cache and recompute (overwriting the saved entry), and clear `server/probe-cache/` after retraining.

## Benchmark

Run the Playwright benchmark suite from the `web` directory.

```bash
cd web
npx playwright install chromium firefox webkit
LENSLAPSE_MODELS_DIR=/path/to/models npm run preview -- --port 5199 &
node bench/bench.mjs --base http://localhost:5199 --out bench.json
```

The benchmark measures checkpoint load time and probe latency across browser engines (Chromium, Firefox, WebKit), execution providers (WebGPU, WASM), emulated CPU throttling, model sizes, and prompt lengths.

## Building the docs

The documentation site combines these guides with a Sphinx-autodoc API reference and is deployed at <https://lenslapse.iamtatsuki05.com/docs/>. Build it locally with the build script.

```bash
sh scripts/build_docs.sh   # Regenerates docs/api/ from src/lenslapse and renders docs/_build/html
```

`sphinx-apidoc` regenerates the API stubs from source on every build. Both `docs/api/` and `docs/_build/` are gitignored. The build treats warnings as errors, so any docstring that fails to render breaks the build. GitHub Pages deployment copies the built HTML under `/docs/` on the site (`.github/workflows/deploy-pages.yml`).

## Publishing to PyPI

The package is published at <https://pypi.org/project/lenslapse/>.

`.github/workflows/publish-pypi.yml` runs the test suite on every push to `main`. If `[project].version` in `pyproject.toml` names a version absent from PyPI, the workflow builds and uploads the package via [PyPI Trusted Publishing](https://docs.pypi.org/trusted-publishers/) (OIDC, requiring no API token or GitHub secret). Bump the version before merging to cut a release. Merges without a version bump run the tests and skip the upload step.

The same workflow run tags the merged commit `v<version>` and creates a [GitHub release](https://github.com/iamtatsuki05/lenslapse/releases). `scripts/release_notes.py` formats the release notes in the style of `huggingface/transformers`. It includes the `## [<version>]` section from `CHANGELOG.md`, every PR merged since the previous tag as `"Title (#N) by @author"` (grouped by the `enhancement`, `bug`, `documentation`, and `dependencies` labels), a "Community contributions" section crediting contributors outside the maintainers, and the compare link.

Add the `CHANGELOG.md` section in the same PR that bumps the version. If that section is missing, the workflow fails before uploading anything. Versions must use plain `X.Y.Z` format with no `rc` or `.post` suffixes. PRs merging `develop` into `main` are omitted because the PRs they bring in are listed individually.

Before the workflow's first non-skipped run, complete a one-time setup on PyPI. Open [your account's publishing settings](https://pypi.org/manage/account/publishing/) and add a **pending publisher** for a new project named `lenslapse` with these fields:

- Owner: `iamtatsuki05`
- Repository name: `lenslapse`
- Workflow name: `publish-pypi.yml`
- Environment name: `pypi`

This claims the PyPI project name and authorizes this exact repository, workflow, and environment to publish to it. The first successful run creates the project on PyPI under your account.
