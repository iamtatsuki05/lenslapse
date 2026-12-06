# Changelog

Notable changes to the `lenslapse` package, the web app, and the docs.
Versions follow the [PyPI releases](https://pypi.org/project/lenslapse/#history).

## [0.1.4] - 2026-12-06

- Clarified the README and documentation guides (`docs/index.md`, `docs/advanced-usage.md`, `docs/deployment.md`, and `docs/model-card.md`), removing figurative wording and organizing model specs, fidelity numbers, and license attributions into tables.
- Centered the README header and turned the top links into shields.io badges.
- Added a changelog, social preview image, and automated GitHub releases with transformers-style release notes on PyPI publish.

## [0.1.3] - 2026-11-28

- The live demo, project page, and docs moved to https://lenslapse.iamtatsuki05.com/, with canonical URLs, OGP, JSON-LD, robots.txt, and sitemap.xml. The old GitHub Pages URL redirects there.
- The web client's `/probe` request timeout went from 60 s to an hour. A checkpoint's first probe downloads its weights inside the request, and on a slow network that aborted the whole sweep.
- New guide: probing models on a remote GPU machine over SSH.
- The README, project page, docs, and PyPI metadata now all link the paper, PyPI, docs, and live demo. README images and links are absolute so they render on PyPI.
- The web app bundled in the wheel is rebuilt against the new domain.
- The AACL-IJCNLP 2026 System Demonstrations paper is announced in the README and project page.

## [0.1.2] - 2026-07-16

- New documentation site with guides and a full API reference, served at `/docs/`.
- Duplicated logic in the Python pipeline, web app, and CI now has a single source. Live and precomputed trajectories share one serialization, so they can no longer drift.
- `lenslapse.__version__` matches `pyproject.toml` again, and a test keeps them in sync.
- CI installs CPU-only torch on Linux runners.

## [0.1.1] - 2026-07-16

- Fixed: a live probe could render a stale grid, the trajectory chart produced NaN on a live sweep's first render, and several async errors went unhandled.
- Fixed: the server's `/tokenize` cache was not thread-safe, and route segments were not validated.
- `/probe` and precompute build grids about 1.8× faster with identical output. The browser render loop also does less work per frame.
- The Pages deploy and PyPI publish now wait for the test suites to pass.

## [0.1.0] - 2026-07-16

First release on PyPI.

- In-browser logit lens over training checkpoints: precomputed grids for curated prompts, and live probing in the browser (WebGPU, WASM fallback) or on a local probe server.
- Eleven models: Pythia 14M/70M/160M, GPT-2, MAP-Neo, BAAI Aquila, BLOOM, SmolLM2, Qwen3, OPT, and Gemma 3.
- Playback, compare mode, checkpoint-diff view, log-probability coloring, token tracking, and PNG/PDF figure export.
- `lenslapse server` serves the web app and the probe API on one local port. The CLI also covers `probe`, `trace`, and `models`.

[0.1.4]: https://github.com/iamtatsuki05/lenslapse/compare/v0.1.3...v0.1.4
[0.1.3]: https://github.com/iamtatsuki05/lenslapse/compare/v0.1.2...v0.1.3
[0.1.2]: https://github.com/iamtatsuki05/lenslapse/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/iamtatsuki05/lenslapse/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/iamtatsuki05/lenslapse/releases/tag/v0.1.0
