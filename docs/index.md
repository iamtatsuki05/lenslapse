# LensLapse

LensLapse is an in-browser logit-lens viewer across language model training checkpoints. The logit lens projects each transformer layer's hidden state onto the output vocabulary, so you can inspect next-token predictions at every layer. Scrub a slider across public checkpoints for 11 shipped models (including Pythia, BLOOM, MAP-Neo, and Aquila) to see how per-layer, per-position predictions shift from token frequency bias to factual and syntactic knowledge. To probe your own models, install the package with `pip install lenslapse` and run the local probe server.

- **Paper** (AACL-IJCNLP 2026 System Demonstrations): <https://aclanthology.org/2026.aacl-demo.9/>
- **Live demo**: <https://lenslapse.iamtatsuki05.com/>
- **Project page**: <https://lenslapse.iamtatsuki05.com/about/>
- **Source**: <https://github.com/iamtatsuki05/lenslapse>
- **PyPI**: <https://pypi.org/project/lenslapse/>
- **Converted checkpoints (HF)**: <https://huggingface.co/iamtatsuki05/lenslapse-onnx>
- **Demo video**: <https://www.youtube.com/watch?v=OBnvG9Ru3j8>

```{toctree}
:maxdepth: 2
:caption: Guides

advanced-usage
deployment
model-card
```

```{toctree}
:maxdepth: 2
:caption: API reference

api/modules
```
