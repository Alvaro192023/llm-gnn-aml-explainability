# LLM-Enhanced GNNs for Explainable Financial Fraud Detection

[![CI](https://github.com/Alvaro192023/llm-gnn-aml-explainability/actions/workflows/ci.yml/badge.svg)](https://github.com/Alvaro192023/llm-gnn-aml-explainability/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.21230449-1a5490.svg)](https://doi.org/10.5281/zenodo.21230449)

Reproducibility package for the paper *"LLM-Enhanced Graph Neural Networks for Explainable Financial Fraud Detection: Generating Auditable Suspicious Activity Reports"* (Villanueva Kobayashi, 2026; under review).

A pipeline that (i) detects money-laundering transactions with a scalable propagation GNN, (ii) extracts model-faithful evidence with exact neighbor contributions, (iii) generates regulatory Suspicious Activity Report (SAR) narratives under an evidence contract, and (iv) evaluates the explanations on two axes — faithfulness (deletion fidelity) and plausibility (typology recovery) — plus SAR factuality.

> **Correction (December 2026).** Earlier versions of this README reported that the evidence contract cuts SAR hallucinations 21× (32× in the released corpus). That figure came from a false-positive path in the factuality verifier: correct seven-digit transaction identifiers written without citation brackets were counted as unsupported accounts. With the corrected verifier (v2, a one-line change) the reduction in verifier flags is about **5×**, and the contract's main measurable effect is **traceability**. Most narratives are also truncated by the generation budget. Details, corrected statistics and the re-scoring code are in [`corpus/README_corpus.md`](corpus/README_corpus.md). The detection and explanation results below do not depend on the verifier and are unchanged.

## Headline results

- **Detection (IBM AML HI-Small):** propagation GNN 0.536 PR-AUC vs 0.125 best tabular baseline (**4.3×**) under a strictly temporal, leakage-controlled protocol. An end-to-end GINe under the same protocol reaches 0.229 ± 0.025 (2.3× below propagation): pre-propagation edge-feature aggregation, not learned message passing, is the decisive ingredient.
- **Explanation faithfulness:** deleting selected evidence drops the detector's margin 4.66 logits vs 0.10 for random controls (57/62 cases, p = 3.1×10⁻¹¹).
- **Explanation plausibility:** 46% typology-transaction recall (64% of the reachability ceiling); artifact-sensitive baselines reported.
- **SAR factuality (corrected):** under the six-rule evidence contract, narratives contain 20.6 citations each, all valid, against none without the contract; verifier flags fall about **5×** (0.15 vs 0.77 per narrative; 90% vs 52% of narratives with no flag). No narrative contains a fabricated account identifier.

## Datasets (not redistributed)

Download from Kaggle under their terms and place under `data/`:
- **Elliptic** — `ellipticco/elliptic-data-set`
- **IBM AML (AMLworld) HI-Small** — `ealtman2019/ibm-transactions-for-anti-money-laundering-aml` (files `HI-Small_Trans.csv`, `HI-Small_Patterns.txt`)

Cite Weber et al. (2019) and Altman et al. (2023) respectively.

## Pipeline (order of execution)

```
codigo/verificar_datasets.py                                  # sanity-check the raw datasets
codigo/eda_elliptic.py --parte ...                            # EDA + frozen temporal split
codigo/eda_ibm.py --parte ...
codigo/construir_grafo_elliptic.py                            # build graph tensors -> data/procesado/
codigo/construir_grafo_ibm.py --parte cargar|grafo|patrones|nodos
codigo/baselines_elliptic.py --modelo lr|rf|xgb --variante af|lf
codigo/baselines_ibm.py --modelo construir|lr|rf|xgb
codigo/gnn_prop_elliptic.py --cabeza xgb|mlp --variante af|lf   # CPU detector
codigo/gnn_prop_ibm.py --enriquecido                          # CPU detector (v2)
codigo/gnn_elliptic.py / gnn_ibm.py                           # end-to-end PyG (GPU, Colab)
codigo/extraer_evidencia.py --auto                            # XAI -> evidence JSON
codigo/generar_sar.py --backend anthropic --modelo ...        # contracted SAR
codigo/correr_h3.py                                           # H3 batch + verifier (v1)
codigo/rescore_h3_v2.py --corpus ... --evidencias ...         # re-score with the corrected verifier (v2)
codigo/truncamiento.py corpus/h3_corpus_sars.jsonl            # documented truncation criterion
codigo/evaluar_explicabilidad.py --parte recall|fidelidad     # H2
```

Global seed 42. All decisions are logged in the project decision log (see paper Sec. 3.7). Deterministic factuality verification: `generar_sar.verificar_factualidad` (v1, as used at generation time); the corrected v2 lives in `codigo/rescore_h3_v2.py`.

## SAR corpus (open data)

`corpus/h3_corpus_sars.jsonl` — the full 248-narrative SAR corpus (62 cases × 4 model/condition arms) with the per-narrative verifier output stored at generation time (v1). Regenerated 2026-07-05 under the paper's pinned configuration after the original ephemeral-runtime corpus was lost (decision log D022/D023). The file is unchanged by the correction.

- `evidencias/` — the 63 frozen evidence sets the narratives were generated from, needed to re-score the corpus.
- `corpus/rescore_v2/` — per-condition, per-narrative and per-flag re-scoring under v1 and v2, the manual classification of every flag that remains under v2, and per-narrative truncation labels.

See `corpus/README_corpus.md` for the schema, corrected statistics and SHA-256.

## Reproducibility notes

- Detector experiments (propagation family) run on CPU; end-to-end GINe/GCN replication runs on a single T4 GPU (Colab).
- SAR generation uses pinned LLM API versions; `temperature` is intentionally omitted (deprecated in the Claude 5 family). The generation budget (`max_tokens = 2500`) is shared with the models' internal reasoning, so most narratives are truncated; a regeneration with an adequate output budget is planned.
- `artefactos_ligeros/` holds small derived tables (metrics, encoders, pattern index) for inspection without rerunning; large tensors and datasets are excluded (see `.gitignore`).

## Citation

```bibtex
@misc{villanuevakobayashi2026llmgnn,
  author    = {Villanueva Kobayashi, {\'A}lvaro Fabricio},
  title     = {LLM-Enhanced Graph Neural Networks for Explainable Financial Fraud Detection: Generating Auditable Suspicious Activity Reports},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.21230449},
  note      = {Preprint}
}
```

## License

Code released under the MIT License (see `LICENSE`). Datasets remain under their original Kaggle terms and are not included here.
