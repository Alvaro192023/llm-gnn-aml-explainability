# SAR Narrative Corpus (H3)

`h3_corpus_sars.jsonl` — full corpus of LLM-generated Suspicious Activity Report (SAR) narratives underlying Section 4.5 of the paper, with the per-narrative deterministic verification stored at generation time.

> **Correction (December 2026).** The factuality verifier used to score this corpus counted correct transaction identifiers written without citation brackets as unsupported accounts. The statistics below give the original verifier (v1) and the corrected verifier (v2) side by side. Previous versions of this README claimed that the evidence contract reduces hallucinations 32×. With v2 the reduction in verifier flags is about 5×, and the contract's main measurable effect is traceability. Every flag that remains under v2 was classified by hand, and truncation is now measured with a documented criterion. See the [correction note](#correction-note) below.

## Provenance and regeneration note (decision log D022/D023)

The corpus originally scored for the paper was generated on an ephemeral Colab runtime and lost before download. Following the pinned-configuration protocol (decision D022), this published corpus was **regenerated on 2026-07-05** under the exact frozen configuration reported in the paper:

- the same 63 frozen evidence JSONs (published in `evidencias/`);
- the same three prompt conditions;
- the same models;
- `max_tokens=2500`;
- no `temperature` parameter (deprecated for the Claude 5 family);
- the same runner (`codigo/correr_h3.py`, 62 cases, 4 threads).

It is therefore a fresh sample from the same pinned generating process — not the byte-identical corpus behind the paper's original Table 5. The `max_tokens` budget turned out to be shared with the models' internal reasoning, and most narratives are truncated (see the correction note).

## Schema (one JSON object per line)

| field | meaning |
|---|---|
| `caso` | focal transaction id (`tx_...`) |
| `condicion` | prompt condition: `grounded` (evidence contract), `raw` (same evidence, no contract), `score_only` (alert score only) |
| `modelo` | `claude-sonnet-5` or `claude-haiku-4-5` |
| `ok` | generation succeeded |
| `verificacion` | deterministic claim-level verifier output at generation time (incl. `alucinaciones_detectadas`). **This is the original verifier (v1)**; corrected (v2) scores are in `rescore_v2/` and are produced by `codigo/rescore_h3_v2.py` |
| `rubrica` | six-section regulatory completeness check. **Not interpretable**: most narratives are truncated before their final sections |
| `segundos` | generation latency |
| `sar` | the narrative text |

## Verifier statistics: original (v1) vs corrected (v2)

| model | condition | n | flags/SAR v1 | of which: real tx IDs counted as accounts | flags/SAR v2 | % clean v1 → v2 | citations/SAR (valid) |
|---|---|---|---|---|---|---|---|
| claude-sonnet-5 | grounded | 62 | 0.27 | 0.13 | **0.15** | 87% → **90%** | 20.6 (100%) |
| claude-sonnet-5 | raw | 62 | 8.65 | 7.87 | **0.77** | 0% → **52%** | 0 |
| claude-sonnet-5 | score_only | 62 | 1.29 | 0.81 | **0.48** | 19% → **65%** | 0 |
| claude-haiku-4-5 | grounded | 62 | 3.45 | 3.08 | **0.37** | 47% → **71%** | 25.6 (99.9%) |

"Flags" are what the corpus field calls `alucinaciones_detectadas`: invalid citations, amounts not found in the evidence, and account/bank identifiers not found in the evidence. A flag is not necessarily a hallucination. "Clean" means zero flags. The recomputed v1 equals the stored `verificacion` for all 248 narratives.

**What this means:**

- With the corrected verifier, the evidence contract reduces flags **about 5×** for claude-sonnet-5: 0.15 vs 0.77 per narrative, and 90% vs 52% of narratives with no flag.
- Grounded is the only condition in which narratives cite their evidence: 20.6 citations per narrative for claude-sonnet-5, all valid. Raw and score-only narratives contain none.
- Under the same contract, claude-haiku-4-5 has about 2.5× more flags than claude-sonnet-5 (0.37 vs 0.15).
- No narrative in the corpus contains a fabricated account identifier.

The paper's original corpus (21×) was lost and cannot be re-scored. Its raw-condition value (8.50) is almost identical to this corpus's v1 value (8.65), so it very probably carries the same artefact.

## Correction note

**What was wrong.** The verifier (`verificar_factualidad` in `codigo/generar_sar.py`) extracts account-like tokens with the regular expression `\b[0-9A-F]{7,10}\b` and compares them with a whitelist that holds only the accounts and banks in the evidence. The same pattern also matches the seven-digit transaction identifiers of the benchmark, which are not in that whitelist. As a result, every correct transaction identifier written without citation brackets (e.g., "TX ID 4269459") was counted as an unsupported account.

- **Grounded narratives** cite as `[tx_4269459]`. The underscore prevents the match, so they were barely affected.
- **Raw and score-only narratives** mention identifiers without brackets, so nearly all of them were affected. In `score_only`, the prompt contains a single identifier, that of the alert itself, so the removed flags are the alert's own ID.

**Fix (v2, one line).**

```python
cuentas_sin_soporte = sorted(cuentas_sar - cuentas_ev - set(txs))   # was: sorted(cuentas_sar - cuentas_ev)
```

Nothing else changes. An identifier absent from the evidence is still flagged.

**What remains flagged under v2.** All 110 remaining flags were classified by hand (`rescore_v2/v2_flags_manual_classification.csv`):

| model | condition | flags (v2) | what they are |
|---|---|---|---|
| claude-sonnet-5 | grounded | 9 | 7 ranges or bounds; 1 total computed from evidence amounts; 1 account identifier cut off by truncation |
| claude-sonnet-5 | score_only | 30 | 26 regulation section numbers (31 CFR 1020.320; 31 U.S.C. 5318(g)) and 4 references to the USD 10,000 reporting threshold — none refers to a figure of the case |
| claude-sonnet-5 | raw | 48 | 37 approximations, ranges, bounds, thresholds or ratios; 9 totals or differences computed from evidence amounts; 2 tokens that are not amounts (a transaction-identifier fragment and a report reference number) |
| claude-haiku-4-5 | grounded | 23 | 13 totals computed from evidence amounts; 5 bank codes or fragments; 4 account identifiers cut off by truncation (each a prefix of an account in the evidence); 1 citation with one miscopied digit (the transaction is in the evidence under an identifier that differs in one digit) |

The citation check reads single-identifier brackets; identifiers listed inside multi-identifier brackets (e.g. `[tx_1, tx_2]`) are neither counted nor checked. A separate check finds all of them in the evidence except one, in a claude-haiku-4-5 narrative. Citation counts therefore refer to single-identifier citations.

Computed totals were spot-checked rather than verified exhaustively: two are arithmetically exact, and one claude-haiku-4-5 total is not (USD 15,801.56 stated against USD 15,771.56 for the components it lists). An earlier version of this README gave approximation/range counts from a lexical heuristic (8, 2, 42 and 10); the manual classification above replaces them.

**Truncation.** `max_tokens=2500` is shared with the models' internal reasoning, and the corpus does not store the API stop reason. `codigo/truncamiento.py` applies a documented criterion: a narrative counts as truncated when it does not end by closing a sentence, or ends with a number cut at the decimal point; closing signature lines count as complete.

| model | condition | truncated |
|---|---|---|
| claude-sonnet-5 | grounded | 60 / 62 (97%) |
| claude-sonnet-5 | raw | 47 / 62 (76%) |
| claude-sonnet-5 | score_only | 1 / 62 (2%) |
| claude-haiku-4-5 | grounded | 62 / 62 (100%) |

None of the grounded claude-sonnet-5 narratives reaches the LIMITATIONS section. The `rubrica` field therefore measures truncation rather than completeness, and flag counts refer to truncated texts.

**Reproduce.**

```
python codigo/rescore_h3_v2.py --corpus corpus/h3_corpus_sars.jsonl \
    --evidencias evidencias --codigo-original codigo/generar_sar.py --salida <output folder>
python codigo/truncamiento.py corpus/h3_corpus_sars.jsonl
```

Both scripts run offline. v1 is a literal copy of `verificar_factualidad`, and the re-scoring script checks it against `codigo/generar_sar.py` and against the stored `verificacion` of each line. v2 differs from v1 in the single line above. The outputs in `rescore_v2/` are:

- `rescore_h3_por_condicion.csv` — the table per model and condition;
- `rescore_h3_por_narrativa.csv` — per-narrative v1/v2 scores and citations;
- `rescore_h3_marcas_v2.csv` — every flag that remains under v2, with its context;
- `v2_flags_manual_classification.csv` — the manual classification of those flags;
- `truncamiento_por_narrativa.csv` — per-narrative truncation labels;
- `rescore_h3.json` — all of the above in one file.

## Integrity

- Lines: 248 (one JSON object per generation, unique per case × condition × model)
- Size: 1,148,784 bytes
- SHA-256: `c9706c921080b3e88b6fb804ebceb6512a43bd00f453e759fd7276b49a96bfa9`
- The corpus file is **unchanged** by this correction; the `verificacion` field keeps the original (v1) verifier output.

Design: 62 cases × (claude-sonnet-5 × {grounded, raw, score_only} + claude-haiku-4-5 × grounded) = 248 generations.
