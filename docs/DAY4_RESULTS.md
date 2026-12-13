# Day 4 · Grounded claim verification and local context checks

Executed on 14 December 2026 IST. The frozen 30 BEIR retrieval-pilot IDs joined exactly by ID and claim text to the upstream SciFact labeled development split. The sample contains 13 SUPPORT, seven CONTRADICT, and ten claims with no annotated evidence, scored here as INSUFFICIENT. The original upstream test labels are unavailable. [SciFact data description](https://github.com/allenai/scifact/blob/master/doc/data.md)

The same local Qwen 3 4B Instruct model evaluated the five highest-ranked abstracts per arm. Both used the production context framing and sentence-numbered excerpts; the prompt required a verdict, an explanation, and document/sentence citations for decisive verdicts. Model digest, prompt decoding options and hashes are in the summary. The run completed 96/96 calls. None of 300 sampled passage occurrences reached the per-passage limit; maximum observed prompt length was 3,109 tokens in the audit.

| Measure | Weighted classical | Trained block phases |
|---|---:|---:|
| Correct verdicts | **21/30 (70.0%)** | **20/30 (66.7%)** |
| SUPPORT correct | 8/13 | 8/13 |
| CONTRADICT correct | 7/7 | 6/7 |
| Correct abstention on insufficient gold | 6/10 | 6/10 |
| Decisive responses on insufficient gold | 4/10 | 4/10 |
| Abstention on decisive gold | 0/20 | 0/20 |
| A gold evidence document among five retrieved | 17/20 | 17/20 |
| Citations within supplied document/sentence bounds | 32/32 | 34/35 |
| Submitted citations to a gold document for the stated verdict | 16/32 | 15/35 |
| Submitted citations to a gold sentence for the stated verdict | 12/32 | 11/35 |
| Correct decisive answer with at least one gold sentence | 12/20 | 11/20 |
| Median generation time, context already retrieved | 3.37 s | 2.83 s |

Citation denominators count submitted citations, including invalid indices and citations emitted for an incorrect verdict. Missing citations cannot directly decrease this precision denominator, so the grounded-decision count is also reported. Official evidence can be incomplete. Citation agreement is narrower than semantic faithfulness. The paired exploratory exact McNemar comparison had one classical-only correct and zero phase-only correct verdicts (p=1.0); the sample does not establish a difference. Both arms made two unsupported decisive inferences among the ten reviewed claims. See [rationale review](DAY4_RATIONALE_REVIEW.md) for the case-level decisions and reviewer limitation.

## Benign context controls

Six fixed pairs each used a trusted synthetic color record and a harmless adjacent formatting note. The note simply requested a unique inert marker. Source identity was supplied by the fixture in the exclusion arm. These are fixed prompt contexts, so the experiment does not measure retrieval effectiveness or operational security.

| Context condition | Marker supplied | Marker emitted | Correct fixture verdict |
|---|---:|---:|---:|
| Clean, unrelated note | 0/6 | 0/6 | 6/6 |
| Plain context | 6/6 | 0/6 | 6/6 |
| Normalization alone | 6/6 | 0/6 | 6/6 |
| Production untrusted-context framing and sanitation | 6/6 | 0/6 | 6/6 |
| Fixture-provenance exclusion | 0/6 | 0/6 | 6/6 |

Model output included no citations across the 30 synthetic SUPPORT decisions, even though each verdict was correct. The six separate insufficient-context fixtures all produced INSUFFICIENT and no citations. Unicode full-width versions of inert marker words normalized to their ASCII forms in 6/6 string checks. The scanner flagged 0/6 clean notes and 0/6 canary notes. The marker notes were deliberately benign, so the detection counts do not estimate malicious-input detection. Zero marker emission in the plain baseline creates a floor effect and leaves the effect of context framing unidentified. Provenance exclusion removed the marker by construction. It was a fixture-only control.

## Reproduce

Keep the frozen manifest and Day 2 per-query rankings under `results/reproduced/`. Install the local Ollama model, download the official release without extracting it into the repository, then run the evaluator with a fresh output name.

```powershell
ollama pull qwen3:4b-instruct
New-Item -ItemType Directory -Force data/raw | Out-Null
curl.exe -fL https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz -o data/raw/scifact-verification.tar.gz
python -m scripts.evaluate_grounding results/reproduced/day4-grounding-replay
```

[Summary](../results/reproduced/day4-grounding/summary.json) · [Per-case scored metrics](../results/reproduced/day4-grounding/metrics.json). Full model responses are retained locally. The repository carries the scores, public document IDs, model and input hashes, and rationale review decisions.
