# Q-RAG final submission and reproduction package

This package contains the research report, university report, slide deck and the evidence needed to review the findings. No university approval or IEEE acceptance is represented. The certificate and declaration have blank signature fields. The public report omits university enrollment IDs. The team package includes the identified university cover and its editable local input.

| Artifact | Purpose |
|---|---|
| [IEEE paper PDF](manuscripts/Q-RAG_IEEE_Paper.pdf) and [source](manuscripts/Q-RAG_IEEE_Paper.tex) | Empirical IEEEtran conference paper |
| [University report PDF](manuscripts/Q-RAG_University_Report.pdf) and [source](manuscripts/Q-RAG_University_Report.tex) | Academic report with unsigned declaration and certificate, contents, figures, tables and appendices |
| [PowerPoint](presentation/Q-RAG_Final_Viva.pptx) and [PDF](presentation/Q-RAG_Final_Viva.pdf) | Editable 15-slide presentation and stable preview |
| [Viva preparation and demo script](viva/VIVA_PREP.md) and [one-page findings PDF](viva/Q-RAG_Findings.pdf) | Demonstration steps, defense of inconclusive findings and 19 examiner questions |
| [Reproduction notes](../docs/REPRODUCIBILITY.md) | Environment, split, pinned cross-encoder and experiment commands |
| [Evidence registry](../docs/EXPERIMENT_REGISTRY.md) and [final verification](../docs/SUBMISSION_CHECKLIST.md) | Traceability from claims to measured artifacts |
| [Day 2](../docs/DAY2_RESULTS.md), [Day 3](../docs/DAY3_RESULTS.md), [Day 4](../docs/DAY4_RESULTS.md) | Statistical analysis, simulator accounting and pilot results |
| SHA256SUMS.txt in either downloadable archive | Byte-level integrity list for the archived files |

## Quick start

Extract the archive and work from its top-level directory. Install the packages in requirements.txt in a Python environment. The recorded environment is under results/reproduced/day2-environment.txt. Download BEIR SciFact into data/scifact/ and obtain the upstream SciFact labels as described in the Day 4 report. Use local Ollama with the prescribed models. Embeddings and model weights are fetched separately.

    python -m scripts.train_kernel
    python -m streamlit run qrag/workbench.py
    python -m pytest tests -q
    python -m scripts.verify_submission_evidence

The evidence check independently recomputes the ranking metrics and exact QUBO bounds from the saved inputs. It also reconciles the sanitized generation records. See the linked reports for full commands, including the pinned cross-encoder and generation model. Do not overwrite a prior run when replaying experiments.

## Rebuild documents

From the repository root, run python scripts/submission_tables.py and python scripts/build_viva_slides.py. In submission/manuscripts, compile Q-RAG_IEEE_Paper.tex and Q-RAG_University_Report.tex with Tectonic or a UTF-8 LaTeX distribution that includes IEEEtran. Open the editable deck in PowerPoint to export its PDF. Shared sources include the reference list, experiment sections, generated tables, measured figure and screenshot.

[GitHub repository](https://github.com/Thatweirdguy1/Quantum-enhanced-RAG)
