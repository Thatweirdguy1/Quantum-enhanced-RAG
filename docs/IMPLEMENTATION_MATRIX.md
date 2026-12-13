# Implementation matrix · Day 1

| Component | Source and dependency | Evidence and coverage | Status and required change |
|---|---|---|---|
| Dataset and embeddings | qrag/data.py, qrag/embed.py, NumPy and Ollama | Real SciFact and BGE-M3 cache loaded by the smoke harness. | VERIFIED for cached inputs. Validate fresh generation, provider digest and dataset hashes for the main run. |
| Sparse, dense and weighted fusion | qrag/index.py, fusion.py, pipeline.py, FAISS/rank_bm25 | Classical clean arm executed. RRF helper exists outside benchmark entry points. | VERIFIED weighted fusion. PARTIAL baseline grid. Add standalone BM25, cosine, RRF and cross-encoder arm. |
| Global, block and phase scoring | qrag/kernel.py, scripts/train_kernel.py, NumPy | Zero-phase and ranking invariants have tests. Recovered checkpoint scored SciFact. | PARTIAL confirmatory evaluation. Historical training script uses test query embeddings for a diagnostic gate. Freeze a new checkpoint using train/validation only. |
| Grover | qrag/grover.py, qrag/qsim.py, NumPy/Aer | Tests compare reference and Aer states and check marked mass. | VERIFIED representative statevector implementation. PARTIAL query accounting and runtime, unknown-count arm unverified. |
| Context selection | qrag/qaoa.py, pipeline.py, SciPy/Aer | Top-k, exact, MMR and QAOA exist. Tests check an exact bound, Aer agreement and fallback. | PARTIAL experiment. Current solver decodes the most probable feasible state from an ideal distribution. Add shot-based measurements and a matched all-solver arm. |
| Metrics | qrag/metrics.py, scripts/run_experiment.py, NumPy | Retrieval metrics and paired resampling run in the smoke harness. | PARTIAL confirmatory analysis. Add frozen split, primary tests and multiplicity adjustment. Historical bootstrap tail probability is separate from the planned paired randomization test. |
| Context defense | qrag/security.py, scripts/security_audit.py | Tests exercise context formatting and sanitization. | PARTIAL. Use fixed benign local fixtures to measure false positives and generated canary output independently of occupancy. |
| Generation | qrag/generate.py, runtime.py and serve.py, Ollama and FastAPI | Grounded prompt, numbered context and judge exist; unit tests exercise response plumbing. | PARTIAL. Add claim-verdict, evidence, abstention and manual-review protocol. |
| Workbench | qrag/workbench.py, Streamlit | Existing mode comparison, citation passages, scores, upload and historical results view. | PARTIAL. Verify launch and visible output. Tag evidence provenance and simulation mode in the interface. |
| Hardware | qrag/qsim.py, qrag/qaoa.py | Source supports NumPy and Aer simulation. | UNVERIFIED real hardware. Optional. |
