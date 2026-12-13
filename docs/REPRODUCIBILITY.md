# Reproduce the Day 1 session

From the project root on PowerShell, use the local Python environment. Day 1 was a recovered-environment test. Compare the historical hashes before and after rerunning. Preserve the original output names and add a new run path under results/reproduced.

```powershell
$env:OPENBLAS_NUM_THREADS = '2'
$env:OMP_NUM_THREADS = '2'
.venv/Scripts/python.exe -m pip check
.venv/Scripts/python.exe -m pytest tests -q
.venv/Scripts/python.exe -m scripts.run_experiment --quick --queries 40 --no-poison --out reproduced/day1-smoke-repeat.json
.venv/Scripts/python.exe -m scripts.security_audit --out results/reproduced/day1-audit-repeat.json
.venv/Scripts/python.exe -m streamlit run qrag/workbench.py --server.address 127.0.0.1 --server.port 38417
```

The smoke run requires the lineage-compatible BGE-M3 cache and phase checkpoint or a documented equivalent reconstruction. Do not retrain into the original cache for a replay. See the experiment registry.

## Day 2 · Matched SciFact retrieval

Requirements for the cross-encoder and figures in addition to the core environment are onnxruntime 1.32.0, tokenizers 0.23.3 and matplotlib 3.11.2. On PowerShell from the repository root, the commands below regenerate the split and use distinct output paths.

```powershell
$env:OPENBLAS_NUM_THREADS = '2'
$env:OMP_NUM_THREADS = '2'
.venv/Scripts/python.exe -m pip install onnxruntime==1.32.0 tokenizers==0.23.3 matplotlib==3.11.2
New-Item -ItemType Directory -Force cache/day2-minilm,results/reproduced | Out-Null
$hf = 'https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2/resolve/233902d25c440f23af6f7d6e94d2946bac0bee0a'
curl.exe -fL "$hf/onnx/model_quint8_avx2.onnx" -o cache/day2-minilm/model.onnx
curl.exe -fL "$hf/tokenizer.json" -o cache/day2-minilm/tokenizer.json
Copy-Item results/reproduced/day2-cross-encoder-source.json cache/day2-minilm/source.json
.venv/Scripts/python.exe -m scripts.freeze_scifact_split results/reproduced/scifact-split-replay.json
.venv/Scripts/python.exe -m scripts.train_kernel --split results/reproduced/scifact-split-replay.json --out results/reproduced/day2-training-replay
.venv/Scripts/python.exe -m scripts.benchmark_scifact --split results/reproduced/scifact-split-replay.json --training results/reproduced/day2-training-replay --cross-encoder cache/day2-minilm --out results/reproduced/day2-benchmark-replay
.venv/Scripts/python.exe -m scripts.plot_scifact results/reproduced/day2-benchmark-replay/summary.json
```

Use the original SciFact corpus and official qrels and the recorded BGE-M3 cache or re-encode using the local BGE-M3 model. Training reads the shared document corpus, official training labels and train query embeddings. Validation uses a held-out group of official training queries. The separate evaluation command loads test qrels and test query embeddings after fitting. The benchmark checks input hashes, trained checkpoint and split provenance. All rerankers use the same top-64 RRF candidate set. Training and benchmark create exclusive result directories so a retry needs a fresh path.
