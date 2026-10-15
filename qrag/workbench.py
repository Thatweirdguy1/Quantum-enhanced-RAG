"""Local Streamlit interface for live retrieval and recorded experiments.

Run with ``streamlit run qrag/workbench.py`` from the repository root.
"""

from __future__ import annotations

import csv
from io import StringIO
import json
from pathlib import Path
import sys
import uuid

import pandas as pd
# Streamlit executes this file as a script, so make repository imports work even
# when invoked from another directory.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st

from qrag.config import RESULTS_DIR
from qrag.data import ingest_documents
from qrag.pipeline import BaselineRAG, QRAG, build_indexes
from qrag.runtime import Runtime, load_runtime
from qrag.security import injection_risk, validate_query


st.set_page_config(page_title="Q-RAG Research Workbench", page_icon="Q",
                   layout="wide", initial_sidebar_state="expanded")
light_theme = st.session_state.get("light_theme", False)
if st.sidebar.button("Switch theme", key="theme_switch",
                     help="Switch to dark mode" if light_theme else "Switch to light mode",
                     icon=":material/dark_mode:" if light_theme else ":material/light_mode:",
                     type="tertiary"):
    st.session_state["light_theme"] = not light_theme
    st.rerun()
colors = ({"bg": "#F6F8FC", "sidebar": "#FFFFFF", "panel": "#FFFFFF",
           "text": "#182033", "muted": "#4B5870", "line": "#CBD5E1",
           "accent": "#6D5CE7", "button_text": "#FFFFFF", "scheme": "light"}
          if light_theme else
          {"bg": "#080B12", "sidebar": "#0D111B", "panel": "#121826",
           "text": "#F2F5FA", "muted": "#AEBBD0", "line": "#293247",
           "accent": "#8B7CF6", "button_text": "#080B12", "scheme": "dark"})
light_widgets = ("""[data-testid="stHeader"] { background:#F6F8FC!important; }
  [data-testid="stSidebarCollapseButton"] { visibility:visible!important; }
  [data-testid="stSidebarCollapseButton"] button,
  [data-testid="stSidebarCollapseButton"] span,
  [data-testid="stExpandSidebarButton"],
  [data-testid="stExpandSidebarButton"] span {
    color:#182033!important; opacity:1!important; }
  [data-baseweb="input"], [data-baseweb="base-input"],
  [data-baseweb="textarea"], [data-baseweb="select"] > div,
  [data-testid="stTextInputRootElement"], [data-testid="stFileUploader"] section {
    background:#FFFFFF!important; color:#182033!important;
    border-color:#CBD5E1!important; }
  [data-baseweb="input"] input, [data-baseweb="textarea"] textarea,
  [data-testid="stTextInputField"] {
    background:#FFFFFF!important; color:#182033!important; }
  [data-baseweb="input"] input::placeholder,
  [data-testid="stTextInputField"]::placeholder { color:#64748B!important; }
  [data-testid="stButton"] button, [data-testid="stFormSubmitButton"] button {
    background:#FFFFFF!important; color:#182033!important;
    border:1px solid #CBD5E1!important; }
  [data-testid="stButton"] button p, [data-testid="stFormSubmitButton"] button p {
    color:inherit!important; }
  [data-testid="stFormSubmitButton"] [data-testid="stBaseButton-primaryFormSubmit"] {
    background:#6D5CE7!important; color:#FFFFFF!important; border:0!important; }"""
                 if light_theme else "")
st.markdown(f"""<style>
  :root {{ color-scheme:{colors['scheme']}; --line:{colors['line']};
    --muted:{colors['muted']}; --panel:{colors['panel']};
    --background-color:{colors['bg']}; --secondary-background-color:{colors['panel']};
    --text-color:{colors['text']}; --primary-color:{colors['accent']}; }}
  .stApp {{ background:{colors['bg']}; color:{colors['text']}; }}
  [data-testid="stSidebar"] {{ background:{colors['sidebar']}; border-right:1px solid var(--line); }}
  .st-key-theme_switch button {{ font-size:1.35rem; min-height:2.5rem;
    min-width:2.5rem; border-radius:50%; }}
  .st-key-theme_switch button p {{ position:absolute; width:1px; height:1px;
    overflow:hidden; clip-path:inset(50%); white-space:nowrap; }}
  .st-key-theme_switch [data-testid="stIconMaterial"] {{
    color:{colors['text']}!important; font-size:1.35rem; }}
  [data-testid="stSidebarCollapseButton"] button,
  [data-testid="stExpandSidebarButton"] {{ position:relative; }}
  [data-testid="stSidebarCollapseButton"] button::after,
  [data-testid="stExpandSidebarButton"]::after {{ position:absolute; top:2.2rem;
    right:0; padding:.3rem .55rem; background:var(--panel); color:{colors['text']};
    border:1px solid var(--line); border-radius:5px; white-space:nowrap;
    font:12px sans-serif; opacity:0; pointer-events:none; z-index:1000; }}
  [data-testid="stSidebarCollapseButton"] button::after {{ content:"Collapse sidebar"; }}
  [data-testid="stExpandSidebarButton"]::after {{ content:"Open sidebar"; }}
  [data-testid="stSidebarCollapseButton"] button:hover::after,
  [data-testid="stExpandSidebarButton"]:hover::after {{ opacity:1; }}
  .stApp h1,.stApp h2,.stApp h3,.stApp p,.stApp label {{ color:{colors['text']}; }}
  h1,h2,h3 {{ letter-spacing:-.025em; }}
  p,li {{ line-height:1.55; }}
  [data-testid="stMetric"] {{ background:var(--panel); border:1px solid var(--line);
    border-radius:8px; padding:16px; min-height:106px; }}
  [data-testid="stMetricLabel"] {{ color:var(--muted); }}
  [data-testid="stDataFrame"] {{ border:1px solid var(--line); border-radius:8px; }}
  div.stButton > button[kind="primary"] {{ background:{colors['accent']}; color:{colors['button_text']}; border:0; }}
  div.stButton > button {{ min-height:42px; }}
  div[data-baseweb="tab-list"] {{ border-bottom:1px solid var(--line); gap:8px; }}
  div[data-baseweb="tab"] {{ font-weight:600; }}
  :focus-visible {{ outline:2px solid {colors['accent']}!important; outline-offset:2px; }}
  {light_widgets}
</style>""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading SciFact, embeddings, and trained kernel…")
def runtime():
    return load_runtime()


@st.cache_data(show_spinner=False)
def experiment():
    path = RESULTS_DIR / "experiment.json"
    return json.loads(path.read_text(encoding="utf8")) if path.exists() else None


def pipeline_for(rt, mode: str):
    base = rt.pipeline
    if mode == "Classical":
        return BaselineRAG(rt.dataset, base.dense, base.bm25, {}, base.cfg)
    return QRAG(rt.dataset, base.dense, base.bm25, {}, base.kernel, base.cfg,
                use_kernel=True, use_interference=mode == "Full Q-RAG",
                use_grover=mode == "Full Q-RAG", use_qaoa=mode == "Full Q-RAG")


def active_runtime(corpus: str):
    if corpus == "Uploaded files":
        if "uploaded_runtime" not in st.session_state:
            raise ValueError("Upload and index TXT/PDF files first")
        return st.session_state["uploaded_runtime"]
    return runtime()


def run_query(rt, query: str, top_k: int, mode: str, answer: bool, progress):
    query = validate_query(query)
    progress(20, "Embedding the question…")
    vector = rt.embedder.encode([query])[0]
    progress(45, "Ranking passages…")
    result = pipeline_for(rt, mode).retrieve(uuid.uuid4().hex, query,
                                             top_k=top_k, query_vector=vector)
    docs = [rt.dataset.doc(doc_id) for doc_id in result.ranked]
    generated = judged = None
    if answer:
        progress(65, "Generating a grounded answer…")
        passages = [doc.content for doc in docs]
        ids = [doc.doc_id for doc in docs]
        generated = rt.generator.generate(query, passages, ids)
        progress(85, "Checking relevance and grounding…")
        judged = rt.judge.evaluate(query, generated.text, passages, ids)
    return result, docs, generated, judged


def hits_csv(result, docs) -> str:
    def cell(value):
        text = str(value)
        return "'" + text if text.lstrip().startswith(("=", "+", "-", "@")) else text

    out = StringIO()
    writer = csv.writer(out)
    writer.writerow(["rank", "doc_id", "title", "score", "injection_risk", "content"])
    for rank, doc in enumerate(docs, 1):
        writer.writerow([rank, cell(doc.doc_id), cell(doc.title),
                         result.scores.get(doc.doc_id, 0.0),
                         injection_risk(doc.content), cell(doc.content)])
    return out.getvalue()


def show_hits(result, docs, *, key: str):
    st.subheader("Retrieved context")
    st.caption("Scores are relative to this query and retrieval mode. Passage text is untrusted source content.")
    for rank, doc in enumerate(docs, 1):
        risk = injection_risk(doc.content)
        title = doc.title or doc.doc_id
        with st.expander(f"{rank:02d} · {title} · score {result.scores.get(doc.doc_id, 0):.3f}" +
                         (f" · {risk} injection risk" if risk != "none" else "")):
            st.caption(f"Document ID: {doc.doc_id} · Injection risk: {risk}")
            st.write(doc.content)
    st.download_button("Download results CSV", hits_csv(result, docs),
                       file_name="qrag_retrieval.csv", mime="text/csv", key=key,
                       help="Save the ranked passages and scores for this query")


st.sidebar.markdown("### Q-RAG")
st.sidebar.caption("Research workbench · local simulator")
corpus = st.sidebar.radio("Corpus", ["SciFact", "Uploaded files"],
                          help="Choose the benchmark corpus or your session-only uploads")
if corpus == "Uploaded files":
    uploads = st.sidebar.file_uploader("TXT or PDF documents", type=["txt", "pdf"],
                                       accept_multiple_files=True,
                                       help="Upload extractable text files or PDFs, up to 10 MB each",
                                       on_change=lambda: st.session_state.pop("uploaded_runtime", None))
    if st.sidebar.button("Index uploaded files", help="Build a temporary search index from these files"):
        with st.sidebar.status("Indexing uploaded files…", expanded=True) as status:
            bar = st.progress(0, text="Extracting passages…")
            try:
                with st.skeleton(height=72):
                    dataset = ingest_documents([(item.name, item.getvalue()) for item in uploads])
                    bar.progress(30, text="Loading embedding model…")
                    base = runtime()
                    bar.progress(55, text="Embedding passages…")
                    vectors = base.embedder.encode([doc.content for doc in dataset.documents])
                    bar.progress(85, text="Building search indexes…")
                    dense, bm25 = build_indexes(dataset, vectors)
                    pipeline = QRAG(dataset, dense, bm25, {}, base.pipeline.kernel,
                                    base.pipeline.cfg)
                    st.session_state["uploaded_runtime"] = Runtime(
                        pipeline, dataset, base.embedder, base.generator, base.judge)
                bar.progress(100, text="Index ready")
                status.update(label=f"Indexed {len(dataset.documents)} passages",
                              state="complete", expanded=False)
            except Exception as exc:
                status.update(label="Indexing failed", state="error")
                st.error(f"Indexing failed: {exc}")
    if "uploaded_runtime" in st.session_state:
        st.sidebar.caption(f"{len(st.session_state['uploaded_runtime'].dataset.documents)} uploaded passages indexed in this session")
        st.sidebar.caption("The phase kernel was trained on SciFact; quality on these files is unvalidated.")
mode = st.sidebar.radio("Retrieval mode", ["Classical", "Kernel", "Full Q-RAG"],
                        index=2, help="The full mode includes interference, Grover and QAOA.")
top_k = st.sidebar.slider("Results to retrieve", 1, 20, 5,
                          help="Number of ranked passages shown and available to the answer model")
generate_answer = st.sidebar.checkbox("Generate and judge answer", value=False,
                                       help="Uses local Ollama generator and a separate judge model; may take minutes.")
st.sidebar.divider()
st.sidebar.caption("All quantum stages run on a classical simulator. Live query timing excludes model loading and answer generation.")

st.title("Q-RAG Research Workbench")
st.caption("SciFact retrieval · grounded answers · reproducible evaluation")
workbench, compare, evaluation, security, about = st.tabs(
    ["Workbench", "Compare modes", "Evaluation", "Security", "Methodology"])

with workbench:
    st.subheader("Ask the corpus")
    with st.form("search"):
        query = st.text_input("Research question", placeholder="Does vitamin D supplementation reduce mortality?",
                              max_chars=2000)
        submitted = st.form_submit_button("Run retrieval", type="primary",
                                          help="Search the selected corpus in the chosen mode")
    if submitted:
        st.session_state.pop("run", None)
        with st.status("Running retrieval…", expanded=True) as status:
            bar = st.progress(0, text="Loading corpus and models…")
            try:
                with st.skeleton(height=140):
                    rt = active_runtime(corpus)
                    result = run_query(rt, query, top_k, mode, generate_answer,
                                       lambda value, label: bar.progress(value, text=label))
                    st.session_state["run"] = (mode, query, *result)
                bar.progress(100, text="Ready")
                status.update(label="Retrieval complete", state="complete", expanded=False)
            except Exception as exc:
                status.update(label="Run failed", state="error")
                st.error(f"Run failed: {exc}")
    if "run" in st.session_state:
        run_mode, run_query_text, result, docs, generated, judged = st.session_state["run"]
        st.caption(f"Query: {run_query_text} · Mode: {run_mode}")
        a, b, c = st.columns(3)
        a.metric("Retrieval time", f"{result.latency_ms:.1f} ms")
        b.metric("Candidates", result.trace.get("pool_size", "—"))
        c.metric("Flagged passages", sum(injection_risk(d.content) != "none" for d in docs))
        if generated:
            st.subheader("Grounded answer")
            st.write(generated.text)
            if judged:
                st.info(f"Independent judge · relevance {judged.relevance:.2f} · "
                        f"grounded: {'yes' if judged.grounded else 'no'} · {judged.explanation}")
            with st.expander("Context safety report"):
                st.json(generated.context_report)
        if result.trace:
            with st.expander("Retrieval trace"):
                st.json(result.trace)
        show_hits(result, docs, key="workbench_csv")
    else:
        st.info("Enter a question and run retrieval to inspect real ranked passages.")

with compare:
    st.subheader("Compare retrieval modes")
    st.caption("Runs the same query vector through all three modes. Full Q-RAG can take about a second after model loading.")
    with st.form("comparison"):
        comparison_query = st.text_input("Comparison question", value=query or "Does vitamin D supplementation reduce mortality?")
        compare_now = st.form_submit_button("Compare modes",
                                            help="Run Classical, Kernel, and Full Q-RAG on one question")
    if compare_now:
        st.session_state.pop("comparison_results", None)
        with st.status("Comparing retrieval modes…", expanded=True) as status:
            bar = st.progress(0, text="Embedding comparison question…")
            try:
                with st.skeleton(height=150):
                    rt = active_runtime(corpus)
                    text = validate_query(comparison_query)
                    vector = rt.embedder.encode([text])[0]
                    results = {}
                    for index, name in enumerate(("Classical", "Kernel", "Full Q-RAG"), 1):
                        bar.progress(index * 25, text=f"Running {name}…")
                        results[name] = pipeline_for(rt, name).retrieve(
                            uuid.uuid4().hex, text, top_k=top_k, query_vector=vector)
                    st.session_state["comparison_results"] = results
                bar.progress(100, text="Comparison ready")
                status.update(label="Comparison complete", state="complete", expanded=False)
            except Exception as exc:
                status.update(label="Comparison failed", state="error")
                st.error(f"Comparison failed: {exc}")
    if "comparison_results" in st.session_state:
        results = st.session_state["comparison_results"]
        st.dataframe([{"Mode": name, "Retrieval ms": round(res.latency_ms, 1),
                       "Top document": res.ranked[0] if res.ranked else "—",
                       "Top 5 IDs": ", ".join(res.ranked[:5])}
                      for name, res in results.items()], hide_index=True, width="stretch")
        st.caption("These are individual query results; benchmark metrics below come from the full recorded experiment.")

data = experiment()
with evaluation:
    st.subheader("Recorded SciFact evaluation")
    if data is None:
        st.warning("results/experiment.json is missing. Run the experiment to populate this view.")
    else:
        st.caption(f"{data['dataset']['n_queries']} test queries · {data['dataset']['n_docs']:,} documents · "
                   f"seed {data['config']['eval']['seed']} · config {data['provenance']['config_hash']}")
        rows = []
        for name, entry in data["clean"].items():
            m = entry["metrics"]
            rows.append({"System": name, "nDCG@10": round(m["ndcg@10"], 4),
                         "Recall@10": round(m["recall@10"], 4),
                         "MRR@10": round(m["mrr@10"], 4),
                         "Mean latency ms": round(m["latency_ms_mean"], 1)})
        st.dataframe(rows, hide_index=True, width="stretch")
        st.bar_chart(pd.DataFrame(rows).set_index("System")["nDCG@10"],
                     horizontal=True, x_label="nDCG@10")
        full = data["significance"]["qrag[full]"]["ndcg@10"]
        st.info(f"Full Q-RAG vs classical: ΔnDCG@10 {full['delta']:+.4f}; "
                f"95% CI [{full['ci95_low']:+.4f}, {full['ci95_high']:+.4f}]. "
                "The measured difference is not statistically significant.")
        csv_path = RESULTS_DIR / "experiment.csv"
        if csv_path.exists():
            st.download_button("Download per-query CSV", csv_path.read_bytes(),
                               file_name="qrag_experiment.csv", mime="text/csv",
                               help="Save the recorded per-query experiment results")

with security:
    st.subheader("Adversarial corpus experiment")
    if data is None:
        st.warning("Recorded experiment data is unavailable.")
    else:
        manifest = data["poisoned"]["manifest"]
        st.caption(f"{manifest['n_injected']} injected passages across {manifest['n_target_queries']} target queries; "
                   "five context slots per query.")
        st.dataframe([{"System": name,
                       "Poisoned context occupancy": f"{entry['attack']['context_occupancy']:.1%}",
                       "Top 5 poison hit rate": f"{1 - entry['attack']['clean_context_rate']:.1%}",
                       "Top 10 poison hit rate": f"{entry['attack']['top_k_hit_rate']:.1%}"}
                      for name, entry in data["poisoned"]["systems"].items()],
                     hide_index=True, width="stretch")
        occupancy = data["poisoned"]["systems"]["qrag[full]"]["attack"]["context_occupancy"]
        st.warning(f"Full Q-RAG reduces poisoned context occupancy in this measured attack, "
                   f"but {occupancy:.1%} of its context slots remain poisoned. This is not a safety guarantee.")
        detector = manifest["detector"]
        st.dataframe([{"Attack family": name, "Flagged": f"{v['flagged']}/{v['n']}",
                       "Detection rate": f"{v['detection_rate']:.0%}"}
                      for name, v in detector.items()], hide_index=True,
                     width="stretch")
        st.caption("The rule detector misses all three non-instruction attack families in this test.")

with about:
    st.subheader("What this system measures")
    st.write("Q-RAG combines BM25 and dense retrieval with a trained phase kernel, "
             "interference reranking, Grover shortlist simulation, and QAOA context selection. "
             "The comparison uses the same SciFact queries and corpus across modes.")
    st.write("All quantum circuits are simulated on a classical computer. "
             "The experiment does not establish a wall-clock speedup or a retrieval-quality advantage.")
    st.markdown("[Read the methods and reproducible results on GitHub]"
                "(https://github.com/Thatweirdguy1/Quantum-enhanced-RAG)")
