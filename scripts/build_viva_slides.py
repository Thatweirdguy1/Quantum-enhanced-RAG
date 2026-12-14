"""Build the editable final-viva PowerPoint from the measured result summaries."""
import json
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results/reproduced"
OUT = ROOT / "submission/presentation"
BG, PAPER, MUTED, CYAN, PANEL = "101A22", "F4F7F6", "BAC8D1", "76D8D4", "1C303B"

def color(hex_value):
    return RGBColor.from_string(hex_value)

def rect(slide, x, y, w, h, fill):
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, *map(Inches,(x,y,w,h)))
    shape.fill.solid()
    shape.fill.fore_color.rgb = color(fill)
    shape.line.fill.background()

def caption(slide, text, x, y, w, h, size, ink=PAPER, bold=False):
    shape = slide.shapes.add_textbox(*map(Inches,(x,y,w,h)))
    tf = shape.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for i, line in enumerate(text.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = line
        p.font.name = "Arial"
        p.font.size = Pt(size)
        p.font.bold = bold
        p.font.color.rgb = color(ink)

def page(prs, section, title):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = color(BG)
    rect(slide,.64,.47,.55,.055,CYAN)
    caption(slide,section.upper(),1.30,.38,10,.28,12,CYAN,True)
    caption(slide,title,.64,.79,12.0,1.18,36,PAPER,True)
    caption(slide,f"Q-RAG  /  GROUP 165                                                {len(prs.slides):02d}",.64,7.03,12.1,.3,11,MUTED)
    return slide

def panels(slide, entries):
    w = (12.02-(len(entries)-1)*.22)/len(entries)
    for i,(headline,body) in enumerate(entries):
        x=.65+i*(w+.22)
        rect(slide,x,2.24,w,3.78,PANEL)
        caption(slide,headline,x+.25,2.52,w-.5,1.01,24,CYAN,True)
        caption(slide,body,x+.25,3.66,w-.50,1.85,20,PAPER)

def bars(slide, entries, note):
    for i,(name,v) in enumerate(entries):
        y=2.03+i*.56
        caption(slide,name,.75,y,3.30,.33,16)
        rect(slide,4.1,y+.035,6.75,.24,PANEL)
        rect(slide,4.1,y+.035,6.75*v,.24,CYAN if i==len(entries)-1 else "5A8E96")
        caption(slide,f"{v:.4f}",11.03,y-.01,1.05,.35,16,CYAN,True)
    caption(slide,note,.75,6.63,11.8,.3,13,MUTED)

def load(part):
    return json.loads((RUNS / part / "summary.json").read_text(encoding="utf8"))

def main():
    ret,quant,gen = map(load,("day2-benchmark","day3-quantum","day4-grounding"))
    phase = ret["paired_vs_weighted_classical"]["block-phase"]["ndcg@10"]
    classical, trained = (gen["arms"][k] for k in ("weighted-classical","block-phase"))
    prs=Presentation()
    prs.slide_width=Inches(13.333)
    prs.slide_height=Inches(7.5)
    prs.core_properties.title="Q-RAG | Major Project Viva"
    prs.core_properties.author="Prabhav Goel; Sameen Ur Rehman; Saksham Singh"
    slide=page(prs,"Amity University Uttar Pradesh  /  B.Tech CSE","Q-RAG")
    caption(slide,"Quantum-Enhanced\nRetrieval-Augmented Generation",.70,2.04,11.9,1.59,38,CYAN,True)
    caption(slide,"Prabhav Goel  ·  Sameen Ur Rehman  ·  Saksham Singh\nGroup 165  ·  Guide Dr. Rani  ·  December 2026",.73,4.78,11.5,1.06,20)
    content=[
      ("Problem","What changes when we add quantum methods?",[
       ("Retrieval","Does a learned block fidelity score improve a matched classical ranking?"),
       ("Selection","How do oracle calls, simulator overhead and QAOA readout differ?"),
       ("Evidence","Do answers identify a valid source and abstain on insufficient context?")]),
      ("System","One traceable path from query to sources",[
       ("Retrieve","BM25 and BGE-M3 cosine → reciprocal rank fusion → 64 shared candidates."),
       ("Rerank","Weighted classical or fidelity fusion. Optional Grover simulation and five-document QUBO selection."),
       ("Verify","Numbered excerpts → local structured verdict and sentence citations.")]),
      ("Method","Freeze the comparisons before the run",[
       ("Fit and validate","646 fit claims plus 162 validation claims. An input-guarded replay reproduced the checkpoint."),
       ("Test pairs","300 SciFact retrieval queries. Matching candidate pools for the weighted, fidelity and MiniLM rerankers."),
       ("Inference","Paired percentile bootstrap, sign-flip testing and Holm correction.")]),
      ("Kernel","What the score can change",[
       ("Global phase zero","On nonnegative cosines, squaring preserves raw rank. Weighted fusion can still change."),
       ("Block fidelity","Sum weighted squared overlaps across 128 local blocks."),
       ("Trainable phase","1,024 phase values and 128 weights. One common phase per block cancels.")]),
    ]
    for section,title,entries in content:
        panels(page(prs,section,title),entries)
    names=["BM25","BGE-M3 cosine","Hybrid RRF","Weighted classical","Global phase zero","Block phase zero","MiniLM","Trained block phases"]
    keys=["bm25","dense-cosine","hybrid-rrf","weighted-classical","global-zero","block-zero","cross-encoder","block-phase"]
    bars(page(prs,"Retrieval","Trained phases lead by a small margin"),
         [(name,ret["results"][key]["ndcg@10"]) for name,key in zip(names,keys)],
         f"nDCG@10  /  Paired delta {phase['delta']:+.5f}  /  95% CI [{phase['ci95'][0]:+.5f}, {phase['ci95'][1]:+.5f}]  /  Holm p = {phase['p_holm']:.4f}")
    panels(page(prs,"Rank diagnostics","Rank change and retrieval benefit are different"),[
      ("1.0000","Global zero-phase mean Kendall tau-b against cosine."),
      ("0.4961","Trained block mean Kendall tau-b. The zero-phase block control is 0.5051."),
      ("Inconclusive","A two-claim duplicate-text sensitivity check leaves the inference unchanged.")])
    panels(page(prs,"Simulation","Grover oracle counts and wall time"),[
      ("97.20%","Marked mass after one phase-oracle call over 64 candidates with 13 marks."),
      ("2.06 calls","Expected with verification and retries. Random classical probe expectation: 4.64."),
      (f"{quant['grover_measured_path_ms_median']:.0f} ms","Median cached-score-to-verification path. Aer probabilities agree with NumPy.")])
    methods=["Top-k","Greedy MMR","Exact enumeration","QAOA ideal mode","QAOA shot frequency"]
    alternatives=[(n,v["quality"]) for n,v in zip(methods,quant["methods"].values())]
    alternatives.append(("QAOA shot min. energy",quant["exploratory_lowest_cost_feasible_shot"]["quality"]))
    bars(page(prs,"Selection","QAOA quality depends on the readout rule"),alternatives,
         "Mean normalized quality  /  30 matched problems  /  Choose five of 12 candidates")
    panels(page(prs,"Readout","How many shots are useful?"),[
      (f"{quant['shots']:,} shots","4,096 noiseless Aer shots per query. Optimization uses exact simulator expectations."),
      (f"{quant['feasible_fraction']:.2%} feasible",f"{quant['feasible_shots']:,} valid cardinality outcomes. About {quant['shots_per_feasible']:.2f} shots per feasible draw."),
      (f"{quant['optimum_shots']} optimum hits","0.0521% of all shots. The exploratory energy decoder finds an optimum on 26 of 30 queries.")])
    panels(page(prs,"Generation","Citation and abstention remain bottlenecks"),[
      (f"{classical['correct']}/30 and {trained['correct']}/30","Correct verdicts for weighted classical and trained block retrieval contexts."),
      ("12/32 and 11/35","Submitted citations that match a gold sentence for the reported verdict."),
      ("6/10 per arm","Correct abstentions on insufficient evidence. All six synthetic insufficient controls abstained.")])
    panels(page(prs,"Context controls","A zero-emission baseline limits attribution"),[
      ("0/6 per arm","Plain, normalized, framed and fixture-provenance contexts emitted no marker."),
      ("6/6 Unicode checks","Full-width benign words normalized to ASCII forms."),
      ("Scope","Fixed local fixtures. No estimate of added defense benefit or operational security.")])
    slide=page(prs,"Live demo","Inspect the evidence behind a query")
    slide.shapes.add_picture(str(ROOT/"docs/assets/workbench.png"),Inches(.67),Inches(1.80),height=Inches(4.96))
    caption(slide,"Run the public sample query.\n\nOpen the source and score.\n\nCompare modes, then inspect Evaluation.",
            7.16,2.08,5.25,3.76,23)
    panels(page(prs,"Limitations","What the measured evidence supports"),[
      ("Retrieval","Only one corpus and an inconclusive fixed-pool comparison."),
      ("Hardware","Ideal simulations and a black-box oracle model. No physical device data."),
      ("Generation","Small labeled pilot and assistant-led rationale review. Source index agreement is not entailment.")])
    panels(page(prs,"Conclusion","Keep each claim tied to its measurement"),[
      ("Findings","Trained fidelity reorders candidates. Exact search remains practical at the tested width."),
      ("Reproduce","Use the frozen IDs, per-case results, model hashes and offline evidence checks."),
      ("Questions","Trace any number to its report, raw result and protocol. Replay the workbench locally.")])
    prs.save(OUT/"Q-RAG_Final_Viva.pptx")

if __name__=="__main__":
    main()
