"""NER System: interactive Gradio app for the CoNLL-2003 models.

Run locally:   python app.py                       (artifacts/ next to this file)
Kaggle:        python app.py --share --artifacts /kaggle/working/artifacts
HF Spaces:     app.py is the entry point; set NER_BERT_REPO to a Hub model id for BERT.
"""
from __future__ import annotations

import argparse
import html
import inspect
import json
import os
import tempfile

import gradio as gr
import pandas as pd

import render as R
from ner_core import ENTITY_TYPES, NEREngine

HERE = os.path.dirname(os.path.abspath(__file__))

EXAMPLES = [
    "Mohamed Salah scored twice as Liverpool beat Manchester United 3-1 at Anfield on Sunday, "
    "keeping the Reds top of the Premier League.",
    "The European Central Bank left interest rates unchanged on Thursday, Christine Lagarde told reporters in Frankfurt.",
    "Jordan beat Washington 2-1 in the final, while Michael Jordan watched the game from a hotel in Amman, Jordan.",
    "Researchers from Alexandria University and Microsoft Research presented a new Arabic speech model at a conference in Dubai.",
    "Apple chief executive Tim Cook opened the company's first store in Mumbai, India, on Tuesday.",
    "LONDON 1996-08-30 West Indian all-rounder Phil Simmons took four for 38 on Friday as Leicestershire beat Somerset.",
]

DOC_SAMPLE = (
    "Egypt's government said on Monday it had signed a $2 billion agreement with Siemens to extend the high-speed "
    "railway from Alexandria to Aswan.\n\n"
    "Transport Minister Kamel al-Wazir told reporters in Cairo that the first trains would run in 2027. Siemens "
    "Mobility chief executive Michael Peter said the project would create thousands of jobs in Egypt.\n\n"
    "The deal follows similar contracts in Saudi Arabia and Morocco, where Alstom and Talgo are building new lines. "
    "Analysts at Goldman Sachs said the Suez Canal Economic Zone would benefit most."
)

CSS = """
:root, .dark { --paper:#F2F4F7; --ink:#19212E; --muted:#5B6577; --rule:#D9DEE6; color-scheme: light; }
.gradio-container { max-width: 1240px !important; }
#masthead { padding: 6px 0 4px; }
#masthead h1 { font-family: "Newsreader", Georgia, serif; font-weight: 500; font-size: 2.35rem; line-height: 1.1;
  letter-spacing: -0.01em; margin: 0 0 6px; color: var(--ink); }
#masthead p { font-size: 1.05rem; color: var(--muted); margin: 0; max-width: 70ch; line-height: 1.6; }
#masthead .hl { font-size: 1em; }
.sheet { font-family: "Newsreader", Georgia, serif; font-size: 1.2rem; line-height: 1.9; color: var(--ink);
  background: #fff; border: 1px solid var(--rule); border-left: 3px solid var(--ink); border-radius: 2px;
  padding: 20px 26px; white-space: pre-wrap; word-wrap: break-word; min-height: 150px; }
.sheet.empty { color: var(--muted); font-style: italic; font-size: 1.05rem; }
.doc .sheet { max-height: 520px; overflow-y: auto; font-size: 1.08rem; }
.hl { color: #19212E !important; background-image: linear-gradient(100deg, transparent .4%, var(--hl) 2%, var(--hl) 97.6%, transparent 99.6%);
  background-repeat: no-repeat; background-size: 100% 100%; border-radius: .9em .3em .8em .35em / .6em .4em .6em .4em;
  padding: .02em .3em .07em; margin: 0 -.05em; -webkit-box-decoration-break: clone; box-decoration-break: clone; }
.hl.new { background-size: 0% 100%; animation: stroke .42s cubic-bezier(.2,.7,.3,1) forwards; }
@keyframes stroke { to { background-size: 100% 100%; } }
@media (prefers-reduced-motion: reduce) { .hl.new { animation: none; background-size: 100% 100%; } }
.tag { font-family: "Schibsted Grotesk", sans-serif; font-size: .5em; font-weight: 700; margin-left: .4em;
  vertical-align: .6em; letter-spacing: .02em; white-space: nowrap; }
.redact { background: var(--ink); color: var(--paper); font-family: "Schibsted Grotesk", sans-serif; font-size: .62em;
  font-weight: 600; padding: .2em .7em; border-radius: 3px; letter-spacing: .05em; vertical-align: .12em; }
.legend { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; margin-top: 12px; }
.chips { display: flex; flex-wrap: wrap; gap: 6px; }
.chip { background: var(--hl); color: var(--ink); padding: 3px 11px 4px; border-radius: 999px; font-size: .88rem; }
.meta { display: flex; gap: 14px; color: var(--muted); font-size: .85rem; font-variant-numeric: tabular-nums; }
.cmp { margin-bottom: 20px; }
.cmp-head { display: flex; flex-wrap: wrap; gap: 6px 16px; align-items: baseline; font-size: .88rem; color: var(--muted);
  margin-bottom: 6px; font-variant-numeric: tabular-nums; }
.cmp-head b { color: var(--ink); font-size: 1.05rem; min-width: 96px; }
.cmp .sheet { min-height: 0; padding: 12px 20px; font-size: 1.1rem; }
.bad { color: #C92A2A; font-weight: 600; }
.grid-wrap { overflow-x: auto; padding-bottom: 6px; }
table.grid { border-collapse: separate; border-spacing: 3px; font-size: .76rem; }
.grid thead th { font-family: "Newsreader", Georgia, serif; font-size: 1rem; font-weight: 500; padding: 2px 6px; white-space: nowrap; }
.grid td { padding: 5px 7px; border-radius: 3px; text-align: center; white-space: nowrap; color: var(--ink); }
.grid td.o { color: #B5BCC7; }
.grid td.inv { outline: 2px dashed #C92A2A; outline-offset: -2px; }
.grid th.row { text-align: right; padding-right: 10px; font-weight: 600; white-space: nowrap; }
.note { color: var(--muted); font-size: .88rem; max-width: 80ch; line-height: 1.55; }
.status { color: var(--muted); font-size: .85rem; }
.about { max-width: 78ch; line-height: 1.65; }
table.grid, .grid th, .grid td { border: none !important; }
.grid-wrap { border: none !important; }
.gradio-container .table-wrap td, .gradio-container .table-wrap th, .gradio-container table td, .gradio-container table th {
  font-family: "Schibsted Grotesk", Helvetica, Arial, sans-serif !important; font-variant-numeric: tabular-nums; }
"""

HEAD = ('<link rel="preconnect" href="https://fonts.googleapis.com">'
        '<link href="https://fonts.googleapis.com/css2?family=Newsreader:ital,opsz,wght@0,6..72,400;0,6..72,500;1,6..72,400'
        '&family=Schibsted+Grotesk:wght@400;500;600;700&display=swap" rel="stylesheet">')

def theme():
    t = gr.themes.Base(
        font=[gr.themes.GoogleFont("Schibsted Grotesk"), "Helvetica", "Arial", "sans-serif"],
        font_mono=[gr.themes.GoogleFont("Schibsted Grotesk"), "Helvetica", "sans-serif"],
        primary_hue=gr.themes.colors.slate, neutral_hue=gr.themes.colors.slate, radius_size=gr.themes.sizes.radius_sm,
    ).set(
        body_background_fill="#F2F4F7", body_text_color="#19212E", block_background_fill="#FFFFFF",
        block_border_color="#D9DEE6", block_shadow="none", block_label_text_color="#5B6577",
        input_background_fill="#FFFFFF", input_border_color="#C9D0DA", input_shadow="none",
        button_primary_background_fill="#19212E", button_primary_background_fill_hover="#2C3A52",
        button_primary_text_color="#FFFFFF", button_secondary_background_fill="#FFFFFF",
        button_secondary_border_color="#C9D0DA", color_accent="#19212E", color_accent_soft="#E3E7ED",
        slider_color="#19212E", checkbox_background_color_selected="#19212E",
    )
    # The design is light-only: if the visitor's OS/browser is in dark mode, Gradio would switch to the
    # *_dark values (dark page, light text) and the highlighter marks become unreadable. Copy every light
    # value onto its dark twin so the app looks the same in both modes.
    for k in list(vars(t)):
        if k.endswith("_dark") and hasattr(t, k[: -len("_dark")]):
            setattr(t, k, getattr(t, k[: -len("_dark")]))
    return t


def load_benchmarks():
    with open(os.path.join(HERE, "assets", "benchmarks.json")) as f:
        b = json.load(f)
    summary = pd.DataFrame(b["summary"]).T
    summary.index.name = "model"
    per_entity = pd.DataFrame(b["per_entity_f1"]).T
    return b, summary, per_entity


def build_demo(engine: NEREngine) -> gr.Blocks:
    models = engine.available
    default_model = models[0] if models else None
    labels = engine.labels

    # ---------------------------------------------------------------- handlers
    def highlight(text, model, threshold, redact, prev_keys):
        if not model:
            return R.render_text("", [], empty_msg="No model is loaded."), "", R.entity_table([]), gr.Textbox(visible=False), prev_keys
        r = engine.analyze(text or "", model)
        ents = [e for e in r.entities if e.score >= threshold]
        keys = {(e.text, e.label) for e in ents}
        new = keys - set(map(tuple, prev_keys or []))
        sheet = R.render_text(text or "", ents, redact=redact, new_keys=new)
        leg = R.legend(ents, model, r.latency_ms if r.tokens else None, len(r.tokens) if r.tokens else None)
        hidden = len(r.entities) - len(ents)
        if hidden:
            leg += f'<p class="status">{hidden} low-confidence entit{"y" if hidden == 1 else "ies"} hidden by the threshold.</p>'
        red = gr.Textbox(value=R.redacted_plain(text or "", ents), visible=bool(redact))
        return sheet, leg, R.entity_table(ents), red, [list(k) for k in keys]

    def export(text, model, threshold):
        r = engine.analyze(text or "", model)
        data = {"model": model, "text": text,
                "entities": [vars(e) | {"score": round(e.score, 4)} for e in r.entities if e.score >= threshold]}
        path = os.path.join(tempfile.mkdtemp(), "entities.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        return gr.File(value=path, visible=True)

    def compare(text):
        if not (text or "").strip():
            return R.render_text("", [], empty_msg="Type a sentence to see how each model reads it."), ""
        results = [engine.analyze(text, m) for m in models]
        return R.compare_cards(results), R.token_grid(results)

    def inspect_tokens(text, model):
        r = engine.analyze(text or "", model)
        if not r.tokens:
            return None, ""
        rows = "".join(
            f"<tr><td>{html.escape(t)}</td><td>{tag}</td><td>{r.probs[i].max():.1%}</td></tr>"
            for i, (t, tag) in enumerate(zip(r.tokens, r.tags)))
        return R.prob_heatmap(r, labels), (
            '<p class="note">Each column is one token, each row a tag. Darker cells mean the model puts more probability on '
            "that tag. For BiLSTM-CRF these are true sequence marginals from the forward-backward algorithm, so they already "
            "account for the neighbouring tags.</p>")

    def analyze_doc(file, text, model):
        if file:
            with open(file, encoding="utf-8", errors="ignore") as f:
                text = f.read()
        text = (text or "")[:60000]
        if not text.strip():
            empty = R.render_text("", [], empty_msg="Upload a .txt file or paste an article, then select Analyze document.")
            return empty, None, None, R.entity_table([]), None, None, ""
        ents, latency, n = engine.analyze_document(text, model)
        df = R.entity_table(ents)
        tmp = tempfile.mkdtemp()
        csv_path, json_path = os.path.join(tmp, "entities.csv"), os.path.join(tmp, "entities.json")
        df.to_csv(csv_path, index=False)
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump([vars(e) | {"score": round(e.score, 4)} for e in ents], f, ensure_ascii=False, indent=2)
        status = f'<p class="status">{n} sentences, {len(ents)} entities, {latency / 1000:.2f} s with {model}.</p>'
        return (R.render_text(text, ents), R.top_entities_chart(ents), R.type_mix_chart(ents) if ents else None,
                df, csv_path, json_path, status)

    # ---------------------------------------------------------------- layout
    masthead = (
        '<div id="masthead"><h1>Named Entity Recognition</h1>'
        "<p>Paste any English text and four models trained on CoNLL-2003 mark the "
        + ", ".join(R.mark(w, t, show_tag=False) for w, t in [("people", "PER"), ("organizations", "ORG"), ("locations", "LOC")])
        + " and " + R.mark("other names", "MISC", show_tag=False) + " while you type.</p></div>"
    )

    with gr.Blocks(title="NER System · CoNLL-2003", **_blocks_style()) as demo:
        gr.HTML(masthead)
        if engine.errors:
            gr.HTML('<p class="status">Not loaded: ' + ", ".join(engine.errors) + ". See the About tab.</p>")

        with gr.Tabs():
            # ---- 1. live highlighting
            with gr.Tab("Highlight"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=5, min_width=320):
                        text = gr.Textbox(value=EXAMPLES[0], lines=5, max_lines=16, label="Your text",
                                          placeholder="Type or paste a sentence or a paragraph…", autofocus=True)
                        model = gr.Radio(models, value=default_model, label="Model")
                        threshold = gr.Slider(0, 0.95, value=0.0, step=0.05, label="Hide entities below this confidence")
                        redact = gr.Checkbox(False, label="Redact entities (replace them with their type)")
                        gr.Examples(EXAMPLES, inputs=text, label="Try an example")
                    with gr.Column(scale=7, min_width=360):
                        sheet = gr.HTML()
                        leg = gr.HTML()
                        redacted = gr.Textbox(label="Redacted text", visible=False, lines=3, buttons=["copy"])
                        table = gr.Dataframe(label="Entities", interactive=False, wrap=True)
                        with gr.Row():
                            export_btn = gr.Button("Export entities as JSON", variant="secondary", size="sm")
                            export_file = gr.File(label="entities.json", visible=False, height=60)
                prev = gr.State([])
                ins = [text, model, threshold, redact, prev]
                outs = [sheet, leg, table, redacted, prev]
                for comp in (text, model, threshold, redact):
                    comp.change(highlight, ins, outs, trigger_mode="always_last", show_progress="hidden")
                demo.load(highlight, ins, outs)
                export_btn.click(export, [text, model, threshold], export_file)

            # ---- 2. model comparison
            with gr.Tab("Compare models"):
                gr.Markdown("The same text through every model. The grid below shows the tag each model gives each token, "
                            "so you can see exactly where they disagree.")
                cmp_text = gr.Textbox(value=EXAMPLES[2], lines=3, label="Text to compare")
                cmp_out = gr.HTML()
                grid_out = gr.HTML()
                cmp_text.change(compare, cmp_text, [cmp_out, grid_out], trigger_mode="always_last", show_progress="hidden")
                demo.load(compare, cmp_text, [cmp_out, grid_out])

            # ---- 3. token probabilities
            with gr.Tab("Inspect tokens"):
                with gr.Row():
                    ins_text = gr.Textbox(value="Washington signed the deal with Jordan in Paris , Texas .", lines=2,
                                          label="Sentence", scale=3)
                    ins_model = gr.Radio(models, value=default_model, label="Model", scale=2)
                heat = gr.Plot(label="Tag probabilities per token")
                heat_note = gr.HTML()
                for comp in (ins_text, ins_model):
                    comp.change(inspect_tokens, [ins_text, ins_model], [heat, heat_note], trigger_mode="always_last",
                                show_progress="hidden")
                demo.load(inspect_tokens, [ins_text, ins_model], [heat, heat_note])

            # ---- 4. long documents
            with gr.Tab("Analyze a document"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=4, min_width=300):
                        doc_file = gr.File(label="Upload a .txt file", file_types=[".txt"], type="filepath", height=110)
                        doc_text = gr.Textbox(value=DOC_SAMPLE, lines=10, label="…or paste an article")
                        doc_model = gr.Radio(models, value=default_model, label="Model")
                        doc_btn = gr.Button("Analyze document", variant="primary")
                        doc_status = gr.HTML()
                        with gr.Row():
                            doc_csv = gr.File(label="entities.csv", height=60)
                            doc_json = gr.File(label="entities.json", height=60)
                    with gr.Column(scale=7, min_width=360, elem_classes="doc"):
                        doc_sheet = gr.HTML()
                        doc_mix = gr.Plot(show_label=False)
                        doc_top = gr.Plot(show_label=False)
                doc_table = gr.Dataframe(label="All entities", interactive=False, wrap=True, max_height=320)
                doc_outs = [doc_sheet, doc_top, doc_mix, doc_table, doc_csv, doc_json, doc_status]
                doc_btn.click(analyze_doc, [doc_file, doc_text, doc_model], doc_outs)
                demo.load(analyze_doc, [doc_file, doc_text, doc_model], doc_outs)

            # ---- 5. evaluation results
            with gr.Tab("Benchmarks"):
                b, summary, per_entity = load_benchmarks()
                bench_models = list(summary.index)
                gr.Markdown(f"Entity-level scores from the training notebook ({b['source']}). "
                            "An entity counts as correct only when both its span and its type match the gold label exactly (seqeval).")
                with gr.Row():
                    gr.Plot(R.per_entity_chart(per_entity, bench_models), show_label=False)
                    gr.Plot(R.speed_accuracy_chart(summary), show_label=False)
                with gr.Row():
                    gr.Plot(R.invalid_chart(b["invalid_transitions"]), show_label=False)
                    gr.Plot(R.error_chart(b["errors"]), show_label=False)
                show = summary.reset_index()
                fmt = {"params (M)": "{:.2f}", "train time (min)": "{:.1f}", "inference (sent/s)": "{:,.0f}"}
                for c in show.columns[1:]:
                    show[c] = show[c].map(lambda v, f=fmt.get(c, "{:.4f}"): f.format(v))
                gr.Dataframe(show, label="Summary", interactive=False)

            # ---- 6. about
            with gr.Tab("About"):
                gr.Markdown(ABOUT.format(models=", ".join(models) or "none", device=engine.device,
                                         errors="".join(f"\n* **{k}** not loaded: `{v[:200]}`" for k, v in engine.errors.items())
                                         or "\n* All models loaded."), elem_classes="about")
    return demo


ABOUT = """
### How it works
Text is split into CoNLL-style tokens, tagged with the **IOB2** scheme (`B-PER`, `I-PER`, `O`, …) and the tags are
turned back into character spans on your original text.

| Model | Encoder | Output layer |
|---|---|---|
| LSTM | GloVe 100d + character CNN, left-to-right LSTM | softmax per token |
| BiLSTM | same, bidirectional | softmax per token |
| BiLSTM-CRF | same, bidirectional | linear-chain CRF (Viterbi decoding) |
| BERT | `bert-base-cased`, fine-tuned with HuggingFace `Trainer` | softmax per token |

The three recurrent models and the CRF are written from scratch in PyTorch. Unknown words are handled by the
character CNN; BERT handles them with WordPiece sub-words (the first sub-token of each word carries its label).

**Confidence** is the mean probability of an entity's tags. For BiLSTM-CRF it comes from the CRF marginals
(forward-backward), for the others from the softmax.

### Limitations
CoNLL-2003 is Reuters news from 1996, so the models know 1990s names best and can miss newer ones. They only cover
four entity types and English text, and type errors between ORG and LOC are common when a place name stands for a
team or a government.

### This session
* Models: {models}
* Device: {device}{errors}
"""


def _supports(fn, name):
    return name in inspect.signature(fn).parameters


# Light-only design: if the browser asks for dark mode, reload once with ?__theme=light.
FORCE_LIGHT = """() => {
  const u = new URL(window.location.href);
  if (u.searchParams.get('__theme') !== 'light') { u.searchParams.set('__theme', 'light'); window.location.replace(u.href); }
}"""


def _style_kwargs():
    return {"theme": theme(), "css": CSS, "head": HEAD, "js": FORCE_LIGHT}


def _blocks_style():  # Gradio < 6 takes styling in Blocks()
    return {} if _supports(gr.Blocks.launch, "css") else _style_kwargs()


def _launch_style():  # Gradio >= 6 takes it in launch()
    return _style_kwargs() if _supports(gr.Blocks.launch, "css") else {}


def run(artifacts=None, share=False, port=None, bert_repo=None, **launch_kw):
    engine = NEREngine.from_artifacts(artifacts, bert_source=bert_repo)
    print("Loaded models:", engine.available, "| device:", engine.device)
    for k, v in engine.errors.items():
        print(f"  ! {k} not loaded: {v[:200]}")
    demo = build_demo(engine)
    demo.launch(share=share, server_port=port, **_launch_style(), **launch_kw)
    return demo


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="NER System Gradio app")
    p.add_argument("--artifacts", default=None, help="folder with vocab.json, *.pt and bert-ner/")
    p.add_argument("--bert-repo", default=None, help="HF Hub model id or local folder for the fine-tuned BERT")
    p.add_argument("--share", action="store_true", help="create a public gradio.live link (Kaggle / Colab)")
    p.add_argument("--port", type=int, default=None)
    a, _ = p.parse_known_args()
    run(a.artifacts, a.share, a.port, a.bert_repo)