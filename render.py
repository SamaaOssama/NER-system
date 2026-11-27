"""HTML rendering (highlighter marks, token grid) and Plotly charts for the NER System app."""
from __future__ import annotations

import html
from collections import Counter

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from ner_core import ENTITY_TYPES, get_entities, invalid_transitions

# Highlighter inks (text backgrounds) and their deeper "pen" versions (labels, charts).
INK = {"PER": (255, 143, 177), "ORG": (124, 200, 255), "LOC": (142, 234, 138), "MISC": (255, 225, 90)}
PEN = {"PER": "#C2255C", "ORG": "#1864AB", "LOC": "#2B8A3E", "MISC": "#A86A00"}
NAMES = {"PER": "Person", "ORG": "Organization", "LOC": "Location", "MISC": "Other name"}
MODEL_PEN = {"LSTM": "#A3ABB8", "BiLSTM": "#6B7689", "BiLSTM-CRF": "#1F2A3D", "BERT": "#C2255C"}
FONT = "Schibsted Grotesk, Helvetica, Arial, sans-serif"


def _rgba(label, alpha):
    r, g, b = INK.get(label, (220, 220, 220))
    return f"rgba({r},{g},{b},{alpha:.2f})"


def mark(text, label, score=None, new=False, show_tag=True):
    alpha = 0.95 if score is None else 0.35 + 0.6 * score
    tip = f"{NAMES.get(label, label)}" + (f", {score:.0%} confident" if score is not None else "")
    pct = f" {score:.0%}" if score is not None else ""
    cls = "hl new" if new else "hl"
    tag = f'<sup class="tag" style="color:{PEN.get(label, "#333")}">{label}{pct}</sup>' if show_tag else ""
    return (f'<span class="{cls}" style="--hl:{_rgba(label, alpha)}" title="{html.escape(tip)}">'
            f'{html.escape(text)}{tag}</span>')


def render_text(text, entities, redact=False, new_keys=frozenset(), empty_msg=None):
    if not text.strip():
        return f'<div class="sheet empty">{empty_msg or "Start typing, or pick an example, and the entities will be marked here."}</div>'
    out, cur = [], 0
    for e in sorted(entities, key=lambda e: e.start):
        out.append(html.escape(text[cur:e.start]))
        if redact:
            out.append(f'<span class="redact" title="{NAMES[e.label]} hidden">{e.label}</span>')
        else:
            out.append(mark(text[e.start:e.end], e.label, e.score, (e.text, e.label) in new_keys))
        cur = e.end
    out.append(html.escape(text[cur:]))
    return f'<div class="sheet">{"".join(out)}</div>'


def legend(entities, model=None, latency_ms=None, n_tokens=None):
    counts = Counter(e.label for e in entities)
    chips = "".join(
        f'<span class="chip" style="--hl:{_rgba(t, .9)}"><b>{counts.get(t, 0)}</b> {NAMES[t]}</span>' for t in ENTITY_TYPES)
    meta = []
    if model:
        meta.append(f"<span>{html.escape(model)}</span>")
    if n_tokens is not None:
        meta.append(f"<span>{n_tokens} tokens</span>")
    if latency_ms is not None:
        meta.append(f"<span>{latency_ms:.0f} ms</span>")
    return f'<div class="legend"><div class="chips">{chips}</div><div class="meta">{"".join(meta)}</div></div>'


def redacted_plain(text, entities):
    out, cur = [], 0
    for e in sorted(entities, key=lambda e: e.start):
        out += [text[cur:e.start], f"[{e.label}]"]
        cur = e.end
    out.append(text[cur:])
    return "".join(out)


def entity_table(entities):
    return pd.DataFrame([{"Entity": e.text, "Type": NAMES[e.label], "Confidence": round(e.score, 3),
                          "Characters": f"{e.start}–{e.end}"} for e in entities],
                        columns=["Entity", "Type", "Confidence", "Characters"])


# --------------------------------------------------------------------------- model comparison
def compare_cards(results):
    """One highlighted sheet per model plus its stats."""
    keysets = {r.model: {(e.start, e.end, e.label) for e in r.entities} for r in results}
    votes = Counter(k for s in keysets.values() for k in s)
    consensus = {k for k, v in votes.items() if v > len(results) / 2}
    blocks = []
    for r in results:
        s = keysets[r.model]
        agree = len(s & consensus) / max(1, len(s | consensus)) if (s or consensus) else 1.0
        bad = len(r.invalid)
        warn = f'<span class="bad">{bad} broken span{"s" if bad != 1 else ""}</span>' if bad else "<span>well-formed spans</span>"
        blocks.append(
            f'<div class="cmp"><div class="cmp-head"><b>{r.model}</b><span>{len(r.entities)} entit{"y" if len(r.entities) == 1 else "ies"}</span>'
            f'<span>{agree:.0%} agreement with majority</span><span>{r.latency_ms:.0f} ms</span>{warn}</div>'
            f'{render_text(r.text, r.entities)}</div>')
    return "".join(blocks)


def token_grid(results):
    """Tokens as columns, models as rows; invalid I- transitions are outlined."""
    if not results or not results[0].tokens:
        return ""
    toks = results[0].tokens
    head = "".join(f"<th>{html.escape(t)}</th>" for t in toks)
    rows = []
    for r in results:
        bad = set(invalid_transitions(r.tags))
        cells = []
        for i, t in enumerate(r.tags):
            if t == "O":
                cells.append('<td class="o">·</td>')
            else:
                cls = "inv" if i in bad else ""
                title = "Invalid: I- tag without a matching B-/I- before it" if i in bad else t
                cells.append(f'<td class="{cls}" style="background:{_rgba(t[2:], .85)}" title="{title}">{t}</td>')
        rows.append(f"<tr><th class='row'>{r.model}</th>{''.join(cells)}</tr>")
    return (f'<div class="grid-wrap"><table class="grid"><thead><tr><th></th>{head}</tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div>'
            '<p class="note">Outlined cells are ill-formed tags: an <code>I-</code> tag that does not continue an entity of the same type. '
            'Softmax models choose each tag on its own and can produce these; the CRF scores the whole sequence and avoids them.</p>')


# --------------------------------------------------------------------------- charts
def _layout(fig, title, height=380):
    fig.update_layout(
        title=dict(text=title, x=0, xanchor="left", font=dict(size=16, family=FONT, color="#19212E")),
        font=dict(family=FONT, size=12, color="#3A4456"), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=10, t=60, b=10), height=height,
        legend=dict(orientation="h", yanchor="top", y=-0.16, xanchor="left", x=0, title=None),
        hoverlabel=dict(font_family=FONT))
    fig.update_xaxes(showgrid=False, linecolor="#C9D0DA")
    fig.update_yaxes(gridcolor="#E3E7ED", zeroline=False)
    return fig


def prob_heatmap(analysis, labels):
    if not analysis.tokens:
        return None
    P = analysis.probs.T                                    # (labels, tokens)
    n = len(analysis.tokens)
    conf = analysis.probs.max(1)
    worst = int(conf.argmin())
    fig = go.Figure(go.Heatmap(
        z=P, x=list(range(n)), y=labels, zmin=0, zmax=1,
        colorscale=[[0, "#FFFFFF"], [0.5, "#9DB4D3"], [1, "#1F2A3D"]],
        hovertemplate="token: %{customdata}<br>label: %{y}<br>p = %{z:.3f}<extra></extra>",
        customdata=np.array([analysis.tokens] * len(labels)), colorbar=dict(title="p", thickness=10)))
    fig.update_xaxes(tickmode="array", tickvals=list(range(n)), ticktext=analysis.tokens, tickangle=-40)
    fig.update_yaxes(autorange="reversed")
    title = (f"Least certain token is “{analysis.tokens[worst]}”, only {conf[worst]:.0%} sure of "
             f"{labels[int(analysis.probs[worst].argmax())]}")
    return _layout(fig, title, height=360)


def top_entities_chart(entities, k=15):
    if not entities:
        return None
    c = Counter((e.text, e.label) for e in entities)
    top = c.most_common(k)[::-1]
    fig = go.Figure(go.Bar(
        x=[n for _, n in top], y=[f"{t}  ({l})" for (t, l), _ in top], orientation="h",
        marker_color=[PEN[l] for (_, l), _ in top],
        customdata=[NAMES[l] for (_, l), _ in top],
        hovertemplate="%{y}, %{customdata}: %{x} mentions<extra></extra>"))
    (t0, l0), n0 = top[-1]
    fig.update_xaxes(title="mentions", dtick=1 if n0 <= 10 else None)
    return _layout(fig, f"{len(c)} distinct entities; most mentioned is {t0} ({n0}×)", height=max(300, 26 * len(top) + 90))


def type_mix_chart(entities):
    c = Counter(e.label for e in entities)
    total = sum(c.values()) or 1
    fig = go.Figure()
    for t in ENTITY_TYPES:
        fig.add_bar(x=[c.get(t, 0) / total], y=[""], orientation="h", name=NAMES[t], marker_color=PEN[t],
                    hovertemplate=f"{NAMES[t]}: {c.get(t, 0)} (%{{x:.0%}})<extra></extra>")
    fig.update_layout(barmode="stack")
    fig.update_xaxes(tickformat=".0%", range=[0, 1])
    top = max(ENTITY_TYPES, key=lambda t: c.get(t, 0))
    return _layout(fig, f"{NAMES[top]}s make up {c.get(top, 0) / total:.0%} of all entities", height=190)


def per_entity_chart(per_entity: pd.DataFrame, models):
    fig = go.Figure()
    for m in models:
        fig.add_bar(name=m, x=[NAMES[t] for t in ENTITY_TYPES], y=[per_entity.loc[t, m] for t in ENTITY_TYPES],
                    marker_color=MODEL_PEN.get(m), text=[f"{per_entity.loc[t, m]:.3f}" for t in ENTITY_TYPES],
                    textposition="outside", textfont=dict(size=9), cliponaxis=False, hovertemplate=f"{m}<br>%{{x}}: F1 %{{y:.4f}}<extra></extra>")
    winners = {t: per_entity.loc[t, models].astype(float).idxmax() for t in ENTITY_TYPES}
    odd = [t for t in ENTITY_TYPES if winners[t] != max(set(winners.values()), key=list(winners.values()).count)]
    main = max(set(winners.values()), key=list(winners.values()).count)
    n_main = sum(w == main for w in winners.values())
    title = f"{main} leads on {n_main} of {len(ENTITY_TYPES)} entity types" + (
        f", {winners[odd[0]]} on {NAMES[odd[0]].lower()}s" if odd else "")
    fig.update_layout(barmode="group", bargap=0.25)
    fig.update_yaxes(range=[0, 1.08], title="test F1")
    return _layout(fig, title, height=440)


def speed_accuracy_chart(summary: pd.DataFrame):
    fig = go.Figure()
    for m, row in summary.iterrows():
        fig.add_scatter(x=[row["inference (sent/s)"]], y=[row["test F1"]], mode="markers+text", name=m,
                        marker=dict(size=10 + 6 * np.log2(1 + row["params (M)"]), color=MODEL_PEN.get(m), line=dict(width=0)),
                        text=[f"{m} ({row['params (M)']:.1f}M)"],
                        textposition={"BiLSTM": "bottom center", "BiLSTM-CRF": "top left", "LSTM": "top center"}.get(m, "middle right"),
                        hovertemplate=f"{m}<br>test F1 %{{y:.4f}}<br>%{{x:,.0f}} sentences/s<br>{row['params (M)']:.1f}M params<extra></extra>")
    fig.update_xaxes(type="log", title="inference speed, sentences per second (log scale)",
                     tickvals=[200, 500, 1000, 2000, 5000, 10000], ticktext=["200", "500", "1k", "2k", "5k", "10k"],
                     range=[np.log10(150), np.log10(12000)])
    fig.update_yaxes(title="test F1")
    title = "Accuracy vs speed"
    if {"BERT", "BiLSTM-CRF"} <= set(summary.index):
        b, c = summary.loc["BERT"], summary.loc["BiLSTM-CRF"]
        title = (f"BiLSTM-CRF is {(b['test F1'] - c['test F1']) * 100:.2f} F1 points behind BERT "
                 f"at {c['inference (sent/s)'] / b['inference (sent/s)']:.0f}× the speed")
    fig.update_layout(showlegend=False)
    return _layout(fig, title, height=420)


def invalid_chart(invalid: dict):
    models = list(invalid)
    fig = go.Figure(go.Bar(x=models, y=[invalid[m] for m in models], marker_color=[MODEL_PEN.get(m) for m in models],
                           text=[invalid[m] for m in models], textposition="outside",
                           hovertemplate="%{x}: %{y} ill-formed I- tags<extra></extra>"))
    fig.update_yaxes(title="ill-formed I- tags on the test set", range=[0, max(invalid.values()) * 1.18])
    title = "Broken entity spans per model"
    if {"BiLSTM", "BiLSTM-CRF"} <= set(models):
        title = f"Adding a CRF cuts broken spans from {invalid['BiLSTM']} to {invalid['BiLSTM-CRF']}"
    return _layout(fig, title, height=360)


def error_chart(errors: dict):
    cats = ["boundary error", "type error", "type + boundary error", "missed", "spurious"]
    pens = ["#C2255C", "#1864AB", "#7048E8", "#868E96", "#E8590C"]
    models = list(errors)
    fig = go.Figure()
    for c, col in zip(cats, pens):
        fig.add_bar(name=c, y=models, x=[errors[m][c] for m in models], orientation="h", marker_color=col,
                    hovertemplate=f"%{{y}}<br>{c}: %{{x}}<extra></extra>")
    fig.update_layout(barmode="stack")
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title="entities (test set)")
    best = min(models, key=lambda m: sum(errors[m][c] for c in cats))
    fig = _layout(fig, f"{best} makes the fewest entity errors overall", height=400)
    fig.update_layout(legend=dict(y=-0.3))
    return fig
