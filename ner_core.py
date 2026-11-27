"""Model loading and inference for the NER System app.

Re-creates the exact architectures trained in notebooks/ner_conll2003.ipynb
(Char-CNN + LSTM / BiLSTM / BiLSTM-CRF built from scratch, fine-tuned BERT) and
exposes one interface for all of them:

    engine = NEREngine.from_artifacts("artifacts")
    result = engine.analyze("Mohamed Salah plays for Liverpool.", "BERT")
    result.entities  ->  [Entity(text="Mohamed Salah", label="PER", start=0, end=13, score=0.99), ...]
"""
from __future__ import annotations

import glob
import json
import os
import re
import time
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

LABELS = ["O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC", "B-MISC", "I-MISC"]
ENTITY_TYPES = ["PER", "ORG", "LOC", "MISC"]
RNN_FILES = {"LSTM": "lstm.pt", "BiLSTM": "bilstm.pt", "BiLSTM-CRF": "bilstm-crf.pt"}
MODEL_ORDER = ["BERT", "BiLSTM-CRF", "BiLSTM", "LSTM"]

# CoNLL-style tokenization that keeps character offsets: "U.S." stays one token,
# punctuation is split off, hyphenated words stay together.
TOKEN_RE = re.compile(r"(?:[A-Za-z]\.){2,}|\w+(?:[-'’]\w+)*|[^\w\s]")
SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[\"'“A-Z0-9])|\n+")


def tokenize(text: str):
    matches = list(TOKEN_RE.finditer(text))
    return [m.group() for m in matches], [m.span() for m in matches]


def split_sentences(text: str):
    """Return (start, end) character spans of sentences (keeps offsets into the original text)."""
    spans, start = [], 0
    for m in SENT_RE.finditer(text):
        if text[start:m.start()].strip():
            spans.append((start, m.start()))
        start = m.end()
    if text[start:].strip():
        spans.append((start, len(text)))
    return spans


def get_entities(tags):
    """IOB2 -> [(type, start_tok, end_tok)], conlleval-compatible (a stray I-X opens an entity)."""
    ents, typ, start = [], None, None
    for i, t in enumerate(list(tags) + ["O"]):
        boundary = t == "O" or t.startswith("B-") or (t.startswith("I-") and t[2:] != typ)
        if boundary and typ is not None:
            ents.append((typ, start, i - 1))
            typ = None
        if t != "O" and (t.startswith("B-") or typ is None):
            typ, start = t[2:], i
    return ents


def invalid_transitions(tags):
    """Indices of I-X tags that do not continue an entity of type X (ill-formed IOB2)."""
    bad, prev = [], "O"
    for i, t in enumerate(tags):
        if t.startswith("I-") and (prev == "O" or prev[2:] != t[2:]):
            bad.append(i)
        prev = t
    return bad


# --------------------------------------------------------------------------- models (from scratch)
class CharCNN(nn.Module):
    def __init__(self, n_chars, emb_dim, n_filters, kernel):
        super().__init__()
        self.emb = nn.Embedding(n_chars, emb_dim, padding_idx=0)
        self.conv = nn.Conv1d(emb_dim, n_filters, kernel, padding=kernel // 2)

    def forward(self, chars):
        B, T, W = chars.shape
        flat = chars.view(B * T, W)
        x = self.conv(self.emb(flat).transpose(1, 2))
        x = x.masked_fill((flat == 0).unsqueeze(1), -1e4).max(dim=2).values
        x = x.masked_fill(x <= -1e3, 0.0)
        return x.view(B, T, -1)


class CRF(nn.Module):
    def __init__(self, n_tags):
        super().__init__()
        self.n_tags = n_tags
        self.trans = nn.Parameter(torch.zeros(n_tags, n_tags))
        self.start = nn.Parameter(torch.zeros(n_tags))
        self.end = nn.Parameter(torch.zeros(n_tags))

    def log_partition(self, em, mask):
        alpha = self.start.unsqueeze(0) + em[:, 0]
        for t in range(1, em.size(1)):
            nxt = torch.logsumexp(alpha.unsqueeze(2) + self.trans.unsqueeze(0), dim=1) + em[:, t]
            alpha = torch.where(mask[:, t].unsqueeze(1), nxt, alpha)
        return torch.logsumexp(alpha + self.end.unsqueeze(0), dim=1)

    def marginals(self, em, mask):
        """P(y_t = k | x) for every token: the gradient of log Z w.r.t. the emissions (forward-backward)."""
        with torch.enable_grad():
            em = em.detach().requires_grad_(True)
            log_z = self.log_partition(em, mask).sum()
            (grad,) = torch.autograd.grad(log_z, em)
        return grad

    @torch.no_grad()
    def viterbi(self, em, mask):
        score = self.start.unsqueeze(0) + em[:, 0]
        history = []
        for t in range(1, em.size(1)):
            best, idx = (score.unsqueeze(2) + self.trans.unsqueeze(0)).max(dim=1)
            score = torch.where(mask[:, t].unsqueeze(1), best + em[:, t], score)
            history.append(idx)
        score = score + self.end.unsqueeze(0)
        lengths = mask.long().sum(1).tolist()
        best_last = score.argmax(1).tolist()
        hist = torch.stack(history).cpu().numpy() if history else None
        paths = []
        for b, L in enumerate(lengths):
            tag = best_last[b]
            path = [tag]
            for t in range(L - 2, -1, -1):
                tag = int(hist[t, b, tag])
                path.append(tag)
            paths.append(path[::-1])
        return paths


class RNNTagger(nn.Module):
    def __init__(self, vocab_size, emb_dim, n_chars, n_tags, cfg, bidirectional=True, use_crf=False):
        super().__init__()
        self.bidirectional, self.use_crf = bidirectional, use_crf
        self.word_emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.char_cnn = CharCNN(n_chars, cfg["char_emb_dim"], cfg["char_filters"], cfg["char_kernel"])
        self.drop = nn.Dropout(cfg["dropout"])
        self.lstm = nn.LSTM(emb_dim + cfg["char_filters"], cfg["hidden"], batch_first=True, bidirectional=bidirectional)
        self.fc = nn.Linear(cfg["hidden"] * (2 if bidirectional else 1), n_tags)
        self.crf = CRF(n_tags) if use_crf else None

    def emissions(self, words, chars, lengths):
        x = torch.cat([self.word_emb(words), self.char_cnn(chars)], dim=-1)
        x = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.lstm(x)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=words.size(1))
        return self.fc(out)


# --------------------------------------------------------------------------- results
@dataclass
class Entity:
    text: str
    label: str
    start: int          # character offsets in the analysed text
    end: int
    score: float        # mean probability of the entity's tags


@dataclass
class Analysis:
    text: str
    model: str
    tokens: list
    offsets: list
    tags: list
    probs: np.ndarray            # (n_tokens, n_labels) per-token label distribution
    entities: list = field(default_factory=list)
    latency_ms: float = 0.0

    @property
    def invalid(self):
        return invalid_transitions(self.tags)


# --------------------------------------------------------------------------- engine
def find_artifacts(explicit=None):
    candidates = [explicit, os.environ.get("NER_ARTIFACTS"), "artifacts", "/kaggle/working/artifacts"]
    candidates += sorted(glob.glob("/kaggle/input/**/artifacts", recursive=True))
    for c in candidates:
        if c and os.path.isfile(os.path.join(c, "vocab.json")):
            return c
    raise FileNotFoundError(
        "No artifacts folder with vocab.json found. Copy the notebook's /kaggle/working/artifacts here, "
        "or pass --artifacts / set NER_ARTIFACTS.")


class NEREngine:
    def __init__(self, art_dir, device=None, bert_source=None):
        self.art_dir = art_dir
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        with open(os.path.join(art_dir, "vocab.json")) as f:
            v = json.load(f)
        self.word2idx, self.char2idx, self.cfg = v["word2idx"], v["char2idx"], v["cfg"]
        self.labels = v.get("labels", LABELS)
        self.models, self.errors = {}, {}

        for name, fn in RNN_FILES.items():
            path = os.path.join(art_dir, fn)
            try:
                ck = torch.load(path, map_location="cpu", weights_only=False)
                m = RNNTagger(ck["vocab_size"], ck["emb_dim"], len(self.char2idx), len(self.labels), self.cfg,
                              ck["bidirectional"], ck["use_crf"])
                m.load_state_dict(ck["state_dict"])
                self.models[name] = m.to(self.device).eval()
            except Exception as e:  # keep the app usable with whatever models exist
                self.errors[name] = f"{type(e).__name__}: {e}"

        src = bert_source or os.environ.get("NER_BERT_REPO") or os.path.join(art_dir, "bert-ner")
        try:
            if src == os.path.join(art_dir, "bert-ner") and not os.path.isfile(os.path.join(src, "config.json")):
                raise FileNotFoundError(
                    f"{src} is missing or incomplete (needs config.json, model.safetensors and the tokenizer files). "
                    "Copy artifacts/bert-ner from the Kaggle notebook output, or set NER_BERT_REPO to a Hub model id.")
            from transformers import AutoModelForTokenClassification, AutoTokenizer
            self.bert_tok = AutoTokenizer.from_pretrained(src)
            self.models["BERT"] = AutoModelForTokenClassification.from_pretrained(src).to(self.device).eval()
        except Exception as e:
            self.errors["BERT"] = f"{type(e).__name__}: {e}"

        for name in self.models:                 # warm-up: first call pays for kernel selection / lazy init
            self.analyze("Warm up in Cairo .", name)

    @classmethod
    def from_artifacts(cls, art_dir=None, **kw):
        return cls(find_artifacts(art_dir), **kw)

    @property
    def available(self):
        return [m for m in MODEL_ORDER if m in self.models]

    # ---- per-model token prediction -------------------------------------------------------------
    @torch.no_grad()
    def _predict_rnn(self, model, words):
        max_len = self.cfg.get("max_word_len", 20)
        w = torch.tensor([[self.word2idx.get(t.lower(), 1) for t in words]])
        cl = [[self.char2idx.get(ch, 1) for ch in t[:max_len]] or [1] for t in words]
        W = max(len(c) for c in cl)
        chars = torch.zeros(1, len(words), W, dtype=torch.long)
        for j, c in enumerate(cl):
            chars[0, j, :len(c)] = torch.tensor(c)
        lengths = torch.tensor([len(words)])
        mask = torch.ones(1, len(words), dtype=torch.bool)
        w, chars, mask = w.to(self.device), chars.to(self.device), mask.to(self.device)
        em = model.emissions(w, chars, lengths)
        if model.use_crf:
            ids = model.crf.viterbi(em, mask)[0]
            probs = model.crf.marginals(em, mask)[0]
        else:
            probs = F.softmax(em, -1)[0]
            ids = probs.argmax(-1).tolist()
        return [self.labels[i] for i in ids], probs.cpu().numpy()

    @torch.no_grad()
    def _predict_bert(self, words):
        m = self.models["BERT"]
        enc = self.bert_tok(words, is_split_into_words=True, truncation=True, max_length=512, return_tensors="pt")
        logits = m(**{k: v.to(self.device) for k, v in enc.items()}).logits[0]
        sub_probs = F.softmax(logits.float(), -1).cpu().numpy()
        id2label = {int(k): v for k, v in m.config.id2label.items()}
        order = [id2label[i] for i in range(len(id2label))]
        perm = [order.index(l) for l in self.labels]           # align columns with self.labels
        probs = np.zeros((len(words), len(self.labels)), dtype=np.float32)
        probs[:, 0] = 1.0                                        # words cut by truncation -> O
        seen = set()
        for i, wid in enumerate(enc.word_ids()):
            if wid is not None and wid not in seen:              # first sub-token represents the word
                probs[wid] = sub_probs[i][perm]
                seen.add(wid)
        return [self.labels[int(i)] for i in probs.argmax(-1)], probs

    # ---- public API -----------------------------------------------------------------------------
    def analyze(self, text: str, model_name: str) -> Analysis:
        words, offsets = tokenize(text)
        if not words:
            return Analysis(text, model_name, [], [], [], np.zeros((0, len(self.labels))))
        t0 = time.perf_counter()
        if model_name == "BERT":
            tags, probs = self._predict_bert(words)
        else:
            tags, probs = self._predict_rnn(self.models[model_name], words)
        latency = (time.perf_counter() - t0) * 1000
        ents = []
        for typ, s, e in get_entities(tags):
            score = float(np.mean([probs[i, self.labels.index(tags[i])] for i in range(s, e + 1)]))
            a, b = offsets[s][0], offsets[e][1]
            ents.append(Entity(text[a:b], typ, a, b, score))
        return Analysis(text, model_name, words, offsets, tags, probs, ents, latency)

    def analyze_document(self, text: str, model_name: str, max_sentences=400):
        """Sentence-by-sentence analysis of a long text; entity offsets refer to the full text."""
        entities, latency, n = [], 0.0, 0
        for a, b in split_sentences(text)[:max_sentences]:
            r = self.analyze(text[a:b], model_name)
            latency += r.latency_ms
            n += 1
            entities += [Entity(e.text, e.label, e.start + a, e.end + a, e.score) for e in r.entities]
        return entities, latency, n