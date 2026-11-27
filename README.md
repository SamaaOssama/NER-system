# Named Entity Recognition on CoNLL-2003

Four sequence-labeling models (LSTM, BiLSTM and BiLSTM-CRF built from scratch in PyTorch, plus a fine-tuned BERT) that
find **people, organizations, locations and other names** in English text. An interactive Gradio app highlights the
entities as you type.

![Live highlighting](assets/screenshots/highlight.png)

## Results

CoNLL-2003 test set: 3,453 sentences, 5,648 entities. The scores are entity-level, computed with seqeval: an entity
counts only if both its span and its type are exactly right.

| Model | Test P | Test R | **Test F1** | Strict F1 | Params | Inference (sent/s, T4) |
|---|---|---|---|---|---|---|
| LSTM | 0.7907 | 0.8369 | 0.8132 | 0.8337 | 2.85M | 4,002 |
| BiLSTM | 0.8864 | 0.8962 | 0.8913 | 0.8962 | 3.13M | 4,002 |
| BiLSTM-CRF | 0.9016 | 0.9040 | 0.9028 | 0.9030 | 3.13M | 3,586 |
| BERT (bert-base-cased) | 0.9024 | 0.9203 | **0.9113** | **0.9145** | 107.7M | 383 |

| F1 per entity | LSTM | BiLSTM | BiLSTM-CRF | BERT |
|---|---|---|---|---|
| PER | 0.922 | 0.949 | 0.955 | **0.962** |
| ORG | 0.718 | 0.854 | 0.875 | **0.893** |
| LOC | 0.849 | 0.910 | 0.918 | **0.933** |
| MISC | 0.704 | 0.801 | **0.814** | 0.792 |

**What the CRF adds.** With the same encoder, the CRF layer:
* cuts ill-formed tags (an `I-X` with no `B-X` before it) from **78 to 2**,
* reduces boundary errors from 196 to 162,
* improves F1 on entities of 3+ tokens by 2.3 points.

The learned transition matrix gives invalid moves into `I-X` a mean score of −2.01, and valid ones +1.17.

**BERT vs BiLSTM-CRF.** BERT is only 0.85 F1 points better, with ~34× the parameters and ~9× slower inference.

## The app

| Tab | What it does |
|---|---|
| **Highlight** | Live highlighting while you type. Choose any of the four models. Each entity shows its confidence. You can hide low-confidence entities, redact entities (`[PER]`, `[ORG]`, …) for anonymisation, and export the results as JSON. |
| **Compare models** | The same text through all four models side by side: agreement with the majority, latency, and a token-by-tag grid that outlines ill-formed spans. This makes the CRF's effect visible. |
| **Inspect tokens** | A heatmap of the probability each model gives every tag for every token. For BiLSTM-CRF these are exact sequence marginals (forward-backward, computed as the gradient of log Z). |
| **Analyze a document** | Upload a `.txt` file or paste an article. The app tags it sentence by sentence and shows the most mentioned entities and the entity mix. You can download the entities as CSV or JSON. |
| **Benchmarks** | Interactive charts of the evaluation results: per-entity F1, accuracy vs speed, broken spans per model, and the error breakdown. |

| | |
|---|---|
| ![Compare models](assets/screenshots/compare.png) | ![Benchmarks](assets/screenshots/benchmarks.png) |

## How it works

```
word ─► GloVe 100d ──────────────┐
                                 ├─► LSTM / BiLSTM ─► Linear ─► softmax per token   (LSTM, BiLSTM)
chars ─► char embedding ─► CNN ──┘                          └─► CRF + Viterbi        (BiLSTM-CRF)

words ─► WordPiece ─► BERT-base-cased ─► Linear ─► softmax (first sub-token of each word)   (BERT)
```

* **Labels:** the IOB2 scheme (`B-PER`, `I-PER`, `B-ORG`, …, `O`). Predicted tags are converted back into character
  spans on the original text.
* **Out-of-vocabulary words:** the character CNN handles them for the recurrent models (plus 5% word dropout during
  training), and WordPiece sub-words handle them for BERT.
* **CRF:** written from scratch. The forward algorithm computes the partition function, Viterbi decodes, and both
  are checked against brute-force enumeration in the notebook.
* **Training:** Adam with early stopping on dev F1 for the RNNs. BERT is trained with HuggingFace `Trainer`
  (4 epochs, lr 3e-5, fp16).

The full pipeline (EDA, IOB validation, OOV analysis, training, evaluation and the CRF analysis) is in
[`notebooks/ner_conll2003.ipynb`](notebooks/ner_conll2003.ipynb).

## Run it

### 1. Get the trained models
Run the training notebook on Kaggle (GPU, Internet on). Then copy the contents of `/kaggle/working/artifacts/`
into `artifacts/` (see [`artifacts/README.md`](artifacts/README.md)).

### 2a. Locally
```bash
pip install -r requirements.txt
python app.py                       # http://127.0.0.1:7860
python app.py --share               # also creates a public gradio.live link
```

### 2b. On Kaggle
Open [`notebooks/launch_app_on_kaggle.ipynb`](notebooks/launch_app_on_kaggle.ipynb) on Kaggle and add the training
notebook's output as an input. Run all cells: the last one prints a public link.

### 2c. On Hugging Face Spaces (permanent link)
The BERT weights (~430 MB) are too large for GitHub, so host them on the Hub:
```bash
huggingface-cli login
python scripts/push_bert_to_hub.py --repo <hf-username>/bert-base-cased-conll2003-ner
```
Then:
1. Create a **Gradio** Space.
2. Push this repository to it (including `artifacts/` without `bert-ner/`).
3. In the Space settings, add the variable `NER_BERT_REPO = <hf-username>/bert-base-cased-conll2003-ner`.

## Project structure
```
├── app.py                  Gradio UI (tabs, events, styling)
├── ner_core.py             model definitions, artifact loading, inference, CRF marginals
├── render.py               highlighted-text HTML, token grid, Plotly charts
├── assets/benchmarks.json  evaluation results shown in the Benchmarks tab
├── artifacts/              trained models (from the notebook)
├── notebooks/
│   ├── ner_conll2003.ipynb         training and evaluation
│   └── launch_app_on_kaggle.ipynb  run the app on Kaggle
└── scripts/push_bert_to_hub.py
```

## Limitations
* CoNLL-2003 is Reuters news from 1996, so the models know 1990s names best and can miss newer ones.
* The models cover four entity types and English only.
* Confusing ORG and LOC is the most common error, for example a country name standing for a sports team.

## Acknowledgements
* CoNLL-2003 shared task (Tjong Kim Sang & De Meulder, 2003)
* GloVe (Pennington et al., 2014)
* BERT (Devlin et al., 2019)
* HuggingFace Transformers, seqeval, and Gradio
