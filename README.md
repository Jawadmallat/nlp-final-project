# Explainable Semantic Textual Similarity

## Overview

How similar are two sentences, and why? Search engines, plagiarism checkers and question-matching systems answer the first half of that question with a single number. That number is hard to trust when nobody can see what it is based on.

This project scores two English sentences from 0 (unrelated) to 5 (same meaning) and explains the score. The model is a siamese MiniLM encoder with an interpretable head. It aligns the two sentences at three levels (words, phrases, whole sentence) and computes the score from those three alignments and nothing else. The alignments are then shown to the user as highlighted words and linked phrases.

An explanation is only useful if it describes what the model really did, and if people can make sense of it. Both properties are measured here. *Faithfulness* is tested by deleting words and watching the score change. *Plausibility* is tested against human annotations: word highlights from e-SNLI and phrase alignments from iSTS. The alignment explanation is compared with word removal (occlusion), LIME, attention weights and a random control.

**Main results.** The explainable model reaches a Spearman correlation of 0.858 on the STS Benchmark test set, the same as a standard siamese model (0.857) and below a black-box cross-encoder (0.902). Its explanations show correctly in which direction words move the score, but are weaker at ranking words by influence. Phrase alignments agree far better with human alignments (F1 0.77) than word alignments do (F1 0.44). The full analysis is in [`report.pdf`](report.pdf).

## Installation

Prerequisites:

- Python 3.12 (the version used for all results)
- About 3 GB of disk space, and an internet connection for the first setup
- Optional: a CUDA GPU or an Apple Silicon Mac for training. The demo runs on a CPU.

```bash
git clone https://github.com/Jawadmallat/nlp-final-project.git
cd nlp-final-project
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

This is enough for the demo, because the trained model is included in `models/weights/`. To run the tests, the notebooks or the report build, also install `requirements-dev.txt`.

## Dataset

The model is trained and tested on the **STS Benchmark** (Cer et al., 2017): pairs of sentences from news, image captions and forums, with human similarity scores from 0 to 5. The other datasets are used for evaluation only.

| Dataset | Pairs used | Labels and distribution | Role |
|---|---|---|---|
| STS-B train | 5,749 | score 0–5; pairs per point: 891 / 882 / 982 / 1,588 / 1,406 | training |
| STS-B dev | 1,500 | 344 / 254 / 273 / 365 / 264 | model selection |
| STS-B test | 1,379 | 243 / 198 / 265 / 335 / 338 | final test |
| SICK test | 3,695 of 4,906 | score 1–5, mean 3.57 | transfer to new data |
| PAWS-Wiki test | 8,000 | 3,536 paraphrases, 4,464 others | same words, different meaning |
| e-SNLI test | 1,000 sampled | 491 entailment, 509 contradiction | human word highlights |
| iSTS 2016 train | 135 of 1,836 | human chunk alignments | choice of thresholds |
| iSTS 2016 test | 699 of 1,094 | 344 student answers, 178 headlines, 177 image captions | human chunk alignments |

"Pairs per point" counts the pairs with a score from 0 up to 1, from 1 up to 2, and so on; the last group includes 5. Neutral pairs of e-SNLI are not used, because only one of their sentences is highlighted.

**Preprocessing**

1. Unicode, quotes and white space are normalized; sentences are split into words and punctuation.
2. spaCy groups the words into phrases: a noun phrase with its preposition, a run of verbs, or a single remaining word.
3. Pairs that would leak between training and evaluation are removed: a pair from SICK, PAWS, e-SNLI or iSTS is dropped if one of its sentences occurs in STS-B train or dev. The official STS-B test split stays complete; its 15 pairs that also occur in train or dev are flagged, and results without them are reported too.

**Download.** The scripts fetch fixed versions and check them with SHA-256. No dataset is stored in this repository, because some licences do not clearly allow it.

```bash
python data/scripts/download_data.py
python -m src.preprocessing
```

| Dataset | Source (accessed 23 December 2026) | Licence |
|---|---|---|
| STS Benchmark | [Hugging Face mirror](https://huggingface.co/datasets/mteb/stsbenchmark-sts), revision `96943a1`; the original site no longer allows downloads | Listed as "unknown" |
| SICK | [Zenodo 2787612](https://zenodo.org/records/2787612) | CC BY-NC-SA 3.0 |
| PAWS-Wiki | [Hugging Face](https://huggingface.co/datasets/google-research-datasets/paws), revision `161ece9` | Custom ("other"); see the PAWS repository |
| e-SNLI | [Official repository](https://github.com/OanaMariaCamburu/e-SNLI), commit `7b585a3` | MIT (repository licence) |
| iSTS 2016 | [Internet Archive copy](https://web.archive.org/web/20191125181432/http://alt.qcri.org/semeval2016/task2/index.php?id=data-and-tools) of the official SemEval page | Image captions: CC BY-SA; no licence stated for the rest |

## Model Architecture

```
sentence A ─┐                      ┌─ word channel:     every word softly aligned with the other sentence
            ├─ shared MiniLM ──────┼─ phrase channel:   the same, between phrase vectors
sentence B ─┘  (6 layers, 22.7 M)  └─ sentence channel: cosine of the two mean-pooled vectors

score = 5 · sigmoid(bias + gain_word · word + gain_phrase · phrase + gain_sentence · sentence)
```

- **Encoder:** `sentence-transformers/all-MiniLM-L6-v2`, shared by both sentences and fine-tuned.
- **Alignment:** each word (or phrase) is matched with a softmax over its cosine similarities to the other sentence. The channel is the average match, weighted by a learned importance per word.
- **Combination:** the gains are positive, so a better match can never lower the score.
- **Explanation:** the effect of each word is read from the three channels in one forward pass (`src/explanations.py`).

**Baselines:** TF-IDF cosine, MiniLM without fine-tuning, and a fine-tuned siamese model (Sentence-BERT). A published RoBERTa cross-encoder shows what a black box can reach.

**Hyperparameter tuning.** The learning rate and the temperature of the alignments were chosen on the dev split only, and the best of 4 epochs is kept. The table shows the Spearman correlation on dev. The differences are small, so the chosen values (learning rate 2e-5, temperature 0.02) are good but not special. The siamese baseline had its own search and uses 5e-5.

| Learning rate | Temp. 0.02 | 0.05 | 0.1 | 0.2 | Siamese baseline |
|---|---|---|---|---|---|
| 1e-5 | 0.8936 | 0.8931 | 0.8920 | 0.8897 | 0.8937 |
| 2e-5 | **0.8953** | 0.8949 | 0.8940 | 0.8922 | 0.8948 |
| 5e-5 | 0.8946 | 0.8945 | 0.8938 | 0.8927 | 0.8958 |

Other settings: AdamW, batch size 32, weight decay 0.01, 10% warm-up, learning rate 1e-2 for the new parameters. All settings are in `configs/config.yaml`.

## Training

```bash
python -m src.training --config configs/config.yaml
```

This trains the main model with seed 42 (about one minute on an Apple M5) and saves it to `checkpoints/alignment`. To reproduce every experiment:

```bash
python -m src.experiments tune              # hyperparameter search on dev
python -m src.experiments run               # all models, 3 seeds each
python -m src.experiments summarize         # confidence intervals and significance tests
python -m src.explanation_eval alignments   # iSTS
python -m src.explanation_eval highlights   # e-SNLI
python -m src.explanation_eval faithfulness # deletion tests
python -m src.error_analysis                # categories of the largest errors
```

Finished runs are skipped, so an interrupted run can simply be started again. Seeds are fixed, but small differences between GPU types are normal.

## Evaluation

**Metrics.** Spearman correlation compares the ranking of the pairs and is the main metric. Pearson correlation and RMSE (in points) also use the values. Results are means over three training seeds. Intervals and p-values come from a paired bootstrap with 10,000 samples, corrected with Holm's method.

**Similarity on the STS-B test set.** "Difference" and p compare the Spearman correlation with the alignment model.

| Model | Spearman | 95% CI | Pearson | RMSE | SICK | PAWS AUC | Difference | p |
|---|---|---|---|---|---|---|---|---|
| TF-IDF cosine | 0.635 | [0.599, 0.669] | 0.652 | 1.17 | 0.590 | 0.49 | −0.223 | 0.002 |
| MiniLM, not tuned | 0.820 | [0.797, 0.841] | 0.831 | 0.85 | 0.751 | 0.63 | −0.038 | 0.002 |
| Siamese MiniLM, tuned | 0.857 | [0.840, 0.872] | 0.860 | 0.83 | 0.749 | 0.60 | −0.001 | 1.000 |
| **Alignment model (this project)** | 0.858 | [0.840, 0.874] | 0.861 | 0.86 | 0.754 | 0.66 | – | – |
| Cross-encoder (black box) | 0.902 | [0.889, 0.913] | 0.904 | 0.66 | 0.799 | 0.61 | +0.044 | 0.002 |

**Ablations**

| Model | Spearman | 95% CI | Pearson | RMSE | SICK | PAWS AUC | Difference | p |
|---|---|---|---|---|---|---|---|---|
| without word channel | 0.855 | [0.837, 0.870] | 0.859 | 0.84 | 0.752 | 0.67 | −0.003 | 0.027 |
| without phrase channel | 0.856 | [0.838, 0.871] | 0.859 | 0.85 | 0.750 | 0.64 | −0.002 | 0.124 |
| without sentence channel | 0.849 | [0.831, 0.865] | 0.853 | 0.92 | 0.744 | 0.68 | −0.009 | 0.002 |
| word channel only | 0.817 | [0.796, 0.834] | 0.824 | 0.95 | 0.698 | 0.68 | −0.041 | 0.002 |
| phrase channel only | 0.831 | [0.811, 0.847] | 0.837 | 0.92 | 0.722 | 0.68 | −0.028 | 0.002 |
| uniform word weights | 0.858 | [0.839, 0.874] | 0.861 | 0.86 | 0.757 | 0.66 | 0.000 | 1.000 |
| encoder without sentence pre-training | 0.798 | [0.775, 0.820] | 0.804 | 1.08 | 0.655 | 0.70 | −0.060 | 0.002 |
| larger encoder (MPNet) | 0.870 | [0.854, 0.885] | 0.872 | 0.78 | 0.801 | 0.72 | +0.012 | 0.034 |

- The explainable model is as accurate as the standard siamese model. The cross-encoder is clearly better.
- The sentence channel matters most. The channels overlap, so removing the word or the phrase channel costs little.
- Learned word weights bring no measurable gain.
- No model handles PAWS well, where the same words appear in a different order (0.5 is chance).

**Explanations.** *Deletion gap*: how much the score differs after removing the words said to lower it and the words said to raise it, in points (high is good). *Comprehensiveness* and *sufficiency*: change of the score when the most important words are removed (high is good) or kept alone (low is good). *Agreement*: ROC AUC against the words highlighted by people in e-SNLI.

| Method | Deletion gap | Comprehensiveness | Sufficiency | Agreement |
|---|---|---|---|---|
| **Alignment (this project)** | 2.33 | 1.05 | 1.84 | 0.64 |
| Occlusion | 2.29 | 1.41 | 0.94 | 0.67 |
| LIME | 2.41 | 1.55 | 1.05 | 0.68 |
| Attention | 0.32 | 1.16 | 1.03 | 0.78 |
| Content-word rule (no model) | – | – | – | 0.72 |
| Random | −0.02 | 0.93 | 2.21 | 0.50 |

| Links compared with human alignments (iSTS) | F1 | 95% CI |
|---|---|---|
| Equal words (baseline) | 0.387 | [0.376, 0.398] |
| Word level | 0.439 | [0.427, 0.451] |
| Phrase level | 0.768 | [0.753, 0.783] |
| Sentence level (everything linked) | 0.425 | [0.414, 0.437] |

- The alignment explanation is about as good as occlusion and LIME at telling which words raise or lower the score, and needs only one model run. It is clearly worse at finding the most influential words.
- A rule that marks all content words agrees better with the e-SNLI highlights than the alignment explanation, so this measure is weak evidence.
- Phrases match human alignments best, mainly because people aligned whole phrases.

**Errors.** Of the 150 largest errors, 130 are scores that are too high. The most frequent kinds are "similar sentences, different action" (37), "numbers or dates differ" (33) and "similar sentences, different person, object or name" (24). Negation has the highest error rate.

## Demo

```bash
streamlit run app.py
```

Open <http://localhost:8501>. The demo offers:

- **Compare two sentences:** score, similarity at each level, highlighted words, linked phrases, and the time per pair. Example inputs include two known weaknesses.
- **Score a file:** upload a CSV file with the columns `sentence1` and `sentence2`, and download the scores.
- **About the model:** measured accuracy and limits.

Invalid input (empty text, only symbols, very long text, wrong files) gives a message that says what to change. The same model works on the command line:

```bash
python -m src.inference "A man is slicing a tomato." "Someone is cutting a tomato into pieces."
```

## Docker

```bash
docker build -t nlp-project .
docker run -p 8501:8501 nlp-project
```

Then open <http://localhost:8501>. The image contains the trained model and needs no internet connection to run.

## Project Structure

```
nlp-final-project/
├── data/
│   ├── raw/                  downloaded files (not in Git)
│   ├── processed/            prepared pairs (not in Git)
│   └── scripts/              download_data.py
├── models/
│   ├── baseline.py           TF-IDF, siamese model, cross-encoder
│   ├── advanced.py           alignment model
│   ├── utils.py              configuration, seeds, word encoder
│   └── weights/              trained model used by the demo
├── src/
│   ├── preprocessing.py      words, phrases, leakage filters
│   ├── training.py           training loop, saving and loading
│   ├── evaluation.py         metrics and statistics
│   ├── inference.py          scoring and explaining single pairs
│   ├── experiments.py        tuning, baselines, ablations
│   ├── explanations.py       five explanation methods
│   ├── explanation_eval.py   faithfulness and agreement with humans
│   ├── error_analysis.py     error categories
│   ├── rating_app.py         blind rating of explanations
│   └── visualization.py      highlighted words and alignment drawings
├── notebooks/                exploration.ipynb, analysis.ipynb
├── configs/config.yaml       all settings
├── results/                  every reported number, as JSON or CSV
├── tests/                    unit tests
├── report/                   source of report.pdf
├── app.py                    Streamlit demo
├── Dockerfile
├── requirements.txt          packages for the demo and training
├── requirements-dev.txt      tests, notebooks, report
└── report.pdf
```

Run the tests with `pytest`.

## Future Work

- Train on the human alignments of iSTS as a second goal, because training on scores alone made the alignments slightly worse.
- Add a channel that detects contradiction, trained on inference data, for negation and opposites.
- Test with independent participants whether the explanations help people to notice wrong scores.

## References

- Agirre et al. (2016). SemEval-2016 Task 2: Interpretable Semantic Textual Similarity. <https://doi.org/10.18653/v1/S16-1082>
- Camburu et al. (2018). e-SNLI: Natural Language Inference with Natural Language Explanations. <https://arxiv.org/abs/1812.01193>
- Cer et al. (2017). SemEval-2017 Task 1: Semantic Textual Similarity Multilingual and Crosslingual Focused Evaluation. <https://doi.org/10.18653/v1/S17-2001>
- DeYoung et al. (2020). ERASER: A Benchmark to Evaluate Rationalized NLP Models. <https://doi.org/10.18653/v1/2020.acl-main.408>
- Devlin et al. (2019). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. <https://doi.org/10.18653/v1/N19-1423>
- Dror et al. (2018). The Hitchhiker's Guide to Testing Statistical Significance in Natural Language Processing. <https://doi.org/10.18653/v1/P18-1128>
- Jacovi and Goldberg (2020). Towards Faithfully Interpretable NLP Systems: How Should We Define and Evaluate Faithfulness? <https://doi.org/10.18653/v1/2020.acl-main.386>
- Jain and Wallace (2019). Attention is not Explanation. <https://doi.org/10.18653/v1/N19-1357>
- Koehn (2004). Statistical Significance Tests for Machine Translation Evaluation. <>
- Liu et al. (2019). RoBERTa: A Robustly Optimized BERT Pretraining Approach. <https://arxiv.org/abs/1907.11692>
- Marelli et al. (2014). A SICK cure for the evaluation of compositional distributional semantic models. <>
- Moeller et al. (2023). An Attribution Method for Siamese Encoders. <https://doi.org/10.18653/v1/2023.emnlp-main.980>
- Opitz and Frank (2022). SBERT studies Meaning Representations: Decomposing Sentence Embeddings into Explainable Semantic Features. <https://doi.org/10.18653/v1/2022.aacl-main.48>
- Parikh et al. (2016). A Decomposable Attention Model for Natural Language Inference. <https://doi.org/10.18653/v1/D16-1244>
- Reimers and Gurevych (2019). Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks. <https://doi.org/10.18653/v1/D19-1410>
- Ribeiro et al. (2016). “Why Should I Trust You?”: Explaining the Predictions of Any Classifier. <https://arxiv.org/abs/1602.04938>
- Song et al. (2020). MPNet: Masked and Permuted Pre-training for Language Understanding. <https://arxiv.org/abs/2004.09297>
- Vamvas and Sennrich (2023). Towards Unsupervised Recognition of Token-level Semantic Differences in Related Documents. <https://doi.org/10.18653/v1/2023.emnlp-main.835>
- Wang et al. (2020). MiniLM: Deep Self-Attention Distillation for Task-Agnostic Compression of Pre-Trained Transformers. <https://arxiv.org/abs/2002.10957>
- Wiegreffe and Pinter (2019). Attention is not not Explanation. <https://doi.org/10.18653/v1/D19-1002>
- Zhang et al. (2019). PAWS: Paraphrase Adversaries from Word Scrambling. <https://doi.org/10.18653/v1/N19-1131>
- Zhang et al. (2020). BERTScore: Evaluating Text Generation with BERT. <https://arxiv.org/abs/1904.09675>
