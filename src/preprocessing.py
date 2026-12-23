"""Turn the raw datasets into sentence pairs split into words and phrases.

Usage: python -m src.preprocessing
"""
import csv
import gzip
import json
import random
import re
import unicodedata
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
import spacy
from spacy.language import Language
from spacy.tokens import Doc

from models.utils import ROOT, load_config

RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
QUOTES = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "–": "-", "—": "-"})
WORD = re.compile(r"\w+(?:[-'.,]\w+)*|[^\w\s]")
VERBAL = {"VERB", "AUX", "PART", "ADV"}
Pair = dict[str, Any]
NEGATIONS = {"not", "no", "never", "nobody", "nothing", "none", "neither", "nor", "without",
             "cannot"}


def normalize(text: str) -> str:
    """Unify unicode forms, quotes and white space; case is kept."""
    text = unicodedata.normalize("NFKC", text).translate(QUOTES)
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text: str) -> list[str]:
    """Split a sentence into words and punctuation marks."""
    return WORD.findall(normalize(text))


def is_word(token: str) -> bool:
    """Return True unless the token is only punctuation."""
    return any(char.isalnum() for char in token)


def has_negation(words: list[str]) -> bool:
    """Return True if the sentence contains a negation."""
    return any(w.lower() in NEGATIONS or w.lower().endswith("n't") for w in words)


def sentence_key(text: str) -> str:
    """Case- and punctuation-free form, used to detect the same sentence across datasets."""
    return re.sub(r"\W+", " ", normalize(text).lower()).strip()


@lru_cache(maxsize=1)
def load_parser() -> Language:
    """Load the spaCy pipeline once, without the parts this project does not use."""
    return spacy.load("en_core_web_sm", exclude=["ner", "lemmatizer"])


def doc_phrases(doc: Doc) -> list[list[int]]:
    """Group the words of a parsed sentence into phrases.

    A phrase is a noun chunk with the preposition before it ("in the yard"), a run of verbal
    words ("is not playing"), or any other single word. This mirrors the chunks of iSTS.
    Punctuation belongs to no phrase, so each word is in exactly one phrase.
    """
    chunk_of = {t.i: n for n, chunk in enumerate(doc.noun_chunks) for t in chunk}
    phrases: list[list[int]] = []
    previous: Any = None
    for token in doc:
        if not is_word(token.text):
            previous = None
            continue
        if token.i in chunk_of:
            kind: Any = ("noun", chunk_of[token.i])
            joins = previous == kind or previous == "preposition"
        elif token.pos_ in VERBAL:
            kind = "verbal"
            joins = previous == kind
        else:
            kind = "preposition" if token.pos_ == "ADP" else "other"
            joins = False
        if joins:
            phrases[-1].append(token.i)
        else:
            phrases.append([token.i])
        previous = kind
    return phrases


def make_phrases(sentences: Iterable[list[str]]) -> list[list[list[int]]]:
    """Return the phrases of each tokenized sentence, as lists of word positions."""
    parser = load_parser()
    docs = (Doc(parser.vocab, words=words) for words in sentences)
    return [doc_phrases(doc) for doc in parser.pipe(docs, batch_size=256)]


def make_pair(text_a: str, text_b: str) -> Pair:
    """Preprocess one raw sentence pair, as done at inference time."""
    words = [tokenize(text_a), tokenize(text_b)]
    phrases = make_phrases(words)
    return {"words_a": words[0], "words_b": words[1],
            "phrases_a": phrases[0], "phrases_b": phrases[1]}


def add_phrases(pairs: list[Pair]) -> list[Pair]:
    """Add the phrases of both sentences to every pair, in place."""
    for side in "ab":
        for pair, phrases in zip(pairs, make_phrases(p[f"words_{side}"] for p in pairs)):
            pair[f"phrases_{side}"] = phrases
    return pairs


def pair_keys(pair: Pair) -> set[str]:
    """Return the comparison keys of both sentences of a pair."""
    return {sentence_key(" ".join(pair["words_a"])), sentence_key(" ".join(pair["words_b"]))}


def read_stsb(split: str) -> list[Pair]:
    """Read one official STS Benchmark split (scores from 0 to 5)."""
    with gzip.open(RAW / "stsb" / f"{split}.jsonl.gz", "rt", encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle]
    return [{"id": f"stsb-{split}-{i}", "genre": row["genre"].replace("forums", "forum"),
             "score": float(row["score"]), "words_a": tokenize(row["sentence1"]),
             "words_b": tokenize(row["sentence2"])} for i, row in enumerate(rows)]


def read_sick() -> list[Pair]:
    """Read the SICK test split (relatedness from 1 to 5)."""
    table = pd.read_csv(RAW / "sick" / "SICK.txt", sep="\t")
    table = table[table.SemEval_set.str.strip() == "TEST"]
    return [{"id": f"sick-{row.pair_ID}", "score": float(row.relatedness_score),
             "label": row.entailment_label, "words_a": tokenize(row.sentence_A),
             "words_b": tokenize(row.sentence_B)} for row in table.itertuples()]


def read_paws() -> list[Pair]:
    """Read the PAWS-Wiki test split (1 = paraphrase, 0 = not a paraphrase)."""
    table = pd.read_parquet(RAW / "paws" / "test.parquet")
    return [{"id": f"paws-{row.id}", "label": int(row.label), "words_a": tokenize(row.sentence1),
             "words_b": tokenize(row.sentence2)} for row in table.itertuples()]


def parse_highlights(marked: str) -> tuple[list[str], list[int]]:
    """Read an e-SNLI sentence in which annotators marked words as ``*word*``."""
    words: list[str] = []
    flags: list[int] = []
    for chunk in normalize(marked).split():
        flag = int(len(chunk) > 2 and chunk.startswith("*") and chunk.endswith("*"))
        for token in tokenize(chunk.strip("*") if flag else chunk):
            words.append(token)
            flags.append(flag)
    return words, flags


def read_esnli() -> list[Pair]:
    """Read e-SNLI test pairs together with the word highlights of its three annotators."""
    pairs = []
    with open(RAW / "esnli" / "test.csv", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            pair: Pair = {"id": f"esnli-{row['pairID']}", "label": row["gold_label"]}
            consistent = True
            for side, column in (("a", "Sentence1"), ("b", "Sentence2")):
                parsed = [parse_highlights(row[f"{column}_marked_{n}"]) for n in (1, 2, 3)]
                pair[f"words_{side}"] = parsed[0][0]
                pair[f"highlights_{side}"] = [flags for _, flags in parsed]
                consistent &= all(words == parsed[0][0] for words, _ in parsed)
            if consistent and pair["words_a"] and pair["words_b"]:
                pairs.append(pair)
    return pairs


def parse_ists(path: Path) -> list[Pair]:
    """Parse an iSTS ``.wa`` file: tokens, gold chunks and aligned chunks with scores."""
    text = path.read_text(encoding="utf-8", errors="replace")
    source = path.name.split(".")[2]
    pairs = []
    for match in re.finditer(r'<sentence id="([^"]*)".*?</sentence>', text, re.S):
        block = match.group(0)
        pair: Pair = {"id": f"ists-{source}-{match.group(1)}", "source": source}
        for side, tag in (("a", "source"), ("b", "translation")):
            body = re.search(rf"<{tag}>\n(.*?)</{tag}>", block, re.S).group(1)
            pair[f"words_{side}"] = [line.split(" ", 1)[1].rsplit(" :", 1)[0].strip()
                                     for line in body.strip().split("\n")]
            pair[f"gold_phrases_{side}"] = []
        pair["alignments"] = []
        for line in block.split("\n"):
            if "<==>" not in line:
                continue
            spans, kind, score = [part.strip() for part in line.split("//")[:3]]
            # Token numbers start at 1; "0" means "no counterpart in the other sentence".
            left, right = [[int(n) - 1 for n in part.split() if int(n) > 0]
                           for part in spans.split("<==>")]
            for side, span in (("a", left), ("b", right)):
                if span and span not in pair[f"gold_phrases_{side}"]:
                    pair[f"gold_phrases_{side}"].append(span)
            if left and right:
                pair["alignments"].append(
                    {"a": left, "b": right, "type": kind,
                     "score": float(score) if score[:1].isdigit() else None})
        pairs.append(pair)
    return pairs


def read_ists(split: str) -> list[Pair]:
    """Read all iSTS domains of the train or the test split."""
    files = sorted(RAW.glob(f"ists/{split}*/**/STSint.*.wa"))
    return [{**pair, "id": f"{pair['id']}-{split}"}
            for path in files if not path.name.startswith("._") for pair in parse_ists(path)]


READERS = {
    "stsb_train": lambda: read_stsb("train"),
    "stsb_dev": lambda: read_stsb("validation"),
    "stsb_test": lambda: read_stsb("test"),
    "sick_test": read_sick,
    "paws_test": read_paws,
    "esnli_test": read_esnli,
    "ists_train": lambda: read_ists("train"),
    "ists_test": lambda: read_ists("test"),
}


def save_pairs(name: str, pairs: list[Pair]) -> None:
    """Write pairs to data/processed as JSON lines."""
    PROCESSED.mkdir(parents=True, exist_ok=True)
    with open(PROCESSED / f"{name}.jsonl", "w", encoding="utf-8") as handle:
        handle.writelines(json.dumps(pair, ensure_ascii=False) + "\n" for pair in pairs)


def load_pairs(name: str) -> list[Pair]:
    """Load a processed dataset by name, for example ``stsb_train``."""
    path = PROCESSED / f"{name}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run `python -m src.preprocessing` first")
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def build(name: str) -> tuple[str, list[Pair]]:
    """Read and parse one dataset (runs in a worker process)."""
    return name, add_phrases(READERS[name]())


def filter_leakage(data: dict[str, list[Pair]]) -> dict[str, dict[str, int]]:
    """Remove or flag pairs that would leak between training and evaluation data, in place.

    The official STS-B splits stay complete so that scores are comparable with other work; test
    pairs that also occur in train or dev only get a flag. In every other dataset, a pair is
    removed as soon as one of its sentences occurs in STS-B train or dev.
    """
    seen_pairs = {frozenset(pair_keys(p)) for n in ("stsb_train", "stsb_dev") for p in data[n]}
    seen = set().union(*seen_pairs)
    counts = {}
    for name, pairs in data.items():
        before = len(pairs)
        if name == "stsb_test":
            for pair in pairs:
                pair["overlap"] = frozenset(pair_keys(pair)) in seen_pairs
        elif not name.startswith("stsb"):
            data[name] = [pair for pair in pairs if not pair_keys(pair) & seen]
        counts[name] = {"raw": before, "kept": len(data[name])}
    counts["stsb_test"]["overlapping_pairs"] = sum(p["overlap"] for p in data["stsb_test"])
    # iSTS train tunes the alignment threshold, so it must not share sentences with iSTS test.
    test_keys = set().union(*(pair_keys(p) for p in data["ists_test"]))
    data["ists_train"] = [p for p in data["ists_train"] if not pair_keys(p) & test_keys]
    counts["ists_train"]["kept"] = len(data["ists_train"])
    return counts


def main() -> None:
    """Build all processed datasets and save the size of each one."""
    config = load_config()
    with ProcessPoolExecutor(max_workers=4) as pool:
        data = dict(pool.map(build, READERS))
    counts = filter_leakage(data)
    # e-SNLI is only sampled: entailment and contradiction pairs have highlights on both sides.
    rng = random.Random(config["seed"])
    esnli = [p for p in data["esnli_test"] if p["label"] in ("entailment", "contradiction")]
    data["esnli_test"] = rng.sample(esnli, config["evaluation"]["esnli_pairs"])
    counts["esnli_test"]["sampled"] = len(data["esnli_test"])
    for name, pairs in data.items():
        save_pairs(name, pairs)
    (ROOT / "results").mkdir(exist_ok=True)
    with open(ROOT / "results" / "dataset_counts.json", "w", encoding="utf-8") as handle:
        json.dump(counts, handle, indent=2)
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
