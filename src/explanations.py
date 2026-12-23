"""Five ways to explain a similarity score, all returning one signed value per word.

A positive value means the word pushes the score up (a matching concept); a negative value means
it pushes the score down (a differing concept). Attention has no sign: it only says how much a
word was looked at.
"""
from typing import Any, Callable

import numpy as np
import torch
from sklearn.linear_model import Ridge

from models.advanced import CHANNELS, Alignment, AlignmentModel
from src.preprocessing import is_word

Pair = dict[str, Any]
Explanation = tuple[np.ndarray, np.ndarray]    # one value per word of sentence A and sentence B


def remove_words(pair: Pair, drop_a: set[int], drop_b: set[int]) -> Pair:
    """Return a copy of the pair without some words; the remaining phrases are kept."""
    result: Pair = {}
    for side, drop in (("a", drop_a), ("b", drop_b)):
        kept = [i for i in range(len(pair[f"words_{side}"])) if i not in drop]
        position = {old: new for new, old in enumerate(kept)}
        result[f"words_{side}"] = [pair[f"words_{side}"][i] for i in kept]
        phrases = [[position[i] for i in group if i in position]
                   for group in pair[f"phrases_{side}"]]
        result[f"phrases_{side}"] = [group for group in phrases if group]
    return result


def word_positions(pair: Pair) -> list[tuple[int, int]]:
    """List the (side, position) of every word of the pair, without punctuation."""
    return [(side, i) for side, name in enumerate(("words_a", "words_b"))
            for i, word in enumerate(pair[name]) if is_word(word)]


def remove_positions(pair: Pair, positions: list[tuple[int, int]]) -> Pair:
    """Remove words given as (side, position)."""
    return remove_words(pair, {i for side, i in positions if side == 0},
                        {i for side, i in positions if side == 1})


def to_explanation(pair: Pair, positions: list[tuple[int, int]], values: Any) -> Explanation:
    """Put one value per listed word into two arrays, with zero for punctuation."""
    arrays = (np.zeros(len(pair["words_a"])), np.zeros(len(pair["words_b"])))
    for (side, i), value in zip(positions, values):
        arrays[side][i] = value
    return arrays


def unit_effects(alignment: Alignment) -> tuple[torch.Tensor, torch.Tensor]:
    """First-order effect of each unit on a word or phrase channel.

    The channel is a weighted average of matches, so a unit raises it exactly when it is matched
    better than the average of its sentence: weight * (match - average match).
    """
    effects = []
    for weight, match in ((alignment.weight_a, alignment.match_a),
                          (alignment.weight_b, alignment.match_b)):
        average = (weight * match).sum(-1, keepdim=True)
        effects.append(weight * (match - average) / 2)
    return effects[0], effects[1]


def sentence_effects(output: dict[str, Any]) -> torch.Tensor:
    """First-order effect of each word on the sentence cosine, shape (2 * batch, words).

    With mean pooling, the derivative of cos(u, v) with respect to the weight of token t is
    (h_t . v_unit - cos(u, v) * h_t . u_unit) / (|u| * number of tokens).
    """
    left, right = output["sentence"]
    own, other = torch.cat([left, right]), torch.cat([right, left])
    length = own.norm(dim=-1, keepdim=True)
    own_unit = own / length
    other_unit = other / other.norm(dim=-1, keepdim=True)
    cosine = (own_unit * other_unit).sum(-1, keepdim=True)
    direction = (other_unit - cosine * own_unit) / (length * output["mask"].sum(-1, keepdim=True))
    tokens = (output["hidden"] @ direction[..., None]).squeeze(-1)
    return (output["word_map"] > 0).float() @ tokens[..., None]


@torch.no_grad()
def explain_alignment(model: AlignmentModel, pairs: list[Pair],
                      channels: tuple[str, ...] = CHANNELS) -> list[Explanation]:
    """The model's own explanation, read from its alignments in a single forward pass.

    Every channel is split over the words and multiplied by its gain. A phrase shares its effect
    among its words in proportion to their importance. ``channels`` restricts the explanation to
    some of the levels.
    """
    model.eval()
    output = model.analyze(pairs)
    total = torch.zeros(output["word_map"].shape[:2], device=output["hidden"].device)
    for name, gain in zip(model.channels, model.gains):
        if name not in channels:
            continue
        if name == "word":
            effect = torch.cat(unit_effects(output["word"]))
        elif name == "phrase":
            effect = torch.zeros_like(total)
            sides = zip(unit_effects(output["phrase"]), ("phrases_a", "phrases_b"))
            weights = output["word_weights"]
            for side, (values, key) in enumerate(sides):
                for row, pair in enumerate(pairs):
                    for column, group in enumerate(pair[key]):
                        share = weights[side * len(pairs) + row, group]
                        effect[side * len(pairs) + row, group] = (
                            values[row, column] * share / share.sum().clamp(min=1e-9))
        else:
            effect = sentence_effects(output).squeeze(-1)
        total += gain * effect
    values = total.cpu().numpy()
    result = []
    for row, pair in enumerate(pairs):
        positions = word_positions(pair)
        sides = (values[row], values[len(pairs) + row])
        result.append(to_explanation(pair, positions, [sides[s][i] for s, i in positions]))
    return result


def explain_occlusion(model: AlignmentModel, pairs: list[Pair]) -> list[Explanation]:
    """Remove each word in turn; its value is how much the score drops without it."""
    positions = [word_positions(pair) for pair in pairs]
    changed = [remove_positions(pair, [p]) for pair, places in zip(pairs, positions)
               for p in places]
    base, scores = model.predict(pairs), iter(model.predict(changed))
    return [to_explanation(pair, places, [full - next(scores) for _ in places])
            for pair, places, full in zip(pairs, positions, base)]


def explain_lime(model: AlignmentModel, pairs: list[Pair], samples: int = 256,
                 seed: int = 42) -> list[Explanation]:
    """LIME (Ribeiro et al., 2016): a local linear model fitted on randomly shortened pairs.

    Each sample removes a random number of random words. Samples closer to the full pair weigh
    more; as in the paper, the weight is an exponential kernel on the cosine distance (width 0.25).
    """
    rng = np.random.default_rng(seed)
    positions, masks, changed = [word_positions(pair) for pair in pairs], [], []
    for pair, places in zip(pairs, positions):
        keep = np.ones((samples, len(places)), dtype=bool)
        for row in keep[1:]:
            count = rng.integers(1, max(2, len(places)))
            row[rng.choice(len(places), count, replace=False)] = False
        masks.append(keep)
        changed += [remove_positions(pair, [p for p, k in zip(places, row) if not k])
                    for row in keep]
    scores = model.predict(changed).reshape(len(pairs), samples)
    result = []
    for pair, places, keep, target in zip(pairs, positions, masks, scores):
        distance = 1 - np.sqrt(keep.mean(1))
        kernel = np.exp(-(distance ** 2) / 0.25 ** 2)
        line = Ridge(alpha=1.0).fit(keep.astype(float), target, sample_weight=kernel)
        result.append(to_explanation(pair, places, line.coef_))
    return result


@torch.no_grad()
def explain_attention(model: AlignmentModel, pairs: list[Pair]) -> list[Explanation]:
    """Attention each word receives in the last layer, averaged over heads and tokens."""
    model.eval()
    encoder = model.words.encoder
    previous = encoder.config._attn_implementation
    encoder.set_attn_implementation("eager")    # the fast implementation returns no weights
    try:
        inputs, word_map = model.words.tokenize([p["words_a"] for p in pairs]
                                                + [p["words_b"] for p in pairs])
        attention = encoder(**inputs, output_attentions=True).attentions[-1].mean(1)
    finally:
        encoder.set_attn_implementation(previous)
    mask = inputs["attention_mask"].float()
    received = (attention * mask[..., None]).sum(1) / mask.sum(-1, keepdim=True)
    values = ((word_map > 0).float() @ received[..., None]).squeeze(-1).cpu().numpy()
    result = []
    for row, pair in enumerate(pairs):
        places = word_positions(pair)
        sides = (values[row], values[len(pairs) + row])
        result.append(to_explanation(pair, places, [sides[s][i] for s, i in places]))
    return result


def explain_random(pairs: list[Pair], seed: int = 42) -> list[Explanation]:
    """Control: random values, which any useful explanation has to beat."""
    rng = np.random.default_rng(seed)
    return [to_explanation(pair, places, rng.normal(size=len(places)))
            for pair, places in ((pair, word_positions(pair)) for pair in pairs)]


def in_batches(method: Callable[..., list[Explanation]], model: AlignmentModel,
               pairs: list[Pair], size: int = 64, **options: Any) -> list[Explanation]:
    """Apply an explanation method to many pairs, a batch at a time."""
    return [explanation for start in range(0, len(pairs), size)
            for explanation in method(model, pairs[start:start + size], **options)]
