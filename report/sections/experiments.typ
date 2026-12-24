#import "../lib.typ": *
#let ab(name) = sim.at(name).spearman_vs_alignment
#let labels = (
  tfidf: [TF-IDF cosine], untuned_siamese: [MiniLM, not tuned], siamese: [Siamese MiniLM, tuned],
  alignment: [*Alignment model (ours)*], cross_encoder: [Cross-encoder (black box)],
  no_word: [without word channel], no_phrase: [without phrase channel], no_sentence: [without sentence channel],
  word_only: [word channel only], phrase_only: [phrase channel only], uniform_weights: [uniform word weights],
  plain_encoder: [encoder without sentence pre-training], large_encoder: [larger encoder (MPNet)],
)

== Setup

*Baselines.* TF-IDF cosine shows how far shared words go. MiniLM without fine-tuning shows what the pre-training provides. The siamese model fine-tuned on STS-B is the standard approach, with the same encoder and data as my model. A published RoBERTa cross-encoder, also trained on STS-B, shows what a black box can reach. The first two are mapped to the 0--5 scale with a linear fit on the training set.

*Metrics.* Spearman correlation compares the ranking of the pairs and is the main metric. Pearson correlation and the root mean squared error (RMSE, in points) also use the values.

*Statistics.* Trained models are run with three seeds, and results are averages. Confidence intervals and tests use a paired bootstrap over test pairs with 10,000 samples @koehn2004 @dror2018. All $p$-values within a table are corrected for multiple comparisons with Holm's method. The intervals cover the choice of test pairs, not the choice of seeds; the standard deviation of the alignment model over its seeds is #fixed(sim.alignment.stsb_test.spearman.std, digits: 4). The test set was used only after all design choices were made on dev.

== Similarity accuracy (RQ1)

#figure(
  table(
    columns: (auto, auto, auto, auto, auto, auto, auto),
    align: (left, right, center, right, right, right, right),
    rule,
    table.header([*Model*], [*Spearman*], [*95% CI*], [*Pearson*], [*RMSE*], [*$Delta$*], [*$p$*]),
    thin,
    ..for name in ("tfidf", "untuned_siamese", "siamese", "alignment", "cross_encoder") {
      let t = sim.at(name).stsb_test
      (labels.at(name), fixed(t.spearman.mean), ci(t.spearman.ci95), fixed(t.pearson.mean), fixed(t.rmse.mean, digits: 2),
       ..if name == "alignment" { ([--], [--]) } else { (signed(ab(name).difference), pval(ab(name).p_holm)) })
    },
    rule,
  ),
  caption: [Results on STS-B test. $Delta$ and $p$: difference in Spearman to the alignment model.],
) <main>

The alignment model reaches the same correlation as the siamese model (@main). The difference of #signed(ab("siamese").difference) is not significant, and its 95% interval #ci(ab("siamese").ci95) leaves room for only a very small one. Compared with the usual approach, the interpretable head costs no measurable accuracy, although the siamese model has a slightly lower RMSE. The cross-encoder is better by #fixed(ab("cross_encoder").difference), a clear and significant gap. It is the price for keeping the two sentences separate, and it uses a much larger encoder as well, so the gap does not measure interpretability alone. Fine-tuning helps (#signed(-ab("untuned_siamese").difference) over the untuned encoder), and all neural models are far ahead of TF-IDF. Without the #counts.stsb_test.overlapping_pairs overlapping test pairs, the alignment model scores #fixed(sim.alignment.stsb_test_without_overlap), so leakage does not explain the result.

*Transfer.* On SICK, which was never used in training, the alignment model scores #fixed(rho("alignment", data: "sick_test")), the siamese model #fixed(rho("siamese", data: "sick_test")) and the cross-encoder #fixed(rho("cross_encoder", data: "sick_test")). On PAWS, the area under the ROC curve (AUC) for telling paraphrases from non-paraphrases is #fixed(sim.alignment.paws_auc, digits: 2), #fixed(sim.siamese.paws_auc, digits: 2) and #fixed(sim.cross_encoder.paws_auc, digits: 2), where 0.5 is chance. None of the models, including the black box, handles sentences that use the same words in a different order.

== Ablation studies (RQ2, accuracy) <ablations>

#figure(
  table(
    columns: (auto, auto, auto, auto, auto, auto),
    align: (left, right, right, center, right, right),
    rule,
    table.header([*Variant*], [*Spearman*], [*$Delta$*], [*95% CI of $Delta$*], [*$p$*], [*SICK*]),
    thin,
    labels.alignment, fixed(rho("alignment")), [--], [--], [--], fixed(rho("alignment", data: "sick_test")),
    ..for name in ("no_word", "no_phrase", "no_sentence", "word_only", "phrase_only", "uniform_weights", "plain_encoder", "large_encoder") {
      (labels.at(name), fixed(rho(name)), signed(ab(name).difference), ci(ab(name).ci95), pval(ab(name).p_holm), fixed(rho(name, data: "sick_test")))
    },
    rule,
  ),
  caption: [Ablations on STS-B test, each trained with three seeds. $p$ is corrected together with the comparisons in @main.],
) <ablationtable>

@ablationtable changes one part of the model at a time.

- *Levels.* Removing the sentence channel hurts most (#signed(ab("no_sentence").difference)). Removing the word channel costs very little (#signed(ab("no_word").difference)), and for the phrase channel no significant loss was found. The channels carry largely the same information, so one can stand in for another. Alone, phrases are better than words (#fixed(rho("phrase_only")) against #fixed(rho("word_only"))), but both are clearly worse than the full model.
- *Learned word weights* bring nothing measurable (#signed(ab("uniform_weights").difference) with uniform weights). The contextual vectors and the sentence channel probably provide this information already.
- *Pre-training* on sentence pairs matters more than any part of the head: starting from the plain MiniLM encoder costs #fixed(-ab("plain_encoder").difference).
- *Encoder size.* MPNet, which has about five times as many parameters, changes the result by #signed(ab("large_encoder").difference) (#ptext(ab("large_encoder").p_holm)).

== Faithfulness (RQ3)

The tests use #faith.pairs random STS-B test pairs with at least three words per sentence. Words are deleted from the input, in shares of 10, 20, 30 and 50%, and the model scores the shortened pair again. The _deletion gap_ is the score after removing the words with the lowest values, minus the score after removing those with the highest. It is large if the signs and the order are right, and about zero for random values. _Comprehensiveness_ is the absolute change when the most important words, whatever their sign, are removed, and _sufficiency_ the change when only they are kept @deyoung2020. All values are points on the 0--5 scale.

#let methods = (
  alignment: [*Alignment, all channels*], alignment_word: [Alignment, words], alignment_phrase: [Alignment, phrases],
  alignment_sentence: [Alignment, sentence], occlusion: [Occlusion], lime: [LIME], attention: [Attention], content_words: [Content-word rule], random: [Random],
)
#let mark(entry, digits: 2) = [#fixed(entry.mean, digits: digits)#if "p_holm" in entry and entry.p_holm < 0.05 [\*]]
#figure(
  placement: auto,
  table(
    columns: (auto, auto, auto, auto, auto, auto, auto, auto),
    align: (left, right, right, right, right, right, right, right),
    rule,
    table.header(
      [], table.cell(colspan: 4, align: center)[*Faithfulness (STS-B)*], table.cell(colspan: 3, align: center)[*Agreement (e-SNLI, AUC)*],
      [*Method*], [*Gap* $arrow.t$], [*Compr.* $arrow.t$], [*Suff.* $arrow.b$], [*ms/pair*], [*All* $arrow.t$], [*Entail.*], [*Contr.*]),
    thin,
    ..for (name, label) in methods.pairs() {
      (label,
       ..if name in faith.gap { (mark(faith.gap.at(name)), mark(faith.comprehensiveness.at(name)), mark(faith.sufficiency.at(name)),
         if name == "random" [--] else { fixed(faith.milliseconds_per_pair.at(name), digits: 1) }) } else { ([--], [--], [--], [--]) },
       mark(high.all.at(name)), mark(high.entailment.at(name)), mark(high.contradiction.at(name)))
    },
    rule,
  ),
  caption: [Explanation methods. Arrows show the better direction. Times are for batches of 64 pairs on the GPU of an Apple M5. \* marks a significant difference to the first row ($p < 0.05$, Holm-corrected).],
) <explanations>

@explanations gives a mixed picture. On the deletion gap, the alignment explanation (#fixed(faith.gap.alignment.mean, digits: 2)) is not significantly different from occlusion (#fixed(faith.gap.occlusion.mean, digits: 2)) or LIME (#fixed(faith.gap.lime.mean, digits: 2)). These two have an advantage here, because they delete words themselves, exactly like the test. The alignment explanation needs one model run instead of one per word (occlusion) or #faith.lime_samples (LIME), which makes it #fixed(faith.milliseconds_per_pair.occlusion / faith.milliseconds_per_pair.alignment, digits: 0) and #fixed(faith.milliseconds_per_pair.lime / faith.milliseconds_per_pair.alignment, digits: 0) times faster. It describes well _which way_ a word pushes the score.

It is weaker at finding the words with the _largest_ influence. Its comprehensiveness (#fixed(faith.comprehensiveness.alignment.mean, digits: 2)) is only a little above random (#fixed(faith.comprehensiveness.random.mean, digits: 2)) and far below LIME (#fixed(faith.comprehensiveness.lime.mean, digits: 2)). Sufficiency shows the same weakness: #fixed(faith.sufficiency.alignment.mean, digits: 2) against #fixed(faith.sufficiency.lime.mean, digits: 2) for LIME and #fixed(faith.sufficiency.random.mean, digits: 2) for random values. A likely reason lies in the definition: a word matched exactly as well as the average gets the value zero, although deleting it changes the vectors of all other words. A first-order effect with a fixed encoder cannot see this. In short, the explanation is faithful about direction, but not about importance.

Among the levels, the sentence channel alone is as good as all channels on the gap, words are slightly worse, and phrases are clearly worse (#fixed(faith.gap.alignment_phrase.mean, digits: 2)), since all words of a phrase share one match. Attention shows the opposite profile. It finds influential words better than the alignment explanation does (sufficiency #fixed(faith.sufficiency.attention.mean, digits: 2)), but says little about direction (gap #fixed(faith.gap.attention.mean, digits: 2)). This is expected: it has no sign, and in a siamese encoder the attention in one sentence is computed without seeing the other.

== Agreement with humans (RQ2 and RQ3)

*Word highlights.* In e-SNLI, annotators highlighted the words that justify an entailment or a contradiction. For #high.pairs pairs, I measure how well each method ranks the words highlighted by at least two of three annotators. Highlighted words should have high values in entailment pairs and low values in contradiction pairs. The alignment explanation reaches an AUC of #fixed(high.contradiction.alignment.mean, digits: 2) for contradictions but #fixed(high.entailment.alignment.mean, digits: 2), close to chance, for entailments (@explanations, right). In entailment pairs, people often mark words that differ but follow from each other, and such words match worse than average. Occlusion and LIME are better overall.

Attention has the highest agreement (#fixed(high.all.attention.mean, digits: 2)), although it cannot say whether a word matches. After this result was known, a control without any model was added: marking every word that is not a stop word. It already reaches #fixed(high.all.content_words.mean, digits: 2), more than the alignment explanation, occlusion and LIME. Agreement on this data mostly rewards a preference for content words, so it is weak evidence for a good explanation. e-SNLI highlights also explain inference labels, not similarity.

*Alignments.* iSTS is a more direct test, because its annotators aligned the chunks of two sentences. My model links two units if each is the best match of the other and their similarity exceeds a threshold tuned on iSTS train. All links are expanded to word pairs and scored with the F1 measure of the official task.

#figure(
  placement: auto,
  table(
    columns: (auto, auto, auto, auto, auto, auto, auto, auto),
    align: (left, right, center, right, right, right, right, right),
    rule,
    table.header([*Links*], [*F1*], [*95% CI*], [*Prec.*], [*Recall*], [*Answers*], [*Headl.*], [*Images*]),
    thin,
    ..for (name, label) in (
      exact_match: [Equal words (baseline)], sentence: [Sentence: everything linked], word: [Word], phrase: [Phrase (spaCy)],
      phrase_gold_chunks: [Phrase (human chunks given)], untuned_word: [Word, encoder not tuned], untuned_phrase: [Phrase, encoder not tuned],
    ).pairs() {
      let r = ali.f1.at(name)
      (label, fixed(r.mean), ci(r.ci95), fixed(r.precision, digits: 2), fixed(r.recall, digits: 2),
       ..("answers-students", "headlines", "images").map(s => fixed(r.by_source.at(s), digits: 2)))
    },
    rule,
  ),
  caption: [Agreement with the human alignments of #ali.pairs iSTS test pairs.],
) <ists>

Phrases agree best with people (F1 #fixed(ali.f1.phrase.mean) against #fixed(ali.f1.word.mean) for words, #ptext(ali.f1.phrase.p_holm_vs_word), see @ists). The comparison needs care. Both levels are equally precise (#pct(ali.f1.word.precision) and #pct(ali.f1.phrase.precision)): what they link is almost always right. Phrases win on recall, because humans aligned whole chunks and a one-to-one word link can cover only a part of them. With the human chunks given, F1 rises to #fixed(ali.f1.phrase_gold_chunks.mean), so much of the remaining error comes from different phrase boundaries and not from wrong matches. The similarities of these chunks also correlate with the human chunk scores (Spearman #fixed(ali.chunk_score_spearman.tuned, digits: 2)).

Fine-tuning on STS-B made the alignments slightly worse. For phrases, F1 changed by #signed(ali.tuned_minus_untuned.phrase.difference) (#ptext(ali.tuned_minus_untuned.phrase.p_holm)). Training on sentence scores alone gives the model no reason to align words the way people do.

#if rating.rated > 0 [
  *Human rating.* I rated #rating.rated explanations of ten test pairs without knowing the method, on a scale from 1 (makes no sense) to 5 (fully convincing): #rating.methods.pairs().map(((name, r)) => [#(if name == "lime" { "LIME" } else { name }) #fixed(r.mean, digits: 1)]).join([, ]). #if "friedman_p" in rating [The differences are not clearly larger than chance (Friedman test, $p = #fixed(rating.friedman_p, digits: 2)$). ]I am a single rater and the author of the system, so this is an impression and not evidence.
]
