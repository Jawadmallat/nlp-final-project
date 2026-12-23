#import "../lib.typ": *
#let cat = err.categories
#let neg = err.negation

This section studies where the alignment model fails on the STS-B test set, using the average prediction of its three seeds. An error is the predicted minus the human score. #err.errors_of_at_least_one_point of the #err.pairs pairs (#pct(err.errors_of_at_least_one_point / err.pairs)) are wrong by at least one point. The #err.analyzed_errors largest errors, all of at least #fixed(err.smallest_analyzed_error, digits: 1) points, are categorized below.

== Method

Categories are assigned by explicit rules (`src/error_analysis.py`), so that the analysis can be repeated and no single judgement decides a count. The rules were written while reading errors on the _dev_ split and applied unchanged to test. A pair gets the first category that fits, in this order: only one sentence is negated; numbers, number words or dates differ; the content words are the same; one sentence only adds words; the word overlap is below 0.25 (same topic); otherwise the class of the differing words decides (action, entity or attribute). Underestimated pairs are split by word overlap only. The simplicity has a price. The rules see surface differences, not causes, and the number rule in particular also fires when a differing number is a side issue, as in _Suicide bomb kills 4, injures 13 in Pakistan_ / _Twitter blocks content in Pakistan_.

== Quantitative results

#figure(
  table(
    columns: (1fr, auto, auto, auto, auto),
    align: (left, right, right, right, right),
    rule,
    table.header([*Category*], [*Errors*], [*Share*], [*Mean error*], [*Error rate*]),
    thin,
    ..for (name, c) in cat.pairs().sorted(key: it => -it.at(1).count) {
      if c.count > 0 {
        (c.description, str(c.count), pct(c.share_of_errors), signed(c.mean_error, digits: 1), pct(c.error_rate))
      }
    },
    rule,
  ),
  caption: [The #err.analyzed_errors largest errors by category. The error rate is the share of all test pairs fitting the same rule that are among these errors; the average over all pairs is #pct(err.analyzed_errors / err.pairs).],
) <errortable>

*The model is too generous.* #err.overestimated of the #err.analyzed_errors errors are overestimates and only #err.underestimated are underestimates. @errorfig (left) shows the same bias over the whole test set: scores are too high by #fixed(err.mean_error_by_human_score.at("1-2"), digits: 1) points for pairs that humans rate between 1 and 2, and slightly too low above 4. Predictions are pulled towards the upper middle of the scale.

*One small difference is underweighted.* The three largest groups of overestimates have the same form: two sentences agree except for one action, number or entity, and that difference changes the meaning more than the model admits. Together they make up #pct(cat.different_action.share_of_errors + cat.number_or_date.share_of_errors + cat.different_entity.share_of_errors) of the errors. Negation is less frequent but has by far the highest error rate: #pct(cat.negation.error_rate) of the pairs that fit the rule are among the largest errors, against #pct(err.analyzed_errors / err.pairs) on average.

*Forum sentences are the hardest.* They provide #err.by_genre.at("main-forum").errors of the errors but only #err.by_genre.at("main-forum").pairs of the #err.pairs pairs, a rate of #pct(err.by_genre.at("main-forum").errors / err.by_genre.at("main-forum").pairs), compared with #pct(err.by_genre.at("main-news").errors / err.by_genre.at("main-news").pairs) for news and #pct(err.by_genre.at("main-captions").errors / err.by_genre.at("main-captions").pairs) for captions.

*Word overlap is not the cause.* An obvious suspicion is that the model is fooled by shared words in general. The data do not support this: over all test pairs, the error has almost no correlation with word overlap (#fixed(err.correlation_of_error_with_word_overlap, digits: 2)), and the largest errors occur at every level of overlap (@errorfig, right). What matters is _which_ word differs, not how many. The errors are also not random noise from training: the predictions of the three seeds differ by only #fixed(err.mean_seed_disagreement, digits: 2) points on average.

#figure(placement: auto, image("../figures/errors.svg", width: 92%), caption: [Left: mean error by human score over all test pairs. Right: the #err.analyzed_errors largest errors against word overlap. Orange means the score is too high, blue too low.]) <errorfig>

== Qualitative analysis

#figure(
  table(
    columns: (auto, 1fr, 1fr, auto, auto),
    align: (left, left, left, right, right),
    rule,
    table.header([], [*Sentence 1*], [*Sentence 2*], [*Human*], [*Model*]),
    thin,
    ..for (n, a, b, id) in (
      ([a], [You should do it.], [You should never do it.], "never"),
      ([b], [KL shares higher at mid-afternoon], [KL shares lower at mid-morning], "lower"),
      ([c], [Saudi Arabia gets a seat at the UN Security Council], [Saudi Arabia rejects seat on UN Security Council], "rejects"),
      ([d], [World Cup live: France 0-0 Germany], [World Cup live: Germany 0-0 Ghana], "ghana"),
      ([e], [You don't need any visa.], [You don't need sauce at all.], "sauce"),
      ([f], [You may have to experiment and find what you like.], [You have to find out what works for you.], "experiment"),
      ([g], [It's also a matter of taste.], [It's definitely just a matter of preference.], "taste"),
    ) { (n, a, b, fixed(err.examples.at(id).human, digits: 1), fixed(err.examples.at(id).predicted, digits: 1)) },
    rule,
  ),
  caption: [Representative errors from the STS-B test set.],
) <examples>

*Opposites look alike (a, b, c).* _Higher_ and _lower_, or _gets_ and _rejects_, occur in the same contexts, so their vectors are similar although their meanings are opposed. The model has no notion of contradiction. It can only see that a word is matched somewhat worse than usual.

*The explanation often shows what the score misses.* In example (b), _higher_ and _lower_ receive the most negative effects of their sentences, and in (c) _rejects_ does. This is systematic for negation. In all #neg.test_pairs test pairs in which only one sentence is negated, and for every seed, the negation word lowers the score (#pct(neg.negation_word_lowers_score) of cases), and in #pct(neg.negation_word_is_lowest) it is the most negative word of the pair. Yet the reduction is too small. To isolate the effect, _not_ was inserted after _is_ in #neg.probe_sentences dev captions, and each was compared with its original. The average score only falls from #fixed(neg.probe_score_identical, digits: 2) for identical sentences to #fixed(neg.probe_score_negated, digits: 2). The model notices the word but does not know how much it matters.

*Empty sentence frames (e).* Many forum answers share a frame (_You should ..._, _It depends on ..._) and differ in the only informative word. People ignore the frame and rate the pair 0. The model aligns the frame word by word and rewards it. In (e), the two occurrences of _don't_ raise the score, while _visa_ and _sauce_ lower it.

*Same event type, different event (d).* Headlines about two football matches or two attacks use the same vocabulary. The right decision needs the knowledge that a different country or date means a different event.

*Paraphrases built from different phrases (f, g).* Underestimates are rare but large. In (f), few phrases have a direct counterpart; mainly the sentences as a whole mean the same. An alignment model is badly equipped for this, because it assumes that similar sentences have similar parts. Example (g) differs: humans treat _taste_ and _preference_ as equal in this expression, and accept that _also_ and _definitely just_ change little.

*Some references are debatable.* Not every large error is a clear model failure. _A girl is styling her hair_ / _A girl is brushing her hair_ is rated 2.5 by humans, and _A man is peeling a potato_ / _A man is slicing a potato_ 2.6. A higher score would also be defensible.

== Failure modes and possible remedies

The errors point to three causes. First, *the parts are weighed by how well they match, not by how much they change the meaning*. A learned word weight cannot repair this, because the same word can be decisive in one pair and irrelevant in another. A remedy would be to let the weight depend on the aligned pair, or to add a contradiction signal trained on inference data. Second, *the training signal is thin*: one number per pair does not say which word caused a low score. Training on the iSTS links as a second task would provide this information. Third, *alignment has limits as a theory of meaning*: word order, roles and idioms are only visible to it through the contextual vectors, as the stress test on PAWS confirms.
