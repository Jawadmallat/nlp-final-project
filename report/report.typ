// Compile from the repository root: python report/build.py
#import "lib.typ": *

#set document(title: "Explaining Sentence Similarity with Word, Phrase and Sentence Alignments", author: "Jawad Mallat")
#set page(paper: "a4", margin: (x: 2.3cm, y: 2.2cm), numbering: "1")
#set text(font: "New Computer Modern", size: 10.5pt, lang: "en")
#set par(justify: true, leading: 0.58em)
#set heading(numbering: "1.1")
#show heading.where(level: 1): set text(size: 13pt)
#show heading.where(level: 2): set text(size: 11pt)
#show heading: set block(above: 1.15em, below: 0.65em)
#show figure.caption: set text(size: 9.3pt)
#show figure: set block(above: 1.1em, below: 1.1em)
#show table: set text(size: 9.3pt)
#set table(stroke: none, inset: (x: 5pt, y: 3.2pt))
#show link: set text(fill: rgb("#1f5fa8"))

#align(center)[
  #text(size: 16pt, weight: "bold")[Explaining Sentence Similarity with\ Word, Phrase and Sentence Alignments]
  #v(0.3em)
  Jawad Mallat \
  #text(size: 9.5pt)[NLP final project, option 6: Semantic Textual Similarity with Explainability. December 2026]
]

#include "sections/abstract.typ"

= Introduction

Systems for search, plagiarism detection and question matching need to know how similar two sentences are. Neural models do this well, but they return a bare number. A teacher who sees "4.3 out of 5" for two student answers cannot tell whether the model reacted to the shared idea or only to shared words. Without a reason, errors are hard to notice and hard to fix.

This project builds a semantic textual similarity (STS) system that scores two English sentences from 0 (unrelated) to 5 (same meaning) and shows which words and phrases match or differ. An explanation can fail in two separate ways. It may not describe what the model really computed, or it may be correct but meaningless to people. Following #cite(<jacovi2020>, form: "prose"), I treat these as two properties, _faithfulness_ and _plausibility_, and measure each with its own data. Three questions guide the work:

- *RQ1.* How much accuracy does an interpretable alignment model lose compared with a standard siamese model and a black-box cross-encoder?
- *RQ2.* Which level of alignment (word, phrase or sentence) contributes most to accuracy, and which explains best?
- *RQ3.* Are the explanations faithful to the model, and do they agree with human annotations?

The contributions are a small model whose score is computed only from three visible alignments, a comparison of five explanation methods under the same tests, an analysis of #err.analyzed_errors errors, and an interactive demo.

= Related Work

*Sentence similarity.* The STS Benchmark collects pairs from the SemEval STS tasks of 2012 to 2017 and is the standard test for this problem @cer2017. SICK adds pairs built around compositional phenomena such as negation @marelli2014, and PAWS contains pairs with nearly identical words but often different meanings @zhang2019paws. Cross-encoders, which read both sentences together with a pre-trained transformer such as BERT @devlin2019 or RoBERTa @liu2019, are accurate but give no intermediate result to inspect. Sentence-BERT encodes each sentence alone and compares the two vectors by cosine @reimers2019. MiniLM @wang2020 and MPNet @song2020 are encoders often used in this way.

*Alignment as computation.* Aligning words before comparing them is an old idea that also works in neural models. The decomposable attention model compares softly aligned words and adds up the results @parikh2016, and BERTScore matches the contextual vectors of two texts word by word @zhang2020bertscore. The model in this project follows the same principle, at three levels and with a learned importance for each word.

*Explaining similarity.* The interpretable STS task (iSTS) asked systems to align chunks of two sentences and to label and score each link @agirre2016; its annotations serve here as human reference explanations. For siamese encoders, #cite(<moeller2023>, form: "prose") derive attributions to pairs of tokens from integrated gradients, and #cite(<opitz2022>, form: "prose") split sentence embeddings into parts tied to semantic features such as negation. #cite(<vamvas2023>, form: "prose") highlight words that cause semantic differences without supervision, and report a robust correlation with human labels for an approach based on word alignment.

*Evaluating explanations.* LIME explains any classifier with a local linear model @ribeiro2016. Attention weights are popular as explanations, but whether they deserve that role is disputed @jain2019 @wiegreffe2019. ERASER measures faithfulness by deleting or keeping the words an explanation selects, and plausibility by comparing with human rationales @deyoung2020. e-SNLI provides such rationales for inference pairs @camburu2018. I use both ideas.

= Methodology <method>

== Data and preprocessing

#figure(
  table(
    columns: (auto, auto, auto, 1fr),
    align: (left, right, right, left),
    rule,
    table.header([*Dataset*], [*Pairs*], [*Used*], [*Role*]),
    thin,
    [STS-B train / dev / test], [5,749 / 1,500 / 1,379], [all], [training, model selection, final test (score 0--5)],
    [SICK test], [#counts.sick_test.raw], [#counts.sick_test.kept], [transfer to new data (score 1--5)],
    [PAWS-Wiki test], [#counts.paws_test.raw], [#counts.paws_test.kept], [stress test: same words, different meaning (binary)],
    [e-SNLI test], [#counts.esnli_test.raw], [#counts.esnli_test.sampled], [human word highlights],
    [iSTS train], [#counts.ists_train.raw], [#counts.ists_train.kept], [choice of alignment thresholds],
    [iSTS test], [#counts.ists_test.raw], [#counts.ists_test.kept], [human chunk alignments],
    rule,
  ),
  caption: [Datasets. "Used" is what remains after removing pairs that share a sentence with STS-B train or dev.],
) <data>

#include "sections/data.typ"

== Alignment model

#figure(placement: auto, image("figures/example.svg", width: 70%), caption: [Explanation of one pair by the model: phrase alignments with their similarity. Dashed phrases have no counterpart.]) <example>

Both sentences pass separately through the same encoder, MiniLM with 6 layers and #fixed(22.7, digits: 1) million parameters, already pre-trained on sentence pairs. Word vectors are the mean of their sub-word vectors. Three similarities, called channels, are computed from them.

*Word channel.* Let $s_(i j)$ be the cosine between word $i$ of sentence A and word $j$ of sentence B. Each word is softly aligned with the other sentence, and its match is the expected similarity
$ m_i = sum_j a_(i j) s_(i j), quad a_(i j) = "softmax"_j (s_(i j) \/ tau) . $
The channel is the weighted average $sum_i w_i m_i$, computed in both directions and averaged. The word weights $w_i$ are positive, sum to 1 and come from one learned linear layer, so the model can learn that _guitar_ matters more than _the_.

*Phrase channel.* The same computation with phrase vectors, which are weighted means of their word vectors. A phrase weighs as much as its words together.

*Sentence channel.* The cosine of the two mean-pooled sentence vectors, as in Sentence-BERT.

The score combines the channels $c_k$ with positive gains $g_k$ and a bias $b$:
$ hat(y) = 5 dot sigma (b + sum_k g_k c_k), quad g_k > 0 . $
Because the gains are positive, a better match can never lower the score. The alignments shown to the user are therefore the numbers from which the score is computed. They still depend on contextual vectors: the vector of one word also carries information about its neighbours. This is why faithfulness has to be measured and cannot simply be claimed.

== Explanation methods <methods>

Every method assigns each word a signed value: positive if the word raises the score, negative if it lowers it.

- *Alignment (this work).* The first-order effect of a word on the score, with the encoder output held fixed. In the word channel this is $1/2 g w_i (m_i - macron(m))$: a word helps if it is matched better than the average of its sentence, $macron(m)$. The phrase channel is split in the same way and shared among the words of each phrase; the effect on the sentence cosine is its derivative with respect to the weight of a word. It needs one forward pass, and each channel can also be used alone.
- *Occlusion.* The drop in score when a word is really deleted.
- *LIME.* A ridge regression on #faith.lime_samples randomly shortened versions of the pair, weighted by their closeness to the original @ribeiro2016, implemented for this project.
- *Attention.* The attention a word receives in the last layer. It has no sign.
- *Random.* Random values, as a control.

== Training and implementation

#include "sections/training.typ"

= Experiments

#include "sections/experiments.typ"

= Error Analysis

#include "sections/errors.typ"

= Discussion

#include "sections/discussion.typ"

= Conclusion and Future Work

#include "sections/conclusion.typ"

#bibliography("references.bib", style: "apa", title: "References")
