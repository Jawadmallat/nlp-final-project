#import "../lib.typ": *
*Insights.* The questions from the introduction can be answered as follows.

- _RQ1._ Compared with a standard siamese model, the interpretable model loses no measurable accuracy. Compared with a black-box cross-encoder it loses #fixed(sim.cross_encoder.spearman_vs_alignment.difference, digits: 2) in Spearman correlation. If only the score matters, the cross-encoder is the better choice.
- _RQ2._ The best level depends on the purpose. The sentence level contributes most to accuracy, and it carries the direction of word effects as well as all levels together. The phrase level agrees best with the way people align sentences, but gives the least faithful word effects of the three. This is why the demo shows both: phrases to see _what corresponds_, and words to see _what moves the score_.
- _RQ3._ The alignment explanation is faithful in one respect, the direction of a word's effect, and not in another, the ranking of words by influence. Its phrase links agree well with human alignments. Its word highlights agree with human highlights for contradictions, but hardly for entailments.

Two results stand out. First, building a model from interpretable parts does not make its explanations faithful by itself. The channels are visible, but they are computed from contextual vectors, where every word influences every other. Second, faithfulness and plausibility really are different properties. Attention agrees best with human highlights and says least about direction, and the simple content-word rule looks plausible without explaining any model at all. An evaluation that only asks whether explanations look right would have chosen the wrong method.

*Practical advice.* For a quick explanation that shows direction, the alignment explanation is a good choice. If it matters which words have the most influence, occlusion or LIME should be used in spite of their cost; the demo offers occlusion as an option.

*Limitations.*
- The model is trained on one English dataset of short sentences. Longer texts and other languages were not tested.
- The deletion tests create unnatural sentences, on which the model may behave unusually. They also favour methods that delete words themselves.
- The human references measure related but not identical things: inference rationales in e-SNLI, chunk alignments in iSTS. There was no user study#if rating.rated > 0 [ beyond my own small rating].
- Three seeds show that training is stable but are too few to estimate its variance well. Only the main hyperparameters were tuned, and the gaps between settings are smaller than the uncertainty of the test set.
- The error categories come from rules, so they describe the surface of the pairs and not proven causes.

*Ethical considerations.* A similarity score can harm people when it is used as proof, for example in a plagiarism case or in automatic grading. The error analysis shows that the model gives high scores to sentences with opposite meanings, so a high score must not be the only basis for a decision. Explanations carry their own risk, because coloured words look convincing even when they are incomplete. The demo therefore states the limits of the model and includes two examples in which it fails. The training data are news, captions and forum posts, and how well the model works for other kinds of text or for language learners was not tested. The licences of some datasets are unclear, so the repository contains download scripts and no data.
