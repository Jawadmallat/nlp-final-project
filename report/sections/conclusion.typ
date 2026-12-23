#import "../lib.typ": *
This project asked whether a similarity model can explain its scores, and whether the explanations are faithful and plausible. The answer is a qualified yes. A model that computes its score from word, phrase and sentence alignments is as accurate as a standard siamese model. Its explanations show correctly in which direction words move the score, and its phrase links agree with human alignments. They do not rank words well by influence, and the model itself undervalues small differences that change the meaning, such as a negation, an opposite or a different number.

Three next steps follow from these results:

+ *Train on alignments.* Adding the human links and chunk scores of iSTS as a second training goal addresses the finding that training on scores alone made the alignments slightly worse.
+ *Model contradiction.* A fourth channel trained on inference data could react to opposites and negation, which have the highest error rate.
+ *Test with users.* Whether these explanations help people to notice wrong scores can only be answered by a study with several independent participants.
