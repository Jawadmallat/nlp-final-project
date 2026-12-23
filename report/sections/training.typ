#import "../lib.typ": *
The model is trained on STS-B train with a mean squared error loss between $hat(y) \/ 5$ and the human score divided by 5. The optimizer is AdamW with weight decay 0.01, batch size 32, a linear warm-up over 10% of the steps, linear decay, and gradient clipping at 1. The new parameters (word weights, gains, bias) use a learning rate of $10^(-2)$. Training runs for 4 epochs, and the epoch with the highest Spearman correlation on dev is kept.

*Hyperparameters* were chosen on dev only, with seed 42 (@tuningtable). The temperature grid first ended at 0.05; because this was the best value, 0.02 was added. The differences are very small: all #tuning.filter(t => t.model == "alignment").len() settings of the alignment model lie between #fixed(calc.min(..tuning.filter(t => t.model == "alignment").map(t => t.dev_spearman))) and #fixed(calc.max(..tuning.filter(t => t.model == "alignment").map(t => t.dev_spearman))). The chosen values are therefore good but not special. The siamese baseline received its own search over the same learning rates; $5 dot 10^(-5)$ was best for it.

#figure(
  {
    let find(rate, t) = tuning.find(r => r.model == "alignment" and r.learning_rate == rate and r.temperature == t).dev_spearman
    let rates = ((0.00001, $10^(-5)$), (0.00002, $2 dot 10^(-5)$), (0.00005, $5 dot 10^(-5)$))
    let best = calc.max(..tuning.filter(r => r.model == "alignment").map(r => r.dev_spearman))
    table(
      columns: 6,
      align: (left, right, right, right, right, right),
      rule,
      table.header([*Learning rate*], [$tau = 0.02$], [$0.05$], [$0.1$], [$0.2$], [*Siamese*]),
      thin,
      ..for (rate, label) in rates {
        (label, ..(0.02, 0.05, 0.1, 0.2).map(t => {
          let v = find(rate, t)
          if v == best { strong(fixed(v, digits: 4)) } else { fixed(v, digits: 4) }
        }), fixed(tuning.find(r => r.model == "siamese" and r.learning_rate == rate).dev_spearman, digits: 4))
      },
      rule,
    )
  },
  caption: [Hyperparameter search: Spearman correlation on STS-B dev (best epoch).],
) <tuningtable>

*Implementation.* The code uses PyTorch and Hugging Face Transformers for the encoder, and spaCy for the phrases. The alignment head, training loop, explanation methods, statistics and evaluation were written for this project. One training run takes about one minute on an Apple M5 laptop. The released model has #fixed(22.7, digits: 1) million parameters and is stored at half precision in 45 MB.
