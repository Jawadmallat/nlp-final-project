// Shared by all parts of the report. Every number is read from results/*.json.
#let sim = json("../results/similarity.json")
#let faith = json("../results/explanation_faithfulness.json")
#let high = json("../results/explanation_highlights.json")
#let ali = json("../results/explanation_alignments.json")
#let err = json("../results/error_summary.json")
#let counts = json("../results/dataset_counts.json")
#let tuning = json("../results/tuning_summary.json")
#let rating = json("../results/human_rating_summary.json")

#let fixed(x, digits: 3) = {
  let s = str(calc.round(calc.abs(x), digits: digits))
  if not s.contains(".") and digits > 0 { s += "." }
  if digits > 0 { while s.split(".").at(1).len() < digits { s += "0" } }
  if x < 0 and float(s) != 0 { sym.minus + s } else { s }
}
#let signed(x, digits: 3) = if x > 0 { "+" + fixed(x, digits: digits) } else { fixed(x, digits: digits) }
#let pct(x, digits: 0) = fixed(100 * x, digits: digits) + "%"
#let ci(c, digits: 3) = "[" + fixed(c.at(0), digits: digits) + ", " + fixed(c.at(1), digits: digits) + "]"
#let pval(p) = if p < 0.001 { "<0.001" } else { fixed(p) }
#let ptext(p) = [$p$ #if p < 0.001 [< 0.001] else [#sym.eq #fixed(p)]]
#let rho(name, data: "stsb_test", metric: "spearman") = sim.at(name).at(data).at(metric).mean
#let rule = table.hline(stroke: 0.7pt)
#let thin = table.hline(stroke: 0.35pt)
