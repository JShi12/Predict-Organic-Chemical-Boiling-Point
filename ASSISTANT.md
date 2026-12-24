# Boiling-point assistant: model card

**What it is.** An MCP (Model Context Protocol) server, `boiling-point-mcp` (`src/boiling_point/assistant/`), whose
tools any MCP client can call, such as Claude Desktop or Claude Code. It answers two questions about organic
compounds: "what is the boiling point of X?" and "which compounds boil between A and B?". It returns a measured
value with its source when there is one. Otherwise, inside the validated domain, it returns the model's estimate
with a 90% interval; outside it, no estimate. The evaluation is in [`07_Assistant.ipynb`](07_Assistant.ipynb);
set-up is in the [README](README.md#7-ask-the-model-a-boiling-point-assistant).

**Intended use.** Screening and planning by researchers: a sourced value or a calibrated estimate for an acyclic
compound of C, H, N and O, and candidates to measure for a target boiling range. It isn't meant for safety or
process-design decisions, and it doesn't replace a measurement.

## Answers

| Status | Returned when | What the answer contains |
|---|---|---|
| measured | NIST has a value that passes the plausibility check, or a literature label passed the label audit | value, source; for NIST, the number of measurements and their range; a note if the sources disagree by more than the noise floor's 90th percentile |
| literature value, unverified | a label the audit kept but couldn't verify | the label with the audit's evidence, and the model's estimate if in domain |
| flagged | a label the audit excluded (e.g. a Joback estimate), or a NIST value that fails the plausibility check | the reason; the model's estimate if in domain; never presented as the boiling point |
| predicted | no measurement, inside the validated domain | estimate, 90% interval, similarity to training, three nearest measured analogues |
| outside domain | no measurement, outside the domain | the reasons and the three most similar training compounds, named without their boiling points, with an instruction not to estimate |

All values are normal boiling points at 1 atm, in kelvin and Celsius, rounded to 0.1 K.

## Model and validated domain

- **Model:** Ridge + XGBoost + neural-network ensemble on 43 curated RDKit descriptors (log-transformed size and
  shape terms) plus family. It is trained on the 1,236 literature labels that pass the label audit
  (`04_Label_Audit.ipynb`).
- **90% interval:** CV+ (Barber et al. 2021), calibrated per family (Mondrian). **P(in range)** is the share of the
  cross-conformal predictive distribution inside the range (Vovk et al. 2018).
- **Validated domain:** every rule must hold.
  - One neutral fragment of C, H, N and O, with no radicals or isotope labels.
  - Acyclic, at most 44 heavy atoms.
  - Family alkane, alkene/alkyne, alcohol or amine.
  - A combination of functional groups some training compound has.
  - Every N and O atom in a recognised group.
  - Nearest-neighbour similarity at least 0.4 (count Tanimoto, Morgan radius 2).
  - At most one OH group and at most two C–C multiple bonds.

## Performance

From `07_Assistant.ipynb`. "Held-out" means the five folds of the representation study's familiar regime (repeat
0), each predicted by the pipeline rebuilt without it; figures are mean ± SD over the folds.

| Check | Result |
|---|---|
| Lookups through the tool, with each fold's labels hidden | 18,504 of 18,504 correct (measured, unverified, flagged, held out, unsupported), summed over the folds |
| Held-out estimates, compounds the gate admits | MAE 6.325 ± 0.464 K; 90% coverage 0.950 ± 0.015; median width 28.3 K |
| Coverage and mean width by family | alkane 0.927, 19.2 K; alkene/alkyne 0.956, 28.7 K; alcohol 0.979, 47.9 K; amine 0.941, 62.8 K |
| P(in range), held-out compounds the gate admits | Brier skill 0.579 (20 K windows) and 0.769 (40 K); every reliability bin within 0.10 |
| In-domain external test: NIST values found by the assistant's lookup, never used for training or any choice | 27 compounds, 26 covered (0.963, Wilson 95% interval 0.82–0.99); MAE 5.91 K; 12 of them rest on one NIST measurement |
| Range search, share of achievable hits in the top 10 | 0.895 (20 K windows) and 0.960 (40 K); point-estimate ranking 0.908 and 0.963, molecular-weight rule 0.667 and 0.797, random 0.062 and 0.090 |
| End to end with a language model: gpt-4.1-mini as the client, 40 questions × 3 runs | mean pass rate 0.983 (95% CI 0.950–1.000); 0.017 of answers state a number no tool returned |

## Known failures and limitations

- **Narrow chemistry.** There are no rings, halogens, sulfur, carbonyls, esters, acids or nitriles in training, so
  most common solvents (toluene, acetone, ethyl acetate, dichloromethane) get no estimate. They are answered only
  when a measured value exists.
- **Polyols and polyenes are declined.** On held-out folds, compounds with two OH groups were covered 0.736 of the
  time (n = 53), and those with three or more C–C multiple bonds 0.611 (n = 18). Four of the five NIST polyols the
  earlier gate admitted were underestimated by 25.5–29.5 K.
- **Mono-alcohol intervals are wider than they need to be** (coverage 0.979, mean width 47.9 K), because the alcohol
  calibration residuals still include the declined polyols.
- **Amines have the widest intervals** (mean 62.8 K) and the least stable coverage: 0.941 ± 0.057 over folds, 0.870
  in the worst fold.
- **Allenes are typed as alkanes** in training and at query time, because no alkene pattern matches their central
  carbon. Their intervals are calibrated mostly on true alkanes: 6 of 8 admitted held-out allenes were covered.
- **The candidate pool comes from PubChem** and includes structures that aren't stable as pure substances, such as
  methanediamine. Range suggestions consider boiling point only: not stability, toxicity, cost or availability.
- **Unverified labels** (7) are returned as such. The most doubtful is N-methyloctan-1-amine at 351.7 K, only 10.5 K
  above a published value at 8 mmHg (`04_Label_Audit.ipynb`).
- **Stereochemistry is ignored by the model.** Stereoisomers get one estimate; measured values of individual
  stereoisomers are listed as variants.
- **Many NIST values rest on one measurement.** The answer always gives the number of measurements.
- **Names** are matched against local data first, then PubChem. Offline, an unknown name returns "not found" with
  near matches, and a misspelling may too.
- **Pressure.** Normal boiling points at 1 atm only; the assistant has no pressure correction.
- **Clients.** The end-to-end evaluation covers one client, gpt-4.1-mini. With it, 2 of 120 answers converted a
  range limit to °C themselves, and 1 gave a compound a name no tool returned. Outside-domain results first listed
  the analogues' boiling points, and the client repeated them in 5 of 6 such answers despite the warning. The tool
  now leaves them out, and those answers were re-recorded. That fix was made after seeing these questions, so it
  hasn't been tested on new ones. The number check compares values, so it can miss a number the client computed: one
  converted range limit passed because a listed compound boils at that temperature. Other clients may behave
  differently.

## Data sources and terms

- **Literature labels:** the boiling-point compilation in J. Chem. Educ., doi:10.1021/acs.jchemed.3c01040,
  merged with PubChem by name.
- **NIST Chemistry WebBook,** NIST Standard Reference Database Number 69: P.J. Linstrom and W.G. Mallard, Eds.,
  National Institute of Standards and Technology, Gaithersburg MD, 20899, doi:10.18434/T4D303. © U.S. Secretary of
  Commerce on behalf of the United States of America; copyright for NIST Standard Reference Data is governed by the
  Standard Reference Data Act. These values are not covered by the repository's MIT licence. Live lookups keep the
  WebBook's 5-second crawl delay (robots.txt). This project is not affiliated with NIST.
- **PubChem** (NCBI) PUG REST for name resolution: cached, at most 5 requests per second.
