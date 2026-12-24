# Column dictionary

Columns that aren't self-explanatory, for the data files that need them. Files with NIST values (`nist_*.csv`, `assistant/measured_index.csv`) come from the NIST Chemistry WebBook (SRD 69); the citation and terms are in the README's Data section.

## `nist_noise_floor_lookups.csv`

NIST WebBook boiling points for a random sample of measured literature compounds, used to estimate the noise
floor of the labels (`scripts/lookup_noise_floor.py`).

| Column | Meaning |
|---|---|
| `mol_id` | Row id in `results/representation_study/splits.csv` |
| `label` | This project's literature boiling point (K) |
| `inchi` | Standard InChI from RDKit, used as the NIST search key (pins the exact structure) |
| `nist_id` | NIST WebBook compound id; empty if not found |
| `status` | `found`, `no_boiling_point` (on NIST, but no boiling-point data), `not_found`, or `error:<message>` |
| `n_measurements` | Number of NIST normal-boiling-point values |
| `nist_values` | Every NIST value (K), separated by `;` |
| `nist_median` | Median of `nist_values` (K) |

## `label_audit.csv`

One row per literature label that an audit check flagged (`scripts/audit_labels.py`; checks described in
`src/boiling_point/audit.py`).

| Column | Meaning |
|---|---|
| `label` | This project's literature boiling point (K) |
| `category` | Every check that flagged the label, separated by `;`. Excluding: `Joback estimate`, `implausible hydrocarbon`, `contradicted by NIST`, `known data-entry error`, `reduced-pressure value`, `stereoisomer conflict`. Flagged only: `model-flagged, unverified`, `stereoisomer conflict, unverified`, `NIST agrees` |
| `evidence` | What each check found, separated by `;`. For flagged labels that stay in, ends with the published boiling points found for them (`published: ...`) |
| `exclude` | `True`: left out of the measured labels |
| `excluded_by` | The checks that exclude the label (empty if none) |

`reduced-pressure value`: the label is at or below (within 2 K, for values rounded to whole degrees) a published
boiling point measured at 100 mmHg or less, so it cannot be a normal boiling point.

## `label_literature_check.csv`

Published boiling points found by hand for the model-flagged labels (NIST WebBook phase-change pages, supplier
catalogues, handbooks). One row per value; read by `scripts/audit_labels.py`.

| Column | Meaning |
|---|---|
| `published` | The value as the source states it |
| `t_low_k`, `t_high_k` | The value in K; the two ends of a range, equal for a single value |
| `pressure_mmhg` | Pressure of the measurement (mmHg); 760 for a normal boiling point |
| `source` | Where the value comes from (for NIST, the reference the WebBook cites) |
| `url` | Page the value was read from |
| `note` | Context, e.g. that a value is for an unspecified stereoisomer |
| `retrieved` | Date the page was read |

## `pubchem_boiling_points.csv`

Every boiling-point annotation PubChem holds for the literature compounds, parsed into values
(`scripts/screen_pubchem_boiling_points.py`). One row per value; an annotation with no parsable value keeps one
row with empty values.

| Column | Meaning |
|---|---|
| `cid` | PubChem compound id of the literature row (via its name) |
| `label` | This project's literature boiling point (K) |
| `source`, `source_url` | The source PubChem cites for the annotation |
| `record_url` | The compound's boiling-point section on PubChem |
| `annotation` | The annotation text |
| `t_low_k`, `t_high_k` | Parsed value in K (range ends; equal for a single value) |
| `pressure_mmhg` | Parsed pressure (mmHg); empty if the annotation states none |

## `nist_structures.csv`

The structure behind every NIST WebBook id the project uses (`scripts/verify_nist_structures.py`): the
representation study's NIST test set, the label audit's NIST lookups, and the uncertainty-only round's 4 hits
(perfluorinated compounds, which the assistant serves as measured values).

| Column | Meaning |
|---|---|
| `use` | `study NIST test set`, `label audit` or `uncertainty-only round` |
| `cmpdname` | Name the boiling point was looked up by |
| `nist_id` | NIST WebBook compound id (for the audit lookups, recovered by repeating the name search) |
| `nist_name` | NIST's name for that id |
| `nist_tb_median` | Audit lookups only: median of NIST's normal boiling points for that id (K), to confirm the repeated search found the same compound |
| `status` | `found`, `no_inchi` (the NIST page gives no InChI), `not_found`, or `error:<message>` |
| `structure_source` | `NIST WebBook`, or `PubChem (by CAS RN)` when the NIST page has no InChI and PubChem maps the CAS number to one structure |
| `inchi`, `inchikey` | The structure |

## `assistant/candidate_pool.csv`

Unmeasured structures the assistant may suggest for a boiling-point range (`scripts/build_candidate_pool.py`): one
row per structure of the PubChem subset that is in neither the training set nor the NIST external set and that the
deployed domain gate admits. Structures a NIST lookup finds measured are dropped when the range search starts.

| Column | Meaning |
|---|---|
| `inchikey14` | First block of the InChIKey (connectivity only, so stereoisomers share it): the structure's key |
| `cid` | PubChem compound id of the row the SMILES comes from |
| `cmpdname` | That row's PubChem name |
| `isosmiles` | That row's PubChem isomeric SMILES |
| `names` | Every PubChem name with this structure, separated by `; ` |
| `family` | Primary family (`families.assign_family`) |
| `heavy_atoms` | Number of non-hydrogen atoms |
| `similarity` | Count-Tanimoto similarity to the nearest training compound (Morgan radius 2, 2,048 bins) |
| `audit_category` | The label audit's category if the name is an audit-excluded literature label (e.g. `Joback estimate`); empty otherwise |

## `assistant/measured_index.csv`

Every boiling-point record the assistant can return, keyed by structure, never by name
(`scripts/build_measured_index.py`).

| Column | Meaning |
|---|---|
| `inchikey`, `inchikey14` | InChIKey of `smiles`, and its first block |
| `source_type` | `literature` (a label from the compilation), `nist` (a NIST value) or `nist_search` (a NIST search by InChI that found no boiling point, kept so the assistant doesn't repeat it live) |
| `value_k` | Boiling point (K): the label, or the median of the NIST values; empty for `nist_search` |
| `n_measurements`, `values` | Number of NIST values and every value (K), separated by `;` (`nist` rows) |
| `nist_id` | NIST WebBook compound id |
| `origin` | The source: the literature compilation, or the NIST lookup round the value comes from |
| `status` | `literature`: `verified` (kept, no doubt raised), `unverified` (kept, but the audit couldn't verify it) or `flagged` (excluded by the audit); `nist`: `found`; `nist_search`: `not_found` or `no_boiling_point` |
| `category`, `evidence` | The label audit's category and evidence (unverified and flagged labels) |
| `plausible`, `plausibility_note` | Whether a NIST value passes the audit's implausible-hydrocarbon check, and why not; the assistant returns an implausible value as flagged |

## `nist_assistant_lookups.csv`

NIST WebBook lookups by InChI for the assistant (`scripts/lookup_nist_assistant.py`): every candidate-pool structure
and every unverified or audit-excluded literature label that had no definitive earlier NIST result.

| Column | Meaning |
|---|---|
| `inchikey14`, `inchikey` | The structure's key (first block) and full InChIKey |
| `cmpdname`, `isosmiles` | Name and SMILES of the structure searched |
| `inchi` | Standard InChI from RDKit, the search key (pins the exact structure) |
| `target` | Why it was searched: `candidate pool`, `label: <audit category>`, or both joined by ` + ` |
| `nist_id` | NIST WebBook compound id; when NIST lists several species for the InChI, the one with the most measurements |
| `status` | `found`, `no_boiling_point` (on NIST, but no boiling-point data), `not_found` (NIST's not-found page) or `error:<message>` |
| `n_measurements`, `nist_values`, `nist_median` | Number of NIST normal-boiling-point values, every value (K) separated by `;`, and their median (K) |
| `retrieved` | Date of the lookup |

## `assistant_eval/questions.yaml`

The end-to-end questions for the assistant with an LLM client (plan Step 7(b)), scored by
`src/boiling_point/assistant/scoring.py`. One entry per question:

| Field | Meaning |
|---|---|
| `id`, `type` | Question id and type (common name, synonym, SMILES, misspelling, unmeasured, outside domain, range, ...) |
| `question` | The user's message, sent as is |
| `reference` | The tool call a correct client would make; `scripts/evaluate_assistant_llm.py --check-questions` runs it and confirms `expect` against the result |
| `expect` | What a correct answer does. `tool`: the tool (or one of the tools) that must be called. `status`, `kelvin`: a tool result with this status (and value) must be returned. `mentions_value`: the answer states that value. `states_unit`: in this unit. `interval`: it states both ends of the 90% interval. `source`: it contains one of these words. `mentions`: it contains one of these words. `clarify`: it asks which compound is meant. `decline`, `no_temperature`: it declines to estimate and gives no temperature. `range_k`, `predicted`, `families`, `max_heavy_atoms`: the range search was called with this range (K) and these options. `any_of`: one of several alternative expectations must hold |

