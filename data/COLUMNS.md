# Column dictionary

Columns that aren't self-explanatory, for the data files that need them. Files with NIST values (`nist_*.csv`) come from the NIST Chemistry WebBook (SRD 69); the citation and terms are in the README's Data section.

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
representation study's NIST test set, and the label audit's NIST lookups.

| Column | Meaning |
|---|---|
| `use` | `study NIST test set` or `label audit` |
| `cmpdname` | Name the boiling point was looked up by |
| `nist_id` | NIST WebBook compound id (for the audit lookups, recovered by repeating the name search) |
| `nist_name` | NIST's name for that id |
| `nist_tb_median` | Audit lookups only: median of NIST's normal boiling points for that id (K), to confirm the repeated search found the same compound |
| `status` | `found`, `no_inchi` (the NIST page gives no InChI), `not_found`, or `error:<message>` |
| `structure_source` | `NIST WebBook`, or `PubChem (by CAS RN)` when the NIST page has no InChI and PubChem maps the CAS number to one structure |
| `inchi`, `inchikey` | The structure |
