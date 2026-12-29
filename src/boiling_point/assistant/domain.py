"""The validated domain: which molecules get a model estimate.

A molecule is in domain only if every rule holds:
- one neutral fragment, no radicals, elements C/H/N/O only, no isotope labels;
- no rings, at most 44 heavy atoms (the training range);
- its primary family (families.assign_family) is one of the four trained
  families, so pure ethers (family "ether") are declined;
- its set of functional groups (families.FAMILY_PATTERNS) occurs together in
  at least one training compound. A primary family alone isn't enough:
  assign_family ranks alcohol and amine above ester, ketone and nitrile, so
  diacetone alcohol (a ketone) would pass; and checking groups one at a time
  would admit amino-ethers, which training never had;
- every N and O atom lies in a recognised group (a match of some
  families.FAMILY_PATTERNS pattern). No training compound of the trained
  families has an N or O atom outside one, but the patterns can't see an
  N-nitroso, hydrazine, peroxide or nitrite linkage, so without this rule
  diallylnitrosamine would pass as an alkene;
- nearest-neighbour count-Tanimoto similarity to the training set of at least
  2/5 (Morgan radius 2, 2,048 bins, as in the representation study), compared
  exactly as integers (5 x shared >= 2 x union), so 0.4 itself is admitted;
- multiplicity rules (the tightened gate): at most one OH group and at most two
  carbon-carbon double or triple bonds. Added after the tool-level evaluation
  (scripts/evaluate_assistant.py, plan Step 7(a)): on the familiar held-out
  folds the 90% intervals covered 0.74 of admitted diols and 0.61 of admitted
  compounds with three or more C-C multiple bonds, and on the NIST external
  set the gate's MAE trigger fired because of four polyols. `multiplicity=False`
  gives the original gate, which the evaluation reports alongside.

The 0.4 threshold comes from the representation study's coverage by similarity
(docs/assistant_plan.md, Facts; re-checked for the deployed model by
scripts/ensemble_cvplus.py).
"""
from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np
from rdkit import Chem, RDLogger

from .. import families, representations as rep

TRAINED_FAMILIES = ("alkane", "alkene/alkyne", "alcohol/phenol", "amine")
ALLOWED_ELEMENTS = frozenset({"C", "H", "N", "O"})
MAX_HEAVY_ATOMS = 44
MAX_OH_GROUPS = 1
MAX_CC_MULTIPLE_BONDS = 2
SIMILARITY_THRESHOLD = Fraction(2, 5)
N_ANALOGUES = 3

_GROUP_PATTERNS = [(name, [Chem.MolFromSmarts(p) for p in patterns]) for name, patterns in families.FAMILY_PATTERNS]
_OH = Chem.MolFromSmarts(dict(families.FAMILY_PATTERNS)["alcohol/phenol"][0])


def parse(smiles: str):
    """RDKit molecule, or None if the SMILES can't be parsed (quietly)."""
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    RDLogger.DisableLog("rdApp.*")
    try:
        return Chem.MolFromSmiles(smiles.strip())
    finally:
        RDLogger.EnableLog("rdApp.*")


def functional_groups(mol) -> frozenset:
    """Names of every families.FAMILY_PATTERNS group the molecule matches
    (empty for an alkane)."""
    return frozenset(name for name, patterns in _GROUP_PATTERNS if any(mol.HasSubstructMatch(p) for p in patterns))


def structural_reasons(mol) -> list:
    """Every structural rule the molecule breaks, as user-facing reasons
    (empty if all hold). Family and group rules are checked separately."""
    reasons = []
    if len(Chem.GetMolFrags(mol)) > 1:
        reasons.append("more than one fragment (a mixture or salt)")
    if Chem.GetFormalCharge(mol) != 0:
        reasons.append("charged species")
    elif any(a.GetFormalCharge() for a in mol.GetAtoms()):
        reasons.append("charge-separated structure (e.g. a nitro group); the training compounds had none")
    if any(a.GetNumRadicalElectrons() for a in mol.GetAtoms()):
        reasons.append("radical")
    other = sorted({a.GetSymbol() for a in mol.GetAtoms()} - ALLOWED_ELEMENTS)
    if other:
        reasons.append(f"contains elements outside C, H, N, O: {', '.join(other)}")
    if any(a.GetIsotope() for a in mol.GetAtoms()):
        reasons.append("isotope-labelled")
    if mol.GetRingInfo().NumRings() > 0:
        reasons.append("contains a ring; the model was trained on acyclic compounds only")
    n_heavy = mol.GetNumHeavyAtoms()
    if n_heavy > MAX_HEAVY_ATOMS:
        reasons.append(f"{n_heavy} heavy atoms; the model was trained on at most {MAX_HEAVY_ATOMS}")
    return reasons


def unrecognised_heteroatoms(mol) -> list:
    """Symbols of the N and O atoms that no families.FAMILY_PATTERNS pattern
    match covers, e.g. both atoms of an N=O."""
    covered = {i for _, patterns in _GROUP_PATTERNS for p in patterns
               for match in mol.GetSubstructMatches(p) for i in match}
    return [a.GetSymbol() for a in mol.GetAtoms() if a.GetSymbol() in ("N", "O") and a.GetIdx() not in covered]


def oh_groups(mol) -> int:
    return len({match[0] for match in mol.GetSubstructMatches(_OH)})


def cc_multiple_bonds(mol) -> int:
    return sum(1 for b in mol.GetBonds()
               if b.GetBondType() in (Chem.BondType.DOUBLE, Chem.BondType.TRIPLE)
               and b.GetBeginAtom().GetAtomicNum() == 6 and b.GetEndAtom().GetAtomicNum() == 6)


def multiplicity_reasons(mol) -> list:
    """The tightened gate's rules, as user-facing reasons."""
    reasons = []
    n_oh, n_cc = oh_groups(mol), cc_multiple_bonds(mol)
    if n_oh > MAX_OH_GROUPS:
        reasons.append(f"{n_oh} OH groups: in testing, the model's estimates and intervals were unreliable for "
                       "compounds with more than one OH group (diols, polyols)")
    if n_cc > MAX_CC_MULTIPLE_BONDS:
        reasons.append(f"{n_cc} carbon-carbon double or triple bonds: in testing, the model's intervals were "
                       "unreliable for compounds with more than two")
    return reasons


@dataclass
class DomainResult:
    in_domain: bool
    reasons: list
    similarity: Fraction = None
    family: str = None
    groups: tuple = ()
    heavy_atoms: int = None
    analogues: list = field(default_factory=list)
    distinct_analogues: list = field(default_factory=list)

    @property
    def similarity_value(self):
        return None if self.similarity is None else float(self.similarity)


class DomainChecker:
    """The gate, fitted to one training set.

    train: a table with columns isosmiles, cmpdname, boiling_point_kelvin and
    family (results/representation_study/splits.csv has them); `verified` marks
    the rows that may be offered as analogues (the kept-but-unverified labels
    are not)."""

    def __init__(self, train, verified=None, threshold: Fraction = SIMILARITY_THRESHOLD, multiplicity: bool = True):
        self.threshold = Fraction(threshold)
        self.multiplicity = multiplicity
        self.train = train.reset_index(drop=True)
        self.model_smiles = [rep.model_smiles(s) for s in self.train["isosmiles"]]
        self.fp = np.asarray(rep.morgan_counts(self.model_smiles), dtype=np.int64)
        self.verified = (np.ones(len(self.train), dtype=bool) if verified is None
                         else np.asarray(verified, dtype=bool))
        mols = [Chem.MolFromSmiles(s) for s in self.train["isosmiles"]]
        in_family = self.train["family"].isin(TRAINED_FAMILIES).to_numpy()
        self.group_sets = {functional_groups(m) for m, keep in zip(mols, in_family) if keep}
        self.seen_groups = frozenset().union(*self.group_sets)

    def nearest(self, smiles: str):
        """(best similarity as a Fraction, similarity per training row as
        floats) for one molecule, on the study's fingerprint of its model
        SMILES (stereochemistry and isotope labels removed)."""
        q = np.asarray(rep.morgan_counts([rep.model_smiles(smiles)]), dtype=np.int64)[0]
        num = np.minimum(q, self.fp).sum(axis=1)
        den = np.maximum(q, self.fp).sum(axis=1)
        sim = np.where(den > 0, num / np.where(den > 0, den, 1), 0.0)
        top = np.flatnonzero(sim >= sim.max() - 1e-12)     # exact max among float near-ties
        best = max(Fraction(int(num[i]), int(den[i])) for i in top if den[i] > 0)
        return best, sim

    def check(self, smiles: str) -> DomainResult:
        mol = parse(smiles)
        if mol is None:
            return DomainResult(False, ["could not parse the structure"])
        reasons = structural_reasons(mol)
        if self.multiplicity:
            reasons += multiplicity_reasons(mol)
        family = families.assign_family(Chem.MolToSmiles(mol))
        groups = functional_groups(mol)
        if family not in TRAINED_FAMILIES:
            reasons.append(f"family '{family}' was not in the training data "
                           f"(trained: {', '.join(TRAINED_FAMILIES)})")
        unseen = sorted(groups - self.seen_groups)
        if unseen:
            reasons.append(f"contains groups no training compound has: {', '.join(unseen)}")
        elif not any(groups <= s for s in self.group_sets):
            reasons.append(f"no training compound has this combination of groups: {' + '.join(sorted(groups))}")
        odd = unrecognised_heteroatoms(mol)
        if odd:
            counts = ", ".join(f"{odd.count(e)} {e}" for e in ("N", "O") if e in odd)
            reasons.append(f"{counts} atom(s) outside any recognised functional group (e.g. in an N-nitroso, "
                           "hydrazine or peroxide linkage); no training compound has such atoms")
        best, sim = self.nearest(Chem.MolToSmiles(mol))
        if best < self.threshold:
            reasons.append(f"too dissimilar to the training compounds (nearest similarity {float(best):.2f}, "
                           f"needs at least {float(self.threshold):.2f})")
        return DomainResult(not reasons, reasons, best, family, tuple(sorted(groups)), mol.GetNumHeavyAtoms(),
                            self.analogues(sim), self.analogues(sim, distinct=True))

    def analogues(self, sim, distinct: bool = False) -> list:
        """The N_ANALOGUES most similar verified training compounds (ties by
        row). distinct: one per structure with stereo and isotope labels
        removed (the first by row). Stereoisomers and isotopic variants share a
        fingerprint, so they always tie on similarity; without their boiling
        points (outside-domain results) they would read as one compound listed
        twice."""
        rows = np.flatnonzero(self.verified)
        order = rows[np.lexsort((rows, -sim[rows]))]
        if distinct:
            first = {}
            for i in order:
                first.setdefault(self.model_smiles[i], i)
                if len(first) == N_ANALOGUES:
                    break
            top = list(first.values())
        else:
            top = order[:N_ANALOGUES]
        t = self.train
        return [{"name": t["cmpdname"].iloc[i], "smiles": t["isosmiles"].iloc[i],
                 "boiling_point_kelvin": float(t["boiling_point_kelvin"].iloc[i]), "similarity": float(sim[i])}
                for i in top]
