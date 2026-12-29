"""The assistant's validated-domain check, on the real training set."""
from fractions import Fraction

import pytest

from boiling_point import representations as rep
from boiling_point.assistant import domain, sources


@pytest.fixture(scope="module")
def checker():
    train = sources.load_training()
    return domain.DomainChecker(train, verified=train["verified"])


def reasons(checker, smiles):
    result = checker.check(smiles)
    assert not result.in_domain, f"{smiles} should be outside the domain"
    return " | ".join(result.reasons)


def test_ethanol_is_in_domain(checker):
    result = checker.check("CCO")
    assert result.in_domain and result.reasons == []
    assert result.similarity == 1 and result.family == "alcohol/phenol"


@pytest.mark.parametrize("smiles, expected", [
    ("Cc1ccccc1", "ring"),                                   # toluene
    ("ClCCl", "elements outside C, H, N, O: Cl"),             # dichloromethane
    ("CCB(CC)CC", "elements outside C, H, N, O: B"),          # triethylborane
    ("[2H]C([2H])([2H])[2H]", "isotope-labelled"),            # deuterated methane
    ("C" * 45, "45 heavy atoms"),                            # pentatetracontane
    ("CCOC(C)=O", "family 'ester'"),                         # ethyl acetate
    ("CC(=O)CC(C)(C)O", "groups no training compound has: ketone/aldehyde"),   # diacetone alcohol
    ("OCCNCCO", "combination of groups: alcohol/phenol + amine"),               # diethanolamine
    ("COCCN", "combination of groups: amine + ether"),                          # 2-methoxyethylamine
    ("CCOCC", "family 'ether'"),                             # diethyl ether
    ("CCO.O", "more than one fragment"),
    ("C[NH3+]", "charged species"),
    ("C[N+](=O)[O-]", "charge-separated"),                   # nitromethane: neutral, but a nitro group
    ("OCCO", "2 OH groups"),                                 # ethylene glycol: the tightened gate's polyol rule
    ("OCC(O)CO", "3 OH groups"),                             # glycerol
    ("OCCOCCO", "2 OH groups"),                              # diethylene glycol
    ("C=CC=CC=C", "3 carbon-carbon double or triple bonds"),  # hexa-1,3,5-triene
    ("C#CC#CC#C", "3 carbon-carbon double or triple bonds"),  # hexa-1,3,5-triyne
    ("C=CCN(CC=C)N=O", "2 N, 1 O atom(s) outside any recognised functional group"),  # diallylnitrosamine
    ("C=CCON=O", "1 N, 2 O atom(s) outside any recognised functional group"),        # allyl nitrite
    ("not a molecule", "could not parse"),
])
def test_declined_with_the_reason(checker, smiles, expected):
    assert expected in reasons(checker, smiles)


def test_similarity_of_exactly_two_fifths_is_admitted(checker):
    result = checker.check("C#CCNCC#C")                      # dipropargylamine
    assert result.similarity == Fraction(2, 5)
    assert result.in_domain


def test_dissimilar_molecule_is_declined(checker):
    result = checker.check("C=C(C=C)C(=C)C=C")              # a cross-conjugated tetraene, unlike any training alkene
    assert result.family == "alkene/alkyne"
    assert result.similarity < domain.SIMILARITY_THRESHOLD
    assert any("too dissimilar" in r for r in result.reasons)
    assert any("4 carbon-carbon double or triple bonds" in r for r in result.reasons)


@pytest.fixture(scope="module")
def original():
    train = sources.load_training()
    return domain.DomainChecker(train, verified=train["verified"], multiplicity=False)


@pytest.mark.parametrize("smiles", ["OCCO", "OCC(O)CO", "C=CC=CC=C"])
def test_original_gate_admits_what_the_multiplicity_rules_decline(original, checker, smiles):
    assert original.check(smiles).in_domain and not checker.check(smiles).in_domain


def test_unrecognised_heteroatoms_decline_under_both_gates(original, checker):
    """Diallylnitrosamine's N-nitroso group matches no family pattern, so it
    would otherwise pass as an alkene; no training compound has such atoms."""
    for gate in (original, checker):
        result = gate.check("C=CCN(CC=C)N=O")
        assert result.family == "alkene/alkyne" and not result.in_domain
    assert domain.unrecognised_heteroatoms(domain.parse("OCCN")) == []                  # ethanolamine: all covered
    train = checker.train[checker.train["family"].isin(domain.TRAINED_FAMILIES)]
    assert not any(domain.unrecognised_heteroatoms(domain.parse(s)) for s in train["isosmiles"])


@pytest.mark.parametrize("smiles, n_oh, n_cc", [
    ("CC(O)CO", 2, 0), ("CC(=O)O", 0, 0), ("C=CC#C", 0, 2), ("CC=O", 0, 0), ("OC/C=C/CO", 2, 1),
])
def test_group_counts(smiles, n_oh, n_cc):
    mol = domain.parse(smiles)
    assert (domain.oh_groups(mol), domain.cc_multiple_bonds(mol)) == (n_oh, n_cc)


def test_two_multiple_bonds_are_admitted(checker):
    assert checker.check("C=CC=C").in_domain                 # 1,3-butadiene


def test_unverified_labels_are_never_analogues(checker):
    train = checker.train
    lycopene = train.loc[train["cmpdname"] == "Lycopene", "isosmiles"].iloc[0]
    names = [a["name"] for a in checker.check(lycopene).analogues]
    assert len(names) == domain.N_ANALOGUES and "Lycopene" not in names


def test_analogues_are_most_similar_first(checker):
    sims = [a["similarity"] for a in checker.check("CCCCCCO").analogues]
    assert sims == sorted(sims, reverse=True) and sims[0] == 1.0


def test_distinct_analogues_list_each_structure_once(checker):
    # 1-chloro-4-methylheptane: its plain analogues include 4-methyloctane twice (unlabelled and one enantiomer)
    result = checker.check("ClCCCC(C)CCC")
    structure = lambda analogues: [rep.model_smiles(a["smiles"]) for a in analogues]   # noqa: E731
    plain, distinct = structure(result.analogues), structure(result.distinct_analogues)
    assert len(set(plain)) < len(plain)
    assert len(distinct) == len(set(distinct)) == domain.N_ANALOGUES
    assert result.distinct_analogues[0] == result.analogues[0]
    sims = [a["similarity"] for a in result.distinct_analogues]
    assert sims == sorted(sims, reverse=True)
