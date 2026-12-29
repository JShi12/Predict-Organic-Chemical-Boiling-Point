"""Record real PubChem responses for the assistant's name-resolution tests
(tests/fixtures/assistant/pubchem/), so the tests replay them offline instead
of using hand-written mocks. Each file is one PUG REST response in the
resolver's cache format (assistant/resolve.py).

Usage (network):
    python scripts/record_pubchem_fixtures.py
"""
from pathlib import Path

from boiling_point.assistant import resolve

FIXTURES = Path("tests/fixtures/assistant/pubchem")
# Names the local data doesn't resolve, chosen to exercise each branch of the resolver
QUERIES = [
    "propanol",                       # PubChem answers 1-propanol: a chain name without its locant
    "isopropanol",                    # a synonym PubChem resolves
    "xylene",                         # unknown to PubChem's name search (404)
    "caffeine",                       # resolves; outside the domain (rings)
    "RYYVLZVUVIJVGH-UHFFFAOYSA-N",    # caffeine's InChIKey, not in the local data
    "isooctanol",                     # a synonym naming a mixture of isomers
]


def main():
    FIXTURES.mkdir(parents=True, exist_ok=True)
    resolver = resolve.Resolver(resolve.local_names(), cache_dir=FIXTURES, offline=False)
    for q in QUERIES:
        r = resolver.resolve(q)
        print(f"{q}: {r.status} {r.smiles} {r.name} {r.source} {[c['name'] for c in r.candidates]} {r.reason}")
    print(f"{len(list(FIXTURES.glob('*.json')))} responses in {FIXTURES}")


if __name__ == "__main__":
    main()
