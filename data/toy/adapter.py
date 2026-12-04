"""Toy dataset: the whole adapter. Shows that adding a dataset needs nothing but this file.

Inputs are short shipping notes; the label is "express" when the parcel is marked urgent or weighs
under 2 kg, else "standard". Generated in code, so no download.
"""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from harness.interface import Dataset, KnownRule  # noqa: E402

CITIES = ["Leeds", "Porto", "Lyon", "Graz", "Turku", "Bergen", "Cork", "Gdansk"]
ITEMS = ["books", "a lamp", "shoes", "spare parts", "a printer", "seeds", "a guitar", "tiles"]


def load(variant, store: Path) -> Dataset:
    rng = random.Random(42)
    ex = []
    for i in range(400):
        urgent = rng.random() < 0.3
        kg = round(rng.uniform(0.2, 12), 1)
        text = (f"Parcel of {rng.choice(ITEMS)} to {rng.choice(CITIES)}, {kg} kg."
                + (" Customer marked it URGENT." if urgent else " No special notes."))
        ex.append({"id": f"toy-{i}", "input": text, "label": "express" if urgent or kg < 2 else "standard"})
    return Dataset(name="toy", labels=["express", "standard"], examples=ex, split_seed=1,
                   task="Each input is a shipping note for one parcel. Predict the shipping tier.",
                   sealed_size=150,
                   known_rules=[KnownRule("urgent", "urgent parcels ship express", ["urgent"]),
                                KnownRule("light", "parcels under 2 kg ship express", ["kg", "weight"])])
