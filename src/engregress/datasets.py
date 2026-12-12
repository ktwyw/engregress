"""Bundled course data: measurements generated from stated models with documented faults
(see tools/make_course_data.py), plus the classical reference data in ``models``.

>>> from engregress import datasets
>>> datasets.available()
['batches.csv', 'concrete.csv', 'defects.csv', 'energy.csv', 'enzyme.csv', 'spectra.csv']
"""

from __future__ import annotations

from importlib import resources

INFO = {
    "concrete.csv": "420 concrete specimens: mix, age and compressive strength, with psi entries, zeros for missing and duplicates (Chapters 02-05, 08-12, and 19).",
    "energy.csv": "730 days of a building's electricity use and outdoor temperature, with autocorrelation, a retrofit, an outage and a doubled week (Chapters 06, 08, and 17).",
    "spectra.csv": "80 NIR spectra at 100 wavelengths with two analyte concentrations and two saturated samples (Chapters 07, 10, and 18).",
    "enzyme.csv": "Michaelis-Menten initial rates at two temperatures with replicates and one mistyped value (Chapters 11, 12, and 15).",
    "defects.csv": "300 production shifts with defect counts and pass/fail outcomes (Chapters 13 and 14).",
    "batches.csv": "Yield vs catalyst loading for 20 batches, unbalanced (Chapter 16).",
}


def path(name: str):
    """Path-like object of a bundled data file (pass it to pandas.read_csv with comment='#')."""
    if name not in INFO:
        raise KeyError(f"Unknown dataset {name!r}. Available: {', '.join(sorted(INFO))}")
    return resources.files("engregress.data") / name


def available() -> list[str]:
    return sorted(INFO)


def describe(name: str) -> str:
    return INFO[name]
