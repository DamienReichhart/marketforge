"""The output the website and the README show is the current model's, and matches its labels."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from marketforge._version import MODEL_REVISION
from marketforge.domain.regimes import RegimeType

ROOT = Path(__file__).resolve().parents[2]
SAMPLES = ROOT / "website" / "src" / "samples"
if not SAMPLES.is_dir():  # running from the sdist, which ships tests/ but not the website
    pytest.skip("website is not part of the sdist", allow_module_level=True)

HERO = json.loads((SAMPLES / "hero-sample.json").read_text(encoding="utf-8"))
LANDING = json.loads((SAMPLES / "landing-samples.json").read_text(encoding="utf-8"))
README = (ROOT / "README.md").read_text(encoding="utf-8")
OPEN, CLOSE, REGIME = 1, 4, 7


def _moves() -> dict[str, float]:
    runs = LANDING["regimes"]["runs"]
    return {name: rows[-1][CLOSE] / rows[0][OPEN] - 1 for name, rows in runs.items()}


@pytest.mark.parametrize("sample", [HERO, LANDING], ids=["hero", "landing"])
def test_samples_are_the_current_models_output(sample):
    assert sample["model_revision"] == MODEL_REVISION, (
        "regenerate the samples and the README's images (website docs, Contributing)"
    )


def test_each_regime_is_pictured_by_its_own_candles():
    runs = LANDING["regimes"]["runs"]
    assert list(runs) == [r.value for r in RegimeType]
    for name, rows in runs.items():
        assert {row[REGIME] for row in rows} == {name}


def test_regime_pictures_match_their_labels():
    moves = _moves()
    assert moves["trend_up"] > 0
    assert moves["trend_down"] < 0
    assert moves["crash"] == min(moves.values())
    for flat in ("range", "high_volatility"):
        assert moves["trend_down"] < moves[flat] < moves["trend_up"]


def test_the_hero_goes_through_every_regime():
    assert {row[REGIME] for row in HERO["candles"]} == {r.value for r in RegimeType}


def test_the_readme_quotes_the_samples():
    assert f"with seed {HERO['seed']}," in README
    drawdowns = LANDING["paths"]["max_drawdown_pct"]
    spread = f"{round(min(drawdowns))}% to {round(max(drawdowns))}%"
    assert README.count(f"from {spread}") == 2
    assert f"a worst drawdown of {round(drawdowns[0])}%" in README


@pytest.mark.parametrize("mode", ["dark", "light"])
def test_the_readme_images_are_drawn_from_the_samples(mode):
    def title(name: str) -> str:
        svg = (ROOT / "docs" / "readme" / f"{name}-{mode}.svg").read_text(encoding="utf-8")
        match = re.search(r'aria-label="([^"]*)"', svg)
        assert match, f"{name}-{mode}.svg has no title"
        return match.group(1)

    assert f"with seed {HERO['seed']}," in title("hero")
    drawdowns = LANDING["paths"]["max_drawdown_pct"]
    assert f"{round(min(drawdowns))}% to {round(max(drawdowns))}%" in title("seeds")
    for name, move in _moves().items():
        hours = len(LANDING["regimes"]["runs"][name])
        assert f"{abs(100 * move):.1f}% in {hours} hours" in title("regimes")
