"""Writes the real MarketForge output shown on the landing page.

The landing page draws its chart and validation report from
src/samples/hero-sample.json, so it shows what MarketForge actually produces,
never a mock-up. Regenerate it after a release that changes the model (a seed's candles
only change then) with, from the repository root:

    pip install -e .
    python website/scripts/hero_sample.py
"""

import json
from pathlib import Path

import marketforge as mf
from marketforge._version import MODEL_REVISION

INSTRUMENT = "BTCUSD"
MARKET = "crypto"
START, END = "2024-03-01", "2024-03-11"
SEED = 570  # picked by eye: ten days through every regime, a crash included, that read clearly
TIMEFRAME = "H1"

OUT = Path(__file__).resolve().parents[1] / "src" / "samples" / "hero-sample.json"


def main() -> None:
    data = mf.generate(
        INSTRUMENT,
        start=START,
        end=END,
        seed=SEED,
        timeframes=["m1", TIMEFRAME],
        with_regime=True,
        with_spread=True,
    )
    candles = data[INSTRUMENT][TIMEFRAME]
    report = mf.validate(data[INSTRUMENT]["m1"], MARKET)
    sample = {
        "version": mf.__version__,
        "model_revision": MODEL_REVISION,
        "instrument": INSTRUMENT,
        "market": MARKET,
        "timeframe": TIMEFRAME,
        "seed": SEED,
        "start": START,
        "end": END,
        "command": (
            f"marketforge generate -o ./data -i {INSTRUMENT} --from {START} --to {END} "
            f"--seed {SEED} --with-regime --with-spread"
        ),
        "columns": ["time", "open", "high", "low", "close", "volume", "spread", "regime"],
        "candles": [
            [
                int(time.timestamp()),
                round(row.open, 2),
                round(row.high, 2),
                round(row.low, 2),
                round(row.close, 2),
                round(row.volume, 2),
                round(row.spread, 4),
                str(row.regime),
            ]
            for time, row in candles.iterrows()
        ],
        "validation": {
            "passed": report.passed,
            "summary": report.summary(),
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(sample, separators=(",", ":")) + "\n")
    print(f"wrote {len(sample['candles'])} candles to {OUT}")


if __name__ == "__main__":
    main()
