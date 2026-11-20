"""Build the technical PharmaGNN deck into a single offline teknis.html.

Reuses the engine, styles and molecule renderer of the main deck; adds the
calibration artifact to the payload for the threshold and reliability figures.

Run: python3 presentation/uas/build_teknis.py
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import build_deck  # noqa: E402
import numbers_map  # noqa: E402
import slides_teknis  # noqa: E402

OUT = os.path.join(HERE, "teknis.html")
META = {
    "title": "PharmaGNN — tensor demi tensor",
    "short": "PharmaGNN · teknis",
    "sub": "Amanda · Aisha · Kenny · Vaurolla — Dr. David Agustriawan",
}


def main():
    numbers = numbers_map.build()
    # The cold-start AUROC in this artifact comes from the pre-audit leaky split
    # and was retracted, so the payload carries only the calibration fields.
    calib = slides_teknis.load(slides_teknis.CALIBRATION)
    numbers["calib"] = {split: {k: v for k, v in block.items() if k != "auroc"}
                        for split, block in calib.items()}
    with open(build_deck.DEMO) as handle:
        demo = json.load(handle)
    deck = slides_teknis.build(numbers, demo)
    html = build_deck.render(META, numbers, demo, deck, ("figures.js", "teknis.js", "deck.js"),
                             styles=("deck.css", "teknis.css"))
    build_deck.write(OUT, html, deck)


if __name__ == "__main__":
    main()
