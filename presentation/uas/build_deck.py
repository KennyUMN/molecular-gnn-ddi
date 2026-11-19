"""Build the PharmaGNN UAS slide deck into a single offline index.html.

CSS, engine JS, figure JS, the canonical number map and the baked model demo are
all inlined, so the file works from a thumb drive with no network.

Run: python3 presentation/uas/build_deck.py
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numbers_map  # noqa: E402
import slides as slides_mod  # noqa: E402

ASSETS = os.path.join(HERE, "assets")
DEMO = os.path.join(HERE, "demo_data.json")
OUT = os.path.join(HERE, "index.html")

META = {
    "title": "PharmaGNN — prediksi interaksi obat dari struktur molekul",
    "short": "PharmaGNN · IF542",
    "sub": "Amanda · Aisha · Kenny · Vaurolla — Dr. David Agustriawan",
}


def read(name):
    with open(os.path.join(ASSETS, name)) as handle:
        return handle.read()


def main():
    numbers = numbers_map.build()
    with open(DEMO) as handle:
        demo = json.load(handle)

    deck = slides_mod.build(numbers, demo)
    payload = {
        "meta": META,
        "demo": demo,
        "numbers": numbers,
        "slides": [
            {
                "id": s["id"], "ch": s["ch"], "tag": s["tag"], "t": s.get("t", 0),
                "html": s["html"], "src": s.get("src", ""), "say": s.get("say", ""),
                "ask": s.get("ask", []), "steps": s.get("steps", 0),
            }
            for s in deck
        ],
    }

    total = sum(s.get("t", 0) for s in deck)
    html = f"""<!doctype html>
<html lang="id">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{META['title']}</title>
<style>
{read('deck.css')}
</style>
</head>
<body>
<script>window.__D = {json.dumps(payload, ensure_ascii=False)};</script>
<script>
{read('figures.js')}
</script>
<script>
{read('trace.js')}
</script>
<script>
{read('deck.js')}
</script>
</body>
</html>
"""
    with open(OUT, "w") as handle:
        handle.write(html)
    kb = os.path.getsize(OUT) / 1024
    print(f"wrote {OUT} — {len(deck)} slide, rencana {total // 60}m{total % 60:02d}s, {kb:.0f} KiB")


if __name__ == "__main__":
    main()
