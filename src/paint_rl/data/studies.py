"""Original, editable drawing studies for a supervised warm start."""

import json
from pathlib import Path

STUDIES = Path(__file__).resolve().parents[3] / "datasets" / "studies"
PALETTES = {
    "terracotta": ("#f7edda", "#b54d35", "#e9a45f", "#849582", "#293f43"),
    "indigo": ("#f4efdf", "#555b95", "#e4aa82", "#92aaa5", "#283747"),
    "rose": ("#f7efdf", "#bf687c", "#f2b389", "#829c89", "#393b48"),
    "teal": ("#f7edd8", "#248082", "#e2ae64", "#8fa690", "#2c3945"),
}


def drawing_studies():
    for family, caption in json.loads((STUDIES / "catalog.json").read_text(encoding="utf8")):
        body = (STUDIES / f"{family}.js").read_text(encoding="utf8").strip()
        for pigment, colors in PALETTES.items():
            for count in (2, 3, 4):
                # Hold one composition per family out of the supervised targets.
                split = "validation" if pigment == "teal" and count == 3 else "train"
                palette = ", ".join(json.dumps(c) for c in colors)
                program = (
                    f"const [PAPER, PIGMENT, LIGHT, LEAF, INK] = [{palette}];\n"
                    "function setup() {\n    createCanvas(600, 600, WEBGL);\n"
                    "    brush.load();\n    brush.scaleBrushes(3);\n    noLoop();\n}\n"
                    "function draw() {\n    background(PAPER);\n"
                    "    translate(-width/2, -height/2);\n"
                    + "\n".join(
                        "    " + line for line in body.replace("COUNT", str(count)).splitlines()
                    )
                    + "\n}"
                )
                yield {
                    "id": f"{family}-{pigment}-{count}",
                    "family": family,
                    "split": split,
                    "prompt": caption.format(count=count, pigment=pigment),
                    "code": program,
                }


def select_study(identifier):
    """Select an authored composition by its family, palette and count."""
    for study in drawing_studies():
        if study["id"] == identifier:
            return study
    raise ValueError(
        f"Unknown drawing study {identifier!r}. "
        "Choose a family (poppies, ridges, sails, moons, arches, herons), "
        "a palette (terracotta, indigo, rose, teal) and a count (2, 3, 4), "
        "for example sails-teal-3."
    )
