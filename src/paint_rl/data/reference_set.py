"""Build a supervised corpus only from sketches that produced visible marks."""

import json
from pathlib import Path
from shutil import copyfile

from paint_rl.data.studies import drawing_studies
from paint_rl.rewards.aesthetic import calculate_visual_richness


def build_reference_set(renderer, directory, seed, min_coverage, *, samples=None):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    rows = []
    for example in drawing_studies() if samples is None else samples:
        result = renderer.render(example["code"], prompt=example["prompt"], seed=seed, strict=True)
        if not result["success"]:
            raise RuntimeError(
                f"{example['id']}: {result.get('error_classification')} {result.get('runtime_error')}"
            )
        path = result["image_path"]
        metrics = calculate_visual_richness(path)
        if metrics["is_blank"] or metrics["coverage_ratio"] < min_coverage:
            raise ValueError(f"{example['id']}: reference is blank or has insufficient coverage")
        png = example["id"] + ".png"
        copyfile(path, directory / png)
        rows.append({**example, "image": png, "coverage": metrics["coverage_ratio"]})
    manifest = directory / "examples.jsonl"
    manifest.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf8")
    return rows
