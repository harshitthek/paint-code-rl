"""Bundle the drawing study for Kaggle without uploading anything."""

import argparse
import ast
import base64
from hashlib import sha256
import io
import json
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
FILES = (
    "pyproject.toml",
    "configs/base.yaml",
    "configs/kaggle.yaml",
    "datasets/test.jsonl",
    "datasets/prompts_v1.jsonl",
    "datasets/studies/catalog.json",
    "scripts/kaggle_runtime.py",
    "scripts/kaggle_drawing_study.py",
    "renderer/assets/p5.min.js",
    "renderer/assets/p5.brush.min.js",
    "renderer/package.json",
    "renderer/package-lock.json",
    "renderer/print_hashes.js",
    "renderer/server.js",
    "renderer/sandbox.js",
    "renderer/strict.js",
    "renderer/template.html",
    "renderer/strict.html",
)


def embedded_cell(root, paths, destination):
    buf = io.BytesIO()
    with ZipFile(buf, "w") as archive:
        for path in sorted(paths):
            archive.writestr(
                ZipInfo(path.relative_to(root).as_posix()),
                path.read_bytes(),
                compress_type=ZIP_DEFLATED,
            )
    blob = buf.getvalue()
    return f'''import base64, hashlib, io, zipfile
data = base64.b64decode("{base64.b64encode(blob).decode()}")
if hashlib.sha256(data).hexdigest() != "{sha256(blob).hexdigest()}":
    raise ValueError("Embedded file checksum mismatch")
with zipfile.ZipFile(io.BytesIO(data)) as archive:
    archive.extractall({destination})
'''


def resume_cell(previous):
    """Embed only the recorded attempts and adapter needed to continue evaluation."""
    paths = [previous / "experiment_state.json", previous / "config.json"]
    paths += [
        previous / "sft_adapter" / name
        for name in (
            "adapter_config.json",
            "adapter_model.safetensors",
            "experiment_state.json",
            "loss.jsonl",
        )
    ]
    for stage in ("base", "sft", "guided"):
        manifest = previous / stage / "samples.jsonl"
        if stage != "base" and not manifest.exists():
            continue
        paths.append(manifest)
        for i, line in enumerate(manifest.read_text(encoding="utf8").splitlines()):
            if json.loads(line)["success"]:
                paths.append(manifest.parent / f"sample-{i:03d}.png")
    unpack = embedded_cell(previous, paths, "previous_run")
    return f"""# Resume this saved adapter. Set RUN_GUIDED to compare an example-assisted prompt.
RUN_GUIDED = False
previous_run = RUNTIME / "saved-run"
{unpack}
output = Path("/kaggle/working/drawing-runs")
completed = study(output, "--continue-from", str(previous_run), *(["--guided"] if RUN_GUIDED else []))
"""


def build(destination, previous=None, adapter=None):
    paths = [ROOT / name for name in FILES]
    paths.extend((ROOT / "datasets/studies").glob("*.js"))
    paths.extend((ROOT / "src/paint_rl").rglob("*.py"))
    data = io.BytesIO()
    with ZipFile(data, "w") as archive:
        for path in sorted(paths):
            name = path.relative_to(ROOT).as_posix()
            archive.writestr(ZipInfo(name), path.read_bytes(), compress_type=ZIP_DEFLATED)
    payload = data.getvalue()
    digest = sha256(payload).hexdigest()
    source = f'''import base64, hashlib, io, zipfile
payload = base64.b64decode("{base64.b64encode(payload).decode()}")
if hashlib.sha256(payload).hexdigest() != "{digest}":
    raise ValueError("Drawing source checksum mismatch")
with zipfile.ZipFile(io.BytesIO(payload)) as archive:
    archive.extractall(ROOT)
'''
    notebook = json.loads((ROOT / "notebooks/kaggle_paint_rl.ipynb").read_text(encoding="utf8"))
    notebook["cells"].insert(
        2,
        dict(
            cell_type="code",
            metadata={},
            execution_count=None,
            outputs=[],
            source=source.splitlines(keepends=True),
        ),
    )
    if previous:
        notebook["cells"][0]["source"] = [
            "# Resume the Kaggle drawing comparison\n",
            "Run all cells with a T4 and Internet enabled. This notebook contains the trained "
            "adapter and the recovered attempts. It generates the missing samples. Set RUN_GUIDED "
            "to compare the same prompts using two worked examples and a fixed canvas setup.",
        ]
        notebook["cells"][5]["source"] = resume_cell(previous).splitlines(keepends=True)
        notebook["cells"][6]["source"] = [
            line.replace(
                '(["grpo-samples"] if RUN_GRPO else [])', '(["guided"] if RUN_GUIDED else [])'
            )
            for line in notebook["cells"][6]["source"]
        ]
    if adapter:
        state = json.loads((adapter / "experiment_state.json").read_text(encoding="utf8"))
        weights = adapter / "adapter_model.safetensors"
        if sha256(weights.read_bytes()).hexdigest() != state["adapter_sha256"]:
            raise ValueError("Saved adapter does not match its recorded checksum")
        notebook["cells"][0]["source"] = [
            "# Draw with the trained p5.js adapter\n",
            "Enable Internet and a T4, enter a subject in the last cell, and run all cells. "
            "Each prompt produces two attempts. Open the HTML gallery or download the ZIP "
            "for the PNGs, editable JavaScript, and any rendering errors.",
        ]
        files = [weights, adapter / "adapter_config.json", adapter / "experiment_state.json"]
        restore = 'ADAPTER = RUNTIME / "adapter"\n' + embedded_cell(adapter, files, "ADAPTER")
        notebook["cells"][5]["source"] = restore.splitlines(keepends=True)
        notebook["cells"].pop(6)
        notebook["cells"][-1][
            "source"
        ] = """# Edit this prompt and rerun this cell for each new drawing.
PROMPT = "Three small teal sailboats on a quiet bay with hills and reflections."
USE_EXAMPLES = True
MODE = "model"  # Choose "model" or "template".
TEMPLATE = "sails-teal-3"  # family-palette-count, e.g. herons-rose-2
from IPython.display import display
from PIL import Image
import json
import shutil

output = Path("/kaggle/working/custom-drawings")
if MODE == "template":
    custom = study(output, "--template", TEMPLATE)
    info = json.loads((custom / "metrics.json").read_text())["template"]
    print("Authored template", info["id"])
    with Image.open(custom / info["image"]) as image:
        display(image.copy())
elif MODE == "model" and PROMPT.strip():
    custom = study(output, "--adapter", str(ADAPTER), "--prompt", PROMPT,
                   *(["--guided"] if USE_EXAMPLES else []))
    for line in (custom / "custom/samples.jsonl").read_text().splitlines():
        sample = json.loads(line)
        print("Seed", sample["seed"], "·", sample["error"] or "Rendered")
        (custom / ("sketch-" + str(sample["seed"]) + ".js")).write_text(sample["code"], encoding="utf8")
        if "image" in sample:
            with Image.open(custom / "custom" / sample["image"]) as image:
                display(image.copy())
else:
    raise ValueError("Select template mode, or select model mode and enter a prompt")
print(shutil.make_archive(str(custom), "zip", custom))
""".splitlines(keepends=True)
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            ast.parse("".join(cell["source"]))
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "paint-code-source.zip").write_bytes(payload)
    path = destination / ("draw-with-adapter.ipynb" if adapter else "paint-drawing-study.ipynb")
    path.write_text(
        json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf8", newline="\n"
    )
    print(f"{path} (embedded source SHA-256 {digest})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/kaggle-ready")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--resume", type=Path, help="Include a previous drawing study and its saved adapter"
    )
    mode.add_argument("--draw-with", type=Path, help="Bundle a trained adapter for new prompts")
    args = parser.parse_args()
    build(args.output, args.resume, args.draw_with)
