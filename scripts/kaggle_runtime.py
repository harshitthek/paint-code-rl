"""Run the drawing study in a private Kaggle environment, keeping the image's CUDA torch."""

import hashlib
from importlib.metadata import version
import os
from pathlib import Path
import subprocess
import sys

import requests

ROOT = Path(__file__).resolve().parents[1]
CHROME_SHA = "0918cb647b186f6e429a90e67a716489cf96d0295da8a3a8c40a441379708ba9"


def run(*args, **kwargs):
    subprocess.run(args, check=True, **kwargs)


def install(work, chrome):
    # Use only this child process for package overrides. Keep Kaggle's CUDA torch.
    run(sys.executable, "-m", "venv", "--without-pip", "--system-site-packages", "env")
    py = work / "env/bin/python"
    run(
        sys.executable,
        "-m",
        "pip",
        "--python",
        py,
        "install",
        "--no-cache-dir",
        "transformers==4.49.0",
        "trl==0.15.1",
        "peft==0.15.2",
        "accelerate==1.5.2",
        "datasets==3.6.0",
        "tokenizers==0.21.4",
        "huggingface-hub==0.36.0",
        "torch==" + version("torch"),
    )
    run("npm", "ci", "--no-audit", "--no-fund", cwd=ROOT / "renderer")
    run(
        "curl",
        "-fsSL",
        "--retry",
        "3",
        "https://storage.googleapis.com/chrome-for-testing-public/129.0.6668.58/linux64/chrome-linux64.zip",
        "-o",
        "chrome.zip",
    )
    if hashlib.sha256(Path("chrome.zip").read_bytes()).hexdigest() != CHROME_SHA:
        raise RuntimeError("Unexpected Chrome archive")
    run("unzip", "-oq", "chrome.zip")
    # Extract missing shared libraries privately, verifying the packages against Ubuntu's index.
    packages = {
        "libatk-1.0.so.0": "libatk1.0-0t64",
        "libatk-bridge-2.0.so.0": "libatk-bridge2.0-0t64",
        "libatspi.so.0": "libatspi2.0-0t64",
        "libXcomposite.so.1": "libxcomposite1",
        "libXfixes.so.3": "libxfixes3",
        "libdrm.so.2": "libdrm2",
        "libXcursor.so.1": "libxcursor1",
        "libXinerama.so.1": "libxinerama1",
        "libXi.so.6": "libxi6",
        "libXtst.so.6": "libxtst6",
        "libxshmfence.so.1": "libxshmfence1",
        "libXss.so.1": "libxss1",
        "libnspr4.so": "libnspr4",
        "libwayland-client.so.0": "libwayland-client0",
        "libXdamage.so.1": "libxdamage1",
    }
    for _ in range(8):
        deps = subprocess.check_output(["ldd", chrome], text=True)
        missing = {line.split()[0] for line in deps.splitlines() if "not found" in line}
        if not missing:
            break
        print("Missing Chrome libraries", sorted(missing))
        for dep in sorted(missing):
            package = packages[dep]
            listing = subprocess.check_output(["apt-cache", "show", package], text=True)
            for item in listing.strip().split("\n\n"):
                fields = dict(line.split(": ", 1) for line in item.splitlines() if ": " in line)
                if "Filename" not in fields:
                    continue
                response = requests.get(
                    "https://archive.ubuntu.com/ubuntu/" + fields["Filename"], timeout=45
                )
                if response.ok and hashlib.sha256(response.content).hexdigest() == fields["SHA256"]:
                    Path("lib.deb").write_bytes(response.content)
                    run("dpkg-deb", "-x", "lib.deb", "libs")
                    break
            else:
                raise RuntimeError("Failed to download " + package)
    run(chrome, "--version")


def main():
    work = Path(sys.argv[1]).resolve()
    work.mkdir(parents=True, exist_ok=True)
    os.chdir(work)
    chrome = work / "chrome-linux64/chrome"
    libs = work / "libs/usr/lib/x86_64-linux-gnu"
    os.environ.update(
        ENV="kaggle",
        RENDERER_HOST="127.0.0.1",
        TOKENIZERS_PARALLELISM="false",
        HF_HUB_DISABLE_XET="1",
        HF_HOME=str(work / "hf"),
        PUPPETEER_SKIP_DOWNLOAD="true",
        PUPPETEER_EXECUTABLE_PATH=str(chrome),
        npm_config_cache=str(work / "npm"),
        LD_LIBRARY_PATH=os.pathsep.join(filter(None, [str(libs), os.getenv("LD_LIBRARY_PATH")])),
    )
    ready = work / "installed"
    if not ready.exists():
        install(work, chrome)
        ready.touch()
    # The image's optional torchao is incompatible with this PEFT version.
    entry = "import sys,runpy; sys.modules['torchao']=None; runpy.run_path('scripts/kaggle_drawing_study.py',run_name='__main__')"
    run(work / "env/bin/python", "-u", "-c", entry, *sys.argv[2:], cwd=ROOT)


if __name__ == "__main__":
    main()
