"""Fetch a pinned, safetensors-only SmolLM2 release."""

import hashlib
import os
import shutil
import tempfile
import urllib.request
from pathlib import Path

MODEL_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"
REVISION = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
ROOT = Path(__file__).resolve().parents[1] / ".artifacts" / "smollm2"
FILES = {
    "config.json": "8eb740e8bbe4cff95ea7b4588d17a2432deb16e8075bc5828ff7ba9be94d982a",
    "model.safetensors": "5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c",
    "special_tokens_map.json": "2b7379f3ae813529281a5c602bc5a11c1d4e0a99107aaa597fe936c1e813ca52",
    "tokenizer.json": "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c",
    "tokenizer_config.json": "4ec77d44f62efeb38d7e044a1db318f6a939438425312dfa333b8382dbad98df",
}


def main() -> None:
    ROOT.mkdir(parents=True, exist_ok=True)
    for name, expected in FILES.items():
        path = ROOT / name
        if path.exists():
            with path.open("rb") as data:
                if hashlib.file_digest(data, "sha256").hexdigest() != expected:
                    raise SystemExit(f"Existing file differs from the pinned model: {path}")
            continue
        url = f"https://huggingface.co/{MODEL_ID}/resolve/{REVISION}/{name}"
        with tempfile.NamedTemporaryFile(dir=ROOT) as tmp, urllib.request.urlopen(url, timeout=60) as reply:
            shutil.copyfileobj(reply, tmp)
            tmp.seek(0)
            if hashlib.file_digest(tmp, "sha256").hexdigest() != expected:
                raise SystemExit(f"Published file hash did not match: {name}")
            os.link(tmp.name, path)
    print(ROOT)


if __name__ == "__main__":
    main()
