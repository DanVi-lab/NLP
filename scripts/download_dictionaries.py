"""Tải ba từ điển của kịch bản 1 vào docs/paper_s1/ và đối chiếu SHA-256 theo sources.json."""
from hashlib import sha256
import json
from pathlib import Path
from urllib.request import urlopen

FOLDER = Path(__file__).resolve().parents[1] / "docs/paper_s1"


def main():
    sources = json.loads((FOLDER / "sources.json").read_text(encoding="utf-8"))
    for name, info in sources["files"].items():
        target = FOLDER / name
        if target.exists():
            content = target.read_bytes()
        else:
            with urlopen(info["url"], timeout=60) as response:
                content = response.read()
        if sha256(content).hexdigest() != info["sha256"]:
            raise ValueError(f"SHA-256 không khớp: {name}")
        if not target.exists():
            target.write_bytes(content)
        print(f"Đã có {name}")


if __name__ == "__main__":
    main()
