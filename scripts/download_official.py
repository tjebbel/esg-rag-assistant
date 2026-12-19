"""Download the official EU texts into data/official/ so they are indexed next to the notes.

    python scripts/download_official.py

EU legal texts on EUR-Lex may be reused with acknowledgement of the source. They are
not committed to this repository (data/official is git-ignored); run this script
instead. If EUR-Lex refuses an automated download, open the URL in a browser, save the
page or PDF into data/official/ and run `rag index`.
"""
from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "data" / "official"
TEXTS = {
    "delegated-regulation-2026-1560-voluntary-standard.html": "https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=OJ:L_202601560",
    "recommendation-2025-1710-vsme.html": "https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=OJ:L_202501710",
}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    failed = 0
    for name, url in TEXTS.items():
        request = urllib.request.Request(url, headers={"User-Agent": "esg-rag-assistant/0.1 (research use)"})
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                body = response.read()
        except Exception as exc:
            print(f"failed  {name}: {exc}\n        open {url} in a browser and save it to {OUT}", file=sys.stderr)
            failed += 1
            continue
        if len(body) < 20_000 or b"Official Journal" not in body:
            print(f"failed  {name}: the response does not look like the legal text ({len(body):,} bytes)", file=sys.stderr)
            failed += 1
            continue
        (OUT / name).write_bytes(body)
        print(f"saved   {name}  ({len(body) / 1e6:.1f} MB)")
    print("Now run: rag index")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
