"""Download the 31 library papers at the exact arXiv versions into kdb/papers/<arxiv-id>.pdf.

    uv run python scripts/get_papers.py

Already-downloaded files are kept. arXiv asks for a pause between requests, so this takes a minute.
"""

import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kdbagent.library import PAPERS, pdf_url  # noqa: E402

out = Path(__file__).resolve().parents[1] / "kdb" / "papers"
out.mkdir(parents=True, exist_ok=True)
for arxiv, (name, version) in PAPERS.items():
    dst = out / f"{arxiv}.pdf"
    if dst.exists() and dst.read_bytes()[:4] == b"%PDF":
        print(f"have  {arxiv} {name}")
        continue
    url = pdf_url(arxiv)
    req = urllib.request.Request(url, headers={"User-Agent": "kdb-course-project (student download)"})
    for attempt in range(4):
        try:
            data = urllib.request.urlopen(req, timeout=120).read()
            if data[:4] != b"%PDF":
                raise ValueError("not a PDF")
            dst.write_bytes(data)
            print(f"got   {arxiv} {name} {version} ({len(data) // 1024} KB)")
            break
        except Exception as e:  # noqa: BLE001
            print(f"retry {arxiv}: {e}")
            time.sleep(5 * (attempt + 1))
    else:
        print(f"FAILED {arxiv}: download {url} by hand and save it as {dst}")
    time.sleep(3)
