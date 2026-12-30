"""Fetch the Polish companies bankruptcy data from UCI into data/."""
import io
import urllib.request
import zipfile
from pathlib import Path

URL = "https://archive.ics.uci.edu/static/public/365/polish+companies+bankruptcy+data.zip"
OUT = Path(__file__).resolve().parents[1] / "data"

with urllib.request.urlopen(URL, timeout=120) as r:
    archive = zipfile.ZipFile(io.BytesIO(r.read()))
for i in range(1, 6):
    name = f"{i}year.arff"
    member = next(m for m in archive.namelist() if m.endswith(name))
    (OUT / name).write_bytes(archive.read(member))
    print("saved", OUT / name)
