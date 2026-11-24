"""Render the self-contained HTML report: report/template.html + report/data.json (scripts/report_data.py) +
report/notes.py, with the fonts embedded.

    uv run python scripts/report_data.py && uv run python scripts/build_report.py"""

import base64
import importlib.util
import json
import re
import urllib.request
from pathlib import Path

REPORT = Path(__file__).resolve().parents[1] / "report"
FONTS_URL = ("https://fonts.googleapis.com/css2?family=Inter:wght@400..600"
             "&family=JetBrains+Mono:wght@400..500&family=Space+Grotesk:wght@500..700&display=swap")
FONTS_CACHE = REPORT / "fonts.css"
BROWSER = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) "
           "Chrome/120.0.0.0 Safari/537.36")


def fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": BROWSER})  # gets woff2 subsets from Google Fonts
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def fonts_css() -> str:
    """@font-face rules for the Latin subset with the font files inlined; downloaded once, then cached."""
    if not FONTS_CACHE.exists():
        css = fetch(FONTS_URL).decode()
        latin = [b for b in re.split(r"(?=/\* [\w-]+ \*/)", css) if b.startswith("/* latin */")]
        inline = lambda m: f"url(data:font/woff2;base64,{base64.b64encode(fetch(m[1])).decode()})"
        FONTS_CACHE.write_text("".join(re.sub(r"url\((https://[^)]+)\)", inline, b) for b in latin))
    return FONTS_CACHE.read_text()


def main() -> None:
    spec = importlib.util.spec_from_file_location("notes", REPORT / "notes.py")
    notes = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(notes)
    safe = lambda obj: json.dumps(obj).replace("</", "<\\/")  # keeps </script> out of the inline JSON
    html = (REPORT / "template.html").read_text()
    html = html.replace("__FONTS__", fonts_css())
    html = html.replace("__DATA__", safe(json.loads((REPORT / "data.json").read_text())))
    html = html.replace("__NOTES__", safe(notes.NOTES))
    out = REPORT / "astra-lora-report.html"
    out.write_text(html)
    print(f"{out} ({len(html) / 1e3:.0f} kB)")


if __name__ == "__main__":
    main()
