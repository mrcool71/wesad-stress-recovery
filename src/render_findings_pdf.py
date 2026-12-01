"""Renders docs/FINDINGS.md (with its relative image links to
outputs/figures/) to docs/FINDINGS.pdf using markdown + xhtml2pdf
(pure-Python, no system deps needed on Windows).
"""
from pathlib import Path

import markdown
from xhtml2pdf import pisa

ROOT = Path(__file__).resolve().parents[1]
MD_PATH = ROOT / "docs" / "FINDINGS.md"
PDF_PATH = ROOT / "docs" / "FINDINGS.pdf"

# The findings doc uses Unicode math/Greek symbols (beta, sigma, ->, +/-, >=,
# ~=) that reportlab's built-in Helvetica/Courier can't render. @font-face
# with a broad-Unicode-coverage TTF fixes that for xhtml2pdf. xhtml2pdf's
# resource policy blocks reads outside the project directory, so the fonts
# are vendored into assets/fonts/ (copied from C:/Windows/Fonts) rather than
# referenced in place.
FONTS_DIR = str((ROOT / "assets" / "fonts").resolve()).replace("\\", "/")

CSS = f"""
@font-face {{ font-family: "BodyFont"; src: url("{FONTS_DIR}/arial.ttf"); }}
@font-face {{ font-family: "BodyFont"; src: url("{FONTS_DIR}/arialbd.ttf"); font-weight: bold; }}
@font-face {{ font-family: "BodyFont"; src: url("{FONTS_DIR}/ariali.ttf"); font-style: italic; }}
@font-face {{ font-family: "MonoFont"; src: url("{FONTS_DIR}/cour.ttf"); }}

body {{ font-family: "BodyFont"; font-size: 10pt; line-height: 1.45; color: #1a1a1a; }}
h1 {{ font-size: 19pt; margin-top: 0; color: #1a3a5c; }}
h2 {{ font-size: 14pt; margin-top: 20pt; padding-bottom: 3pt; border-bottom: 1pt solid #ccc; color: #1a3a5c; }}
h3 {{ font-size: 12pt; margin-top: 14pt; color: #1a3a5c; }}
p, li {{ font-size: 10pt; }}
table {{ width: 100%; margin: 8pt 0; }}
th, td {{ border: 0.5pt solid #999; padding: 4pt 6pt; font-size: 8.5pt; text-align: left; }}
th {{ background-color: #e8eef4; }}
img {{ max-width: 100%; margin: 6pt 0; }}
code {{ font-family: "MonoFont"; background-color: #f2f2f2; padding: 1pt 3pt; font-size: 9pt; }}
pre {{ font-family: "MonoFont"; background-color: #f2f2f2; padding: 6pt; font-size: 8.5pt; }}
hr {{ border: none; border-top: 0.5pt solid #ccc; margin: 14pt 0; }}
"""


def link_callback(uri: str, rel):
    """Resolve image src paths (relative to docs/FINDINGS.md) to absolute filesystem paths."""
    if uri.startswith("http://") or uri.startswith("https://"):
        return uri
    candidate = (MD_PATH.parent / uri).resolve()
    if candidate.exists():
        return str(candidate)
    candidate = (ROOT / uri).resolve()
    return str(candidate)


def main():
    md_text = MD_PATH.read_text(encoding="utf-8")
    html_body = markdown.markdown(md_text, extensions=["tables", "fenced_code", "toc"])
    html = f"<html><head><meta charset='utf-8'><style>{CSS}</style></head><body>{html_body}</body></html>"

    PDF_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(PDF_PATH, "wb") as f:
        result = pisa.CreatePDF(html, dest=f, link_callback=link_callback)
    if result.err:
        raise RuntimeError(f"PDF generation failed with {result.err} error(s)")
    print(f"[render] saved {PDF_PATH}")


if __name__ == "__main__":
    main()
