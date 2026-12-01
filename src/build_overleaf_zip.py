"""Builds thesis_overleaf.zip, sized for Overleaf's free-plan compile limit.

Reads thesis_overleaf/ (never modified) and writes a light copy:
  * figures become 8-bit palette PNGs without alpha or gamma, so pdfTeX copies the compressed
    stream instead of decoding and re-encoding every image on every pass;
  * the TikZ pipeline diagram becomes an image; TikZ, microtype, adjustbox, natbib and cleveref
    are not loaded (references are written out as plain \\ref);
  * the bibliography is inlined, so there is no BibTeX run.

Usage: .venv/Scripts/python src/build_overleaf_zip.py
"""
import re
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from PIL import Image

from config import ROOT
from plot_style import INK, INK2, plt

SRC, OUT = ROOT / "thesis_overleaf", ROOT / "thesis_overleaf_light"
CHAPTERS = ["00_front", "01_introduction", "02_background", "03_data", "04_groundtruth", "05_baselines", "06_deep",
            "07_audit", "08_v2", "09_online", "10_kalman", "11_ablation", "12_interpret", "13_meditation", "14_pilot",
            "15_discussion", "C_reproduce"]
NAMES = {"ch": "chapter", "fig": "figure", "tab": "table", "sec": "section", "eq": "equation", "app": "appendix"}


def join(parts):
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


def expand_cref(m):
    cap, groups = m[1] == "C", {}
    for k in (x.strip() for x in m[2].split(",")):
        groups.setdefault(k.split(":")[0], []).append(k)
    out = []
    for i, (t, ks) in enumerate(groups.items()):
        name = NAMES[t] + ("" if len(ks) == 1 else ("es" if t == "app" else "s"))
        if t == "app" and len(ks) > 1:
            name = "appendices"
        if cap and i == 0:
            name = name.capitalize()
        out.append(name + "~" + join([rf"\eqref{{{k}}}" if t == "eq" else rf"\ref{{{k}}}" for k in ks]))
    return join(out)


def light_tex(s):
    s = re.sub(r"\\begin\{adjustbox\}\{max width=\\linewidth\}", r"\\begin{fitwidth}", s)
    s = s.replace(r"\end{adjustbox}", r"\end{fitwidth}")
    s = re.sub(r"\\(c|C)ref\{([^}]*)\}", expand_cref, s)
    s = re.sub(r"\\begin\{tikzpicture\}.*?\\end\{tikzpicture\}", r"\\includegraphics[width=\\linewidth]{pipeline}", s, flags=re.S)
    return s


# ---------------------------------------------------------------- bibliography (unsrt order)
def bib_entries(text):
    out = {}
    for m in re.finditer(r"@(\w+)\{([^,]+),(.*?)\}\s*(?=@|\Z)", text, flags=re.S):
        body, f, i = m[3], {}, 0
        for fm in re.finditer(r"(\w+)\s*=\s*\{", body):
            if fm.start() < i:
                continue
            d, j = 1, fm.end()
            while d and j < len(body):
                d += {"{": 1, "}": -1}.get(body[j], 0)
                j += 1
            f[fm[1].lower()] = " ".join(body[fm.end():j - (d == 0)].split())
            i = j
        out[m[2].strip()] = f
    return out


def fmt_entry(key, f):
    names = []
    raw = f["author"]
    for a in ([raw] if raw.startswith("{") and raw.endswith("}") else raw.split(" and ")):
        a = a.strip()
        if a.startswith("{"):
            names.append(a[1:-1])
        elif "," in a:
            last, first = (x.strip() for x in a.split(",", 1))
            names.append(f"{first} {last}")
        else:
            names.append(a)
    if len(names) > 6:
        names = names[:5] + [r"others"]
    s = join(names) + f". {f['title']}."
    if "journal" in f:
        s += rf" \emph{{{f['journal']}}}"
        if "volume" in f:
            s += f", {f['volume']}" + (f"({f['number']})" if "number" in f else "")
        if "pages" in f:
            s += f":{f['pages']}"
    elif "booktitle" in f:
        s += rf" In \emph{{{f['booktitle']}}}" + (f", pages {f['pages']}" if "pages" in f else "")
    elif "institution" in f:
        s += f" Technical Report {f.get('number', '')}, {f['institution']}".replace("Report TR", "Report TR")
    elif "publisher" in f:
        s += f" {f['publisher']}" + (f", {f['edition']} edition" if "edition" in f else "")
    elif "howpublished" in f:
        s += f" {f['howpublished']}"
    s += f", {f['year']}."
    if "note" in f:
        s += f" {f['note']}."
    return rf"\bibitem{{{key}}} {s}"


def pipeline_figure(path):
    fig, ax = plt.subplots(figsize=(9.5, 3.9))
    ax.axis("off")
    W, H = 2.05, 0.82
    X, Y = [0, 2.6, 5.2, 7.8], [2.6, 1.3, 0]
    box = {"raw": (0, 0, "Raw WESAD\nchest 700 Hz\nwrist 4-64 Hz"), "sig": (1, 0, "HR, HRV, EDA tonic\nand phasic, breathing"),
           "norm": (2, 0, "1 Hz tables,\nbaseline z-scores"), "win": (3, 0, "60 s windows,\n5 s stride, target y"),
           "med": (0, 1, "Meditation:\ngroups, ITSA"), "gt": (1, 1, "Stress end,\nrecovery time"),
           "mod": (3, 1, "RF, XGBoost, LSTM,\nTCN, Transformer\n(LOSO)"), "dom": (1, 2, "Cross-dataset test\n(DriveDB)"),
           "ana": (2, 2, "Ablation, robustness,\nSHAP, attention"), "post": (3, 2, "Adaptation, Kalman,\nHR latch")}
    P = {}
    for k, (c, r, t) in box.items():
        x, y = X[c], Y[r]
        P[k] = (x, y)
        ax.add_patch(plt.Rectangle((x - W / 2, y - H / 2), W, H, fc="#f3f2ee", ec=INK2, lw=1))
        ax.text(x, y, t, ha="center", va="center", fontsize=9, color=INK)

    def arrow(a, b, side):
        (x0, y0), (x1, y1) = P[a], P[b]
        s = {"r": ((x0 + W / 2, y0), (x1 - W / 2, y1)), "l": ((x0 - W / 2, y0), (x1 + W / 2, y1)),
             "d": ((x0, y0 - H / 2), (x1, y1 + H / 2))}[side]
        ax.annotate("", xy=s[1], xytext=s[0], arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.2))

    for a, b, s in [("raw", "sig", "r"), ("sig", "norm", "r"), ("norm", "win", "r"), ("sig", "gt", "d"), ("gt", "med", "l"),
                    ("win", "mod", "d"), ("mod", "post", "d"), ("post", "ana", "l"), ("ana", "dom", "l")]:
        arrow(a, b, s)
    ax.plot([X[1] + W / 2, X[3] - 0.55], [Y[1], Y[1]], color=INK2, lw=1.2, zorder=0)      # gt -> win
    ax.lines[-1].set_xdata([X[1] + W / 2, 6.5])
    ax.plot([6.5, 6.5], [Y[1], 1.95], color=INK2, lw=1.2)
    ax.plot([6.5, 7.2], [1.95, 1.95], color=INK2, lw=1.2)
    ax.annotate("", xy=(7.2, Y[0] - H / 2), xytext=(7.2, 1.95), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.2))
    ax.set_xlim(-1.15, 8.95)
    ax.set_ylim(-0.5, 3.1)
    fig.savefig(path)
    plt.close(fig)


def light_png(src, dst, max_w):
    im = Image.open(src)
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGB", im.size, "white")
        bg.paste(im, mask=im.split()[-1])
        im = bg
    im = im.convert("RGB")
    if im.width > max_w:
        im = im.resize((max_w, round(im.height * max_w / im.width)), Image.LANCZOS)
    im.quantize(256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE).save(dst, optimize=True)


MAIN = r"""% !TeX program = pdflatex
% Light build for Overleaf's free plan. Compiler: pdfLaTeX, main document: main.tex
% Still too slow? Use the arrow next to Recompile > Compile mode > Fast [draft] (hides figures),
% or uncomment the \includeonly line below to compile a few chapters at a time.
\pdfcompresslevel=2
\pdfobjcompresslevel=0
\pdfminorversion=5
\documentclass[12pt,a4paper,oneside]{report}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{lmodern}
\usepackage[a4paper,left=3.2cm,right=2.5cm,top=2.5cm,bottom=2.5cm]{geometry}
\usepackage{setspace}
\usepackage{amsmath,amssymb}
\usepackage{graphicx}
\usepackage{booktabs,array,tabularx}
\usepackage[font=small,labelfont=bf]{caption}
\usepackage{subcaption}
\usepackage{xcolor}
\usepackage{float}
\usepackage{placeins}
\usepackage[hidelinks]{hyperref}

\graphicspath{{figures/}}
\onehalfspacing
\emergencystretch=2em
\input{details}          % <-- EDIT details.tex: name, university, supervisor, ...
\newcommand{\Trec}{T_{\mathrm{rec}}}
\newcommand{\Tse}{T_{\mathrm{end}}}
\newsavebox{\fitbox}     % tables wider than the text are scaled down to fit
\newenvironment{fitwidth}{\begin{lrbox}{\fitbox}}{\end{lrbox}%
  \ifdim\wd\fitbox>\linewidth\resizebox{\linewidth}{!}{\usebox{\fitbox}}\else\usebox{\fitbox}\fi}
\newcommand{\keybox}[2]{%
  \par\medskip\noindent
  \fcolorbox{black!30}{black!4}{\parbox{\dimexpr\linewidth-2\fboxsep-2\fboxrule}{\textbf{#1.} #2}}%
  \par\medskip}

%\includeonly{chapters/07_audit,chapters/08_v2}   % <-- uncomment to compile only some chapters

\begin{document}
\pagenumbering{roman}
\include{chapters/00_front}
\tableofcontents
\clearpage
\pagenumbering{arabic}
"""

if __name__ == "__main__":
    for d in ("figures", "tables", "chapters"):
        (OUT / d).mkdir(parents=True, exist_ok=True)
    texts = {c: (SRC / "chapters" / f"{c}.tex").read_text(encoding="utf-8") for c in CHAPTERS}
    order = []
    for c in CHAPTERS:
        for g in re.findall(r"\\cite\{([^}]*)\}", texts[c]):
            order += [k.strip() for k in g.split(",") if k.strip() not in order]
    for c, s in texts.items():
        (OUT / "chapters" / f"{c}.tex").write_text(light_tex(s), encoding="utf-8", newline="\n")
    for p in (SRC / "tables").glob("*.tex"):
        (OUT / "tables" / p.name).write_text(light_tex(p.read_text(encoding="utf-8")), encoding="utf-8", newline="\n")
    details = OUT / "details.tex"
    details.write_text((SRC / "details.tex").read_text(encoding="utf-8"), encoding="utf-8", newline="\n")
    E = bib_entries((SRC / "references.bib").read_text(encoding="utf-8"))
    bib = "\n".join(fmt_entry(k, E[k]) for k in order)
    body = "".join(f"\\include{{chapters/{c}}}\n" for c in CHAPTERS if c[0] in "01" and c != "00_front")
    app = "".join(f"\\include{{chapters/{c}}}\n" for c in CHAPTERS if c[0] in "ABC")
    (OUT / "main.tex").write_text(MAIN + body + "\\input{bibliography}\n\\appendix\n" + app + "\\end{document}\n", encoding="utf-8", newline="\n")
    (OUT / "bibliography.tex").write_text(
        "\\clearpage\\phantomsection\\addcontentsline{toc}{chapter}{Bibliography}\n\\begin{thebibliography}{99}\n" + bib + "\n\\end{thebibliography}\n",
        encoding="utf-8", newline="\n")
    pipeline_figure(OUT / "pipeline_raw.png")
    light_png(OUT / "pipeline_raw.png", OUT / "figures" / "pipeline.png", 1500)
    (OUT / "pipeline_raw.png").unlink()
    used_tex = "".join(f.read_text(encoding="utf-8") for f in OUT.rglob("*.tex"))
    wanted = set(re.findall(r"includegraphics(?:\[[^\]]*\])?\{([^}#]*)\}", used_tex))
    wanted |= {f"week2_{s}_recovery_validation" for s in re.findall(r"\\valfig\{(S\d+)\}", used_tex)} | {"pipeline"}
    for f in (OUT / "figures").glob("*.png"):
        if f.stem not in wanted:
            f.unlink()
    for p in (SRC / "figures").glob("*.png"):
        if p.stem not in wanted:
            continue
        light_png(p, OUT / "figures" / p.name, 900 if p.name.startswith("week2_") else 1500)
    used = "".join(f.read_text(encoding="utf-8") for f in OUT.rglob("*.tex"))
    files = [f for f in sorted(OUT.rglob("*")) if f.suffix in (".tex", ".png")]
    with zipfile.ZipFile(ROOT / "thesis_overleaf.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, f.relative_to(OUT).as_posix())
    ims = [Image.open(f) for f in files if f.suffix == ".png"]
    print(f"{len(files)} files, {len(ims)} images, {sum(i.width * i.height for i in ims) / 1e6:.1f} MP, modes {set(i.mode for i in ims)}, "
          f"info keys {set(k for i in ims for k in i.info)}, zip {(ROOT / 'thesis_overleaf.zip').stat().st_size / 1e6:.1f} MB, {len(order)} refs")
