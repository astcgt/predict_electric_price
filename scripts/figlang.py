"""Language switch for the doc figures (scripts/build_findings_figures.py, scripts/build_model_figures.py).
FIG_LANG=en renders every figure with English text into docs/img/en/ (used by docs/FINAL_MODELS.en.md); the default (zh) is unchanged.
How: every matplotlib Text passes through Text.set_text, which is wrapped to translate the string. Whole strings are looked up first,
then known phrases are replaced longest first, so labels built with f-strings keep their numbers. Any string that still contains
Chinese is collected and reported at exit (and makes the run fail), so no label is left untranslated silently.
"""
from __future__ import annotations
import atexit, os, re, sys
from pathlib import Path

LANG = os.environ.get("FIG_LANG", "zh")
CJK = re.compile(r"[　-〿一-鿿＀-￯]")
MISSING: set[str] = set()


def out_dir(base: Path) -> Path:
    return base / "en" if LANG == "en" else base


def tr(s):
    if LANG != "en" or not isinstance(s, str) or not CJK.search(s):
        return s
    from figlang_en import PHRASES, WHOLE
    if s in WHOLE:
        return WHOLE[s]
    t = s
    for zh in sorted(PHRASES, key=len, reverse=True):
        if zh in t:
            t = t.replace(zh, PHRASES[zh])
    if CJK.search(t):
        MISSING.add(s)
    return t


def install():
    if LANG != "en":
        return
    import matplotlib.text as mtext
    orig = mtext.Text.set_text

    def set_text(self, s):
        return orig(self, tr(s if s is None or isinstance(s, str) else str(s)))
    mtext.Text.set_text = set_text

    @atexit.register
    def _report():
        if MISSING:
            print(f"figlang: {len(MISSING)} strings still contain Chinese:", file=sys.stderr)
            for m in sorted(MISSING):
                print("  " + repr(m), file=sys.stderr)
            os._exit(3)
