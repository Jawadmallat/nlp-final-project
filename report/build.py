"""Draw the figures and build report.pdf from the Typst source.

Usage: python report/build.py
"""
import sys
from pathlib import Path

import typst

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

if __name__ == "__main__":
    from report import make_figures
    from src.rating_app import summarize

    make_figures.draw_all()
    print(f"human ratings included: {summarize()['rated']}")
    typst.compile(str(ROOT / "report" / "report.typ"), output=str(ROOT / "report.pdf"),
                  root=str(ROOT))
    print(f"wrote {ROOT / 'report.pdf'}")
