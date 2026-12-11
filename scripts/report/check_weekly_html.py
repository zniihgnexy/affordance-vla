"""Open the exported weekly-review HTML in headless Chrome and take one screenshot per section.

    python scripts/report/check_weekly_html.py /tmp/weekly_review_2026-12-07.html /tmp/weekly_shots [section numbers ...]

Per section (every `<h2>`) only that section's cells are shown and the page (1500 px wide, 5200 px high) is saved as `section_<nn>.png`
(section_00 is the title). It does not judge a figure's content: open the screenshots. Needs Google Chrome; the SwiftShader flags give WebGL without a GPU.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
FLAGS = [
    "--headless=new",
    "--use-gl=angle",
    "--use-angle=swiftshader",
    "--enable-unsafe-swiftshader",
    "--hide-scrollbars",
]
ONLY_SECTION = (  # show only the cells of section n (n < 0: the cells before the first section), so no scrolling is needed
    "<script>window.addEventListener('load',()=>{const n=+new URLSearchParams(location.search).get('s');"
    "const cells=[...document.querySelectorAll('main > .jp-Cell')];const heads=cells.map((c,i)=>c.querySelector('h2')?i:-1).filter(i=>i>=0);"
    "const lo=n<0?0:heads[n],hi=n<0?heads[0]:(heads[n+1]??cells.length);"
    "cells.forEach((c,i)=>{if(i<lo||i>=hi)c.style.display='none'});document.title='ready'})</script>"
)


def run(url: str, *extra: str, budget: int = 15000, size: str = "1500,1100") -> str:
    cmd = [CHROME, *FLAGS, f"--window-size={size}", f"--virtual-time-budget={budget}", *extra, url]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=240, check=False).stdout


def main(html: Path, out: Path, only: list[int] | None = None, height: int = 5200) -> None:
    out.mkdir(parents=True, exist_ok=True)
    page = out / "page.html"
    page.write_text(html.read_text().replace("</body>", ONLY_SECTION + "</body>", 1))
    dom = run(f"{page.as_uri()}?s=-1", "--dump-dom")
    n_sections = len(re.findall(r"<h2[ >]", dom))
    print(f"sections (h2): {n_sections}")
    for n in only if only is not None else range(-1, n_sections):
        shot = out / f"section_{n + 1:02d}.png"
        run(f"{page.as_uri()}?s={n}", f"--screenshot={shot}", size=f"1500,{height}")
        print("wrote", shot.name, shot.stat().st_size if shot.exists() else "MISSING", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), [int(a) for a in sys.argv[3:]] or None)
