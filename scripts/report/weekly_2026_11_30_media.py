"""Media by path for the review of 30 Nov - 6 Dec 2026: the notebook stays small because images and videos are not embedded.

`SETUP` is the source of the notebook's first code cell. It replaces `IPython.display.Image` and `Video` by classes that show
`<img src>` / `<video src>` with the path of the file relative to report/, where the notebook lives, so Jupyter (and VS Code
next to the folder) loads the tracked files in report/media/ itself. The section modules keep calling
`display(Image(filename=...))` and `Video(path, embed=True)` and never know the difference. A missing file stops the execution; `CHECK` (the last cell)
prints how many files were shown.
"""

SETUP = '''
from pathlib import Path

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "affordance_vla").is_dir())
NOTEBOOK_DIR = ROOT / "report"  # media are referenced relative to this folder, where the notebook is

import IPython.display as _display  # noqa: E402


USED = []  # every media file shown, for the check in the last cell


def _relative(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)  # a missing figure stops the execution instead of showing an empty box
    USED.append(path)
    return path.resolve().relative_to(NOTEBOOK_DIR.resolve()).as_posix()


class Image:  # replaces IPython.display.Image: a link to the file, not its bytes
    def __init__(self, filename, width=None, **_):
        self.src, self.width = _relative(filename), width

    def _repr_html_(self):
        size = f' width="{self.width}"' if self.width else ""
        return f'<img src="{self.src}"{size} style="max-width:100%">'


class Video:  # replaces IPython.display.Video (embed is ignored: the file is linked)
    def __init__(self, path, width=None, **_):
        self.src, self.width = _relative(path), width

    def _repr_html_(self):
        size = f' width="{self.width}"' if self.width else ""
        return f'<video src="{self.src}"{size} controls loop muted style="max-width:100%"></video>'


_display.Image, _display.Video = Image, Video
from IPython.display import display  # noqa: E402
'''.strip("\n")

CHECK = '''
print(f"{len(USED)} media files shown by path, all found; first: {USED[0].relative_to(ROOT)}")
'''.strip("\n")
