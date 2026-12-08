"""Patch v3: repeated headline copies, broader Tribune disclaimer, two more mojibake rules."""
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
CFG, UTL = ROOT / "Data_Clean" / "config.json", ROOT / "Data_Clean" / "utils.py"
read = lambda p: p.read_text(encoding="utf-8-sig").replace("\r\n", "\n")

cfg = json.loads(read(CFG))
pats = cfg["boilerplate"]["line_patterns"]
NEW_PAT = r"^all facts and information\b.{0,80}$"
if NEW_PAT in pats:
    raise SystemExit("Already patched. Nothing changed.")
hits = [i for i, p in enumerate(pats) if "all facts and information" in p]
if len(hits) != 1:
    raise SystemExit(f"Expected exactly one disclaimer pattern, found {len(hits)}. Nothing changed.")
pats[hits[0]] = NEW_PAT

u = read(UTL)
OLD_MOJI = r'''    s, k = _MOJI_LOST_HYPHEN.subn("\u00ed", s)
    return s, n + k
'''
NEW_MOJI = r'''    s, k = _MOJI_LOST_HYPHEN.subn("\u00ed", s)
    s, k2 = re.subn("(?<=[a-z])\u00c3(?= )", "\u00e0", s)   # "dej" + A-tilde + space -> "deja vu"
    k3 = s.count("\u00c3lys")
    s = s.replace("\u00c3lys", "\u00c9lys")                  # Elysee
    return s, n + k + k2 + k3
'''
OLD_DEF = "def strip_leading_title(text: str, title: str):\n"
for old in (OLD_MOJI, OLD_DEF):
    if u.count(old) != 1:
        raise SystemExit(f"Anchor not found exactly once:\n{old!r}\nNothing was changed.")
u = u.replace(OLD_MOJI, NEW_MOJI).replace(OLD_DEF, "def _strip_leading_title_once(text: str, title: str):\n")
u += r'''

def strip_leading_title(text: str, title: str, max_copies: int = 3):
    """Some articles carry the headline two or three times; strip repeated copies."""
    removed = 0
    for _ in range(max_copies):
        text, n = _strip_leading_title_once(text, title)
        if not n:
            break
        removed += n
    return text, removed
'''
UTL.write_text(u, encoding="utf-8", newline="\n")
CFG.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
print("Patched utils.py and config.json")
