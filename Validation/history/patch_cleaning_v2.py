"""One-off patch: cleaning rules v2 (listing/tag pages, title-copy line, footers, URL encoding, mojibake)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CFG, UTL, MAIN, VAL = (ROOT / "Data_Clean" / "config.json", ROOT / "Data_Clean" / "utils.py",
                       ROOT / "Data_Clean" / "main.py", ROOT / "docs" / "validate_clean.py")

def read(p): return p.read_text(encoding="utf-8-sig").replace("\r\n", "\n")

cfg = json.loads(read(CFG))
if "listing_pages" in cfg:
    raise SystemExit("Already patched (listing_pages exists in config). Nothing changed.")

UTILS_APPEND = r'''

# ---------------------------------------------------------------- cleaning rules v2
_MOJI_PAIR = re.compile("[\u00c2-\u00df][\u0080-\u00bf\u0152\u0153\u0160\u0161\u0178\u017d\u017e\u0192\u02c6\u02dc\u2013\u2014\u2018-\u201e\u2020-\u2022\u2026\u2030\u2039\u203a\u20ac\u2122]")
_MOJI_LOST_HYPHEN = re.compile("(?<=[A-Za-z])\u00c3(?=[a-z])")
_URL_SAFE = "%:/?#[]@!$&'()*+,;=-._~"


def repair_mojibake_local(s: str):
    """Repair UTF-8-read-as-cp1252 sequences one by one (whole-string repair fails on mixed text).
    'A-tilde' followed by a lowercase letter inside a word is an i-acute whose soft hyphen was stripped."""
    n = 0

    def fix(m):
        nonlocal n
        try:
            out = m.group(0).encode("cp1252").decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            return m.group(0)
        n += 1
        return out

    s = _MOJI_PAIR.sub(fix, s)
    s, k = _MOJI_LOST_HYPHEN.subn("\u00ed", s)
    return s, n + k


def encode_url(url: str) -> str:
    """Percent-encode spaces / non-ASCII characters so the stored URL is a valid, clickable URL."""
    u = url.strip()
    if re.search(r"[^\x21-\x7e]", u):
        return quote(u, safe=_URL_SAFE)
    return u


def listing_mask(df: pd.DataFrame, lp: dict) -> pd.Series:
    """Tag/topic pages and pages that are lists of 'By <author> . <date>' headlines are not articles."""
    url_hit = df["origin"].map(lambda o: any(p in o for p in lp["url_contains"]))
    rx = re.compile(lp["byline_regex"])
    n_by = df["content"].map(lambda c: sum(1 for ln in c.split("\n") if rx.match(ln.strip())))
    return url_hit | (n_by >= lp["min_byline_lines"])


def strip_leading_title(text: str, title: str):
    """Drop the first line when it only repeats the headline (optionally followed by a short suffix)."""
    if not text or not title:
        return text, 0
    lines = text.split("\n")
    first_raw = lines[0].strip()
    first, t = norm_key(first_raw), norm_key(title)
    if t and first and (first == t or (first.startswith(t) and len(first_raw) <= len(title) + 30
                                       and not first_raw.endswith("."))):
        return "\n".join(lines[1:]).strip(), 1
    return text, 0
'''

def patch(text, edits, label):
    for old, new in edits:
        if text.count(old) != 1:
            raise SystemExit(f"[{label}] anchor not found exactly once:\n{old!r}\nNothing was changed.")
        text = text.replace(old, new)
    return text

utils_new = patch(read(UTL), [
    ("from urllib.parse import urlparse\n", "from urllib.parse import quote, urlparse\n"),
    ('    s, fixed = _repair_mojibake(s)\n    if fixed:\n        ops["encoding_mojibake_repaired"] += 1\n',
     '    s, fixed = _repair_mojibake(s)\n    if fixed:\n        ops["encoding_mojibake_repaired"] += 1\n'
     '    else:\n        s, n_loc = repair_mojibake_local(s)\n        if n_loc:\n            ops["encoding_mojibake_repaired_locally"] += 1\n'),
], "utils.py") + UTILS_APPEND

main_new = patch(read(MAIN), [
    ("    # 3. URL validation\n",
     "    # 3. URL validation\n"
     "    enc = df[\"origin\"].map(utils.encode_url)\n"
     "    add(\"urls_percent_encoded\", (enc != df[\"origin\"]).sum(), \"spaces/non-ASCII characters in URL encoded\")\n"
     "    df[\"origin\"] = enc\n"),
    ("    # 5. Boilerplate / navigation removal\n",
     "    # 4b. Listing / tag pages (headline lists, not articles)\n"
     "    add(\"removed_listing_or_tag_page\", utils.mark(df, utils.listing_mask(df, cfg[\"listing_pages\"]), \"listing_or_tag_page\"),\n"
     "        \"tag/topic URLs and pages made mostly of 'By <author> . <date>' headline lines\")\n\n"
     "    # 5. Boilerplate / navigation removal\n"),
    ("    n_freq = n_pat = changed = 0\n", "    n_freq = n_pat = changed = n_title = 0\n"),
    ('    for text, src in zip(df.loc[alive, "content"], df.loc[alive, "source"]):\n',
     '    for text, src, ttl in zip(df.loc[alive, "content"], df.loc[alive, "source"], df.loc[alive, "title"]):\n'),
    ("        changed += int(out != text)\n",
     "        changed += int(out != text)\n        out, st = utils.strip_leading_title(out, ttl)\n        n_title += st\n"),
    ('    add("records_with_boilerplate_removed", changed)\n',
     '    add("records_with_boilerplate_removed", changed)\n'
     '    add("leading_title_line_removed", n_title, "first line of content only repeated the headline")\n'),
    ('for k in ("validation", "boilerplate", "dedup", "date", "fill")}',
     'for k in ("validation", "boilerplate", "dedup", "date", "fill", "listing_pages")}'),
], "main.py")

cfg["boilerplate"]["line_patterns"] += [
    r"^published in dawn\b.{0,60}$",
    r"^comments(?: \(\d+\))?$",
    r"^all facts and information are the sole responsibility of the writer\.?$",
    r"^get in touch$",
    r"^highlights$",
]
cfg["listing_pages"] = {"url_contains": ["/tag/"],
                        "byline_regex": "^By .{1,60} \u00b7 \\d{1,2} \\w+ \\d{4}$",
                        "min_byline_lines": 5}

val_msg = "validate_clean.py not found or changed - skipped (optional)"
if VAL.exists():
    try:
        val_new = patch(read(VAL), [
            ("|window\\.", ""),
            ('check("origin not http(s) url", (~df.origin.str.match(r"^https?://\\S+$")).sum())\n',
             'check("origin not http(s) url", (~df.origin.str.match(r"^https?://\\S+$")).sum())\n'
             'check("tag pages in clean", df.origin.str.contains("/tag/").sum())\n'
             'check("content with >=5 By-X-date lines", df.content.map(lambda c: sum(bool(re.match(r"^By .{1,60} \\u00b7 ", l.strip())) for l in c.splitlines()) >= 5).sum())\n'
             'for _lab, _p in {"Dawn footer": r"(?m)^Published in Dawn", "Tribune COMMENTS": r"(?m)^COMMENTS(?: \\(\\d+\\))?$", '
             '"BBC Get in touch": r"(?m)^Get in touch$", "Tribune disclaimer": r"(?m)^All facts and information", "HIGHLIGHTS": r"(?m)^HIGHLIGHTS$"}.items():\n'
             '    check(f"footer left: {_lab}", df.content.str.contains(_p, regex=True).sum())\n'),
        ], "validate_clean.py")
        VAL.write_text(val_new, encoding="utf-8"); val_msg = "validate_clean.py updated"
    except SystemExit as e:
        val_msg = "validate_clean.py skipped: " + str(e).splitlines()[0]

UTL.write_text(utils_new, encoding="utf-8", newline="\n")
MAIN.write_text(main_new, encoding="utf-8", newline="\n")
CFG.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
print("Patched config.json, utils.py, main.py |", val_msg)
