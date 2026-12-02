"""Build Crossref-ready references in bibliography order."""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(r"D:\projects\nutri-range-opt-survey\manuscript\swevo")
bbl = (ROOT / "main.bbl").read_text(encoding="utf-8")
bib = (ROOT / "references.bib").read_text(encoding="utf-8")
keys = re.findall(r"\\bibitem\{([^}]+)\}", bbl)

entries = re.split(r"\n@", "\n" + bib)
bykey = {}
for e in entries:
    m = re.match(r"(\w+)\{([^,]+),", e)
    if not m:
        continue
    typ, key = m.group(1), m.group(2).strip()

    def field(name: str) -> str | None:
        fm = re.search(r"(?m)^\s*" + name + r"\s*=\s*([{\"'])", e)
        if not fm:
            return None
        opener = fm.group(1)
        i = fm.end()
        if opener == '"':
            j = e.find('"', i)
            return e[i:j]
        depth = 1
        j = i
        while j < len(e) and depth:
            if e[j] == "{":
                depth += 1
            elif e[j] == "}":
                depth -= 1
            j += 1
        return e[i : j - 1]

    def clean(s: str | None) -> str | None:
        if not s:
            return s
        s = re.sub(r"\\[a-zA-Z]+\{([^}]*)\}", r"\1", s)
        s = s.replace("{", "").replace("}", "").replace("~", " ")
        return re.sub(r"\s+", " ", s).strip()

    bykey[key] = {
        "type": typ,
        "title": clean(field("title")),
        "authors": clean(field("author")),
        "year": clean(field("year")),
        "journal": clean(field("journal") or field("booktitle") or ""),
        "doi": (field("doi") or "").strip(),
    }

missing = [k for k in keys if k not in bykey]
refs = []
for i, k in enumerate(keys, 1):
    r = bykey.get(k, {})
    year = r.get("year")
    refs.append({
        "id": str(i),
        "key": k,
        "doi": r.get("doi") or None,
        "title": r.get("title"),
        "authors": r.get("authors"),
        "year": int(year) if year and str(year).isdigit() else year,
        "journal": r.get("journal") or None,
        "type": r.get("type"),
    })

out = ROOT / "article_check_refs.json"
out.write_text(json.dumps({"missing": missing, "refs": refs}, ensure_ascii=False, indent=2), encoding="utf-8")
print("n", len(refs), "missing", missing)
for r in refs:
    print(f"{r['id']:>2} {r['year']} {r['type']:10} {(r['journal'] or '-'):55} {r['doi']}")
