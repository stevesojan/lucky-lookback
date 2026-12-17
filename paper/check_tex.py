"""Static checks for the LaTeX draft (no TeX engine needed):
labels vs references, citation keys vs refs.bib, figure files, brace balance, long prose sentences, first person."""
import re, pathlib, sys

ROOT = pathlib.Path(__file__).resolve().parent
files = [ROOT / "main.tex"] + sorted((ROOT / "sections").glob("*.tex")) + sorted((ROOT / "appendix").glob("*.tex")) \
        + sorted((ROOT / "tables").glob("*.tex"))
text = {f: f.read_text(encoding="utf8") for f in files}
alltex = "\n".join(text.values())

labels = set(re.findall(r"\\label\{([^}]+)\}", alltex))
refs = set()
for m in re.finditer(r"\\(?:c|C)?ref\{([^}]+)\}|\\eqref\{([^}]+)\}", alltex):
    for k in (m.group(1) or m.group(2)).split(","):
        refs.add(k.strip())
print("undefined refs:", sorted(refs - labels))
print("unused labels:", sorted(labels - refs))

bib = (ROOT / "refs.bib").read_text(encoding="utf8")
bibkeys = set(re.findall(r"@\w+\{([^,]+),", bib))
cites = set()
for m in re.finditer(r"\\cite[pt]?\*?(?:\[[^\]]*\])?\{([^}]+)\}", alltex):
    cites.update(k.strip() for k in m.group(1).split(","))
print("missing bib keys:", sorted(cites - bibkeys))
print("uncited bib keys:", sorted(bibkeys - cites))

figdir = ROOT.parent / "results" / "figures"
for g in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", alltex):
    if not (figdir / g).exists():
        print("missing figure:", g)

for f, t in text.items():
    body = re.sub(r"(?<!\\)%.*", "", t)
    if body.count("{") != body.count("}"):
        print(f"brace mismatch in {f.name}: {{={body.count('{')} }}={body.count('}')}")
    for env in ("equation", "theorem", "proposition", "lemma", "corollary", "enumerate", "itemize", "table", "figure",
                "tabular", "assumption", "remark", "algorithm", "abstract", "definition"):
        b = len(re.findall(r"\\begin\{" + env + r"\*?\}", body)); e = len(re.findall(r"\\end\{" + env + r"\*?\}", body))
        if b != e:
            print(f"env mismatch {env} in {f.name}: {b} vs {e}")

# prose checks: strip math, commands
def prose_sentences(t):
    t = re.sub(r"(?<!\\)%.*", "", t)
    t = re.sub(r"\\begin\{(equation|align|tabular|table|figure|algorithm)\*?\}.*?\\end\{\1\*?\}", " ", t, flags=re.S)
    t = re.sub(r"\$[^$]*\$", "X", t)
    t = re.sub(r"\\\[.*?\\\]", "X", t, flags=re.S)
    t = re.sub(r"\\(c|C)?ref\{[^}]*\}", "Ref", t)
    t = re.sub(r"\\cite[pt]?(\[[^\]]*\])?\{[^}]*\}", "Cite", t)
    t = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?", " ", t)
    t = t.replace("{", " ").replace("}", " ")
    t = re.sub(r"\s+", " ", t)
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z])", t) if s.strip()]

long_total = 0
for f, t in text.items():
    if f.name.startswith(("main",)):
        continue
    for s in prose_sentences(t):
        w = len(s.split())
        if w > 22:
            long_total += 1
            print(f"LONG({w}) {f.name}: {s[:160]}")
print("long sentences (>22 words):", long_total)
for f, t in text.items():
    for m in re.finditer(r"\b(we|We|our|Our|us)\b", re.sub(r"(?<!\\)%.*", "", t)):
        print("first person in", f.name, ":", t[max(0, m.start() - 40):m.end() + 40].replace("\n", " "))
