"""Criterio reproducible de truncamiento para el corpus H3 (el corpus no guarda el stop_reason).

Una narrativa se considera COMPLETA si:
  (a) su último carácter no blanco cierra una oración ([.!?…], admitiendo cierres )]"'*_ detrás), salvo que
      el último token sea un número cortado en el punto decimal ("2,539." / "220,842." / "+0."); o
  (b) su última línea es una línea de cierre en cursiva ("*Prepared by: …*", "*Status: …*").
En cualquier otro caso se considera TRUNCADA. Además se cuenta si la narrativa llega a una sección de
limitaciones (cualquier mención de "limitation").
Uso: python truncamiento.py <corpus.jsonl>  -> imprime la tabla y escribe truncamiento_por_narrativa.csv
"""
import csv, json, re, sys
from collections import defaultdict
from pathlib import Path

FIN = re.compile(r"[.!?…][)\]\"'”’*_\s]*$")
NUM_CORTADO = re.compile(r"(^|\s|\|)[+\-]?(\d{1,3}(,\d{3})+|0)\.$")
LINEA_CIERRE = re.compile(r"^\*[^*\n].*\*$")

def completa(texto: str) -> bool:
    t = texto.rstrip()
    if not t:
        return False
    ultima = t.splitlines()[-1].strip()
    if LINEA_CIERRE.match(ultima):
        return True
    return bool(FIN.search(t)) and not NUM_CORTADO.search(t)

def grupo(r):
    return ("Modelo menor" if "haiku" in r["modelo"] else "Modelo mayor") + " · " + r["condicion"]

def main(ruta):
    corpus = [json.loads(l) for l in open(ruta, encoding="utf-8")]
    agg = defaultdict(lambda: [0, 0, 0])
    filas = []
    for r in corpus:
        g = grupo(r); c = completa(r["sar"]); lim = bool(re.search(r"limitation", r["sar"], re.I))
        agg[g][0] += 1; agg[g][1] += (not c); agg[g][2] += lim
        filas.append({"caso": r["caso"], "grupo": g, "truncada": int(not c), "menciona_limitaciones": int(lim),
                      "ultimos_80": r["sar"].rstrip()[-80:].replace("\n", " ")})
    print("| Grupo | n | Truncadas | % | Mencionan limitaciones |\n|---|---|---|---|---|")
    for g, (n, tr, li) in sorted(agg.items()):
        print(f"| {g} | {n} | {tr} | {100*tr/n:.0f} % | {li} |")
    out = Path(ruta).with_name("truncamiento_por_narrativa.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0].keys())); w.writeheader(); w.writerows(filas)
    print("->", out)

if __name__ == "__main__":
    main(sys.argv[1])
