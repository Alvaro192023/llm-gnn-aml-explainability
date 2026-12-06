#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""rescore_h3_v2.py — Re-puntúa el corpus H3 con el verificador original (v1) y el corregido (v2).

Errata del 25/26-sep-2026 (bitácora D034). En `verificar_factualidad`, la expresión regular de
cuentas `\\b[0-9A-F]{7,10}\\b` también atrapa los identificadores de transacción de 7 dígitos.
Como esos IDs no están en la lista blanca de cuentas, cada ID real mencionado sin corchetes
("TX ID 4269459") se contaba como "cuenta sin respaldo". Con contrato las citas van como
[tx_4269459]: el guion bajo impide la coincidencia y no se marcan.

    v1 = función original, copiada literal de codigo/generar_sar.py (se comprueba contra el archivo)
    v2 = v1 con UNA línea cambiada:
         cuentas_sin_soporte = sorted(cuentas_sar - cuentas_ev - set(txs))

Uso:
    python rescore_h3_v2.py --corpus corpus/h3_corpus_sars.jsonl --evidencias M06_Generativa/evidencias
                            [--salida CARPETA] [--prefijo rescore_h3]
                            [--codigo-original M06_Generativa/generar_sar.py]

Entrada: JSONL con un objeto por narrativa, con el esquema del corpus publicado (caso, condicion,
modelo, ok, verificacion, rubrica, segundos, sar). También acepta un .json con una lista de objetos.
Si una línea trae `verificacion`, solo se usa para comprobar que v1 recalculado coincide con lo guardado.
Evidencias: carpeta con los evidencia_tx_*.json congelados; se indexan por `caso`, por nombre de
archivo y por tx_id focal.

Salidas en --salida (por defecto, la carpeta actual):
    <prefijo>_por_condicion.csv   tabla por modelo y condición
    <prefijo>_por_narrativa.csv   una fila por narrativa
    <prefijo>_marcas_v2.csv       una fila por marca que v2 sigue contando, con contexto (auditoría manual)
    <prefijo>.json                meta, tabla y detalle por narrativa

Solo biblioteca estándar (Python 3.8+). No usa red.
"""
import argparse, csv, datetime, hashlib, inspect, json, re, sys
from pathlib import Path

# ========================================================================================
# v1 — COPIA LITERAL de verificar_factualidad (codigo/generar_sar.py; idéntica en
#      M06_Generativa, M11_Pulido/repo/codigo y demo_repo/codigo). NO EDITAR: el script
#      la compara con el archivo original y avisa si difiere.
# ========================================================================================
def verificar_factualidad(sar: str, evidencia: dict) -> dict:
    """Coteja citas, montos, cuentas y bancos del SAR contra la evidencia. Devuelve metricas."""
    txs = {str(evidencia["transaccion_focal"]["tx_id"]): evidencia["transaccion_focal"]}
    for v in evidencia["vecindario_relevante"]:
        txs[str(v["tx_id"])] = v
    citas = re.findall(r"\[tx[_ ]?(\d+)\]", sar)
    citas_validas = [c for c in citas if c in txs]
    citas_invalidas = [c for c in citas if c not in txs]
    montos_ev = set()
    for t in txs.values():
        for k in ("monto_recibido", "monto_pagado"):
            m = str(t[k])
            montos_ev |= {m, f"{float(m):,.2f}", f"{float(m):,.0f}", str(int(float(m)))}
    for r_ in (evidencia.get("entidad_origen_resumen", {}), evidencia.get("entidad_destino_resumen", {})):
        montos_ev |= {str(x) for x in r_.values()}
    cuentas_ev = set()
    fechas_ev = set()
    for t in txs.values():
        cuentas_ev |= {t["cuenta_origen"], t["cuenta_destino"], t["banco_origen"], t["banco_destino"]}
        fechas_ev |= set(re.findall(r"\d+", t["timestamp"]))  # anio/mes/dia/hora citables
    score = evidencia.get("score_modelo", "")
    lista_blanca = (montos_ev | cuentas_ev | fechas_ev | set(txs) |
                    {str(evidencia.get("umbral_operativo", "")), str(score), f"{score:.1f}", f"{score:.2f}", f"{score:.4f}"})
    montos_sar = re.findall(r"(?<![\w.])(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d{4,}(?:\.\d+)?)(?![\w])", sar)
    montos_sin_soporte = [m for m in set(montos_sar)
                          if m not in lista_blanca and m.replace(",", "") not in lista_blanca]
    cuentas_sar = set(re.findall(r"\b[0-9A-F]{7,10}\b", sar))
    cuentas_sin_soporte = sorted(cuentas_sar - cuentas_ev)
    return {"citas_totales": len(citas), "citas_validas": len(citas_validas),
            "citas_invalidas": citas_invalidas,
            "validez_citas": round(len(citas_validas) / max(len(citas), 1), 4),
            "montos_sin_soporte": sorted(montos_sin_soporte),
            "cuentas_o_bancos_sin_soporte": cuentas_sin_soporte,
            "alucinaciones_detectadas": len(citas_invalidas) + len(montos_sin_soporte) + len(cuentas_sin_soporte)}

verificar_factualidad_v1 = verificar_factualidad   # alias explícito


# ========================================================================================
# v2 — idéntica a v1 salvo UNA línea (marcada con <-): un ID de transacción que está en la
#      evidencia no es una cuenta. El script comprueba que no hay ninguna otra diferencia.
# ========================================================================================
def verificar_factualidad_v2(sar: str, evidencia: dict) -> dict:
    """Coteja citas, montos, cuentas y bancos del SAR contra la evidencia. Devuelve metricas."""
    txs = {str(evidencia["transaccion_focal"]["tx_id"]): evidencia["transaccion_focal"]}
    for v in evidencia["vecindario_relevante"]:
        txs[str(v["tx_id"])] = v
    citas = re.findall(r"\[tx[_ ]?(\d+)\]", sar)
    citas_validas = [c for c in citas if c in txs]
    citas_invalidas = [c for c in citas if c not in txs]
    montos_ev = set()
    for t in txs.values():
        for k in ("monto_recibido", "monto_pagado"):
            m = str(t[k])
            montos_ev |= {m, f"{float(m):,.2f}", f"{float(m):,.0f}", str(int(float(m)))}
    for r_ in (evidencia.get("entidad_origen_resumen", {}), evidencia.get("entidad_destino_resumen", {})):
        montos_ev |= {str(x) for x in r_.values()}
    cuentas_ev = set()
    fechas_ev = set()
    for t in txs.values():
        cuentas_ev |= {t["cuenta_origen"], t["cuenta_destino"], t["banco_origen"], t["banco_destino"]}
        fechas_ev |= set(re.findall(r"\d+", t["timestamp"]))  # anio/mes/dia/hora citables
    score = evidencia.get("score_modelo", "")
    lista_blanca = (montos_ev | cuentas_ev | fechas_ev | set(txs) |
                    {str(evidencia.get("umbral_operativo", "")), str(score), f"{score:.1f}", f"{score:.2f}", f"{score:.4f}"})
    montos_sar = re.findall(r"(?<![\w.])(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d{4,}(?:\.\d+)?)(?![\w])", sar)
    montos_sin_soporte = [m for m in set(montos_sar)
                          if m not in lista_blanca and m.replace(",", "") not in lista_blanca]
    cuentas_sar = set(re.findall(r"\b[0-9A-F]{7,10}\b", sar))
    cuentas_sin_soporte = sorted(cuentas_sar - cuentas_ev - set(txs))   # <- v2: un ID de transacción de la evidencia no es una cuenta
    return {"citas_totales": len(citas), "citas_validas": len(citas_validas),
            "citas_invalidas": citas_invalidas,
            "validez_citas": round(len(citas_validas) / max(len(citas), 1), 4),
            "montos_sin_soporte": sorted(montos_sin_soporte),
            "cuentas_o_bancos_sin_soporte": cuentas_sin_soporte,
            "alucinaciones_detectadas": len(citas_invalidas) + len(montos_sin_soporte) + len(cuentas_sin_soporte)}


# ========================================================================================
# Utilidades
# ========================================================================================
LINEA_V1 = "cuentas_sin_soporte = sorted(cuentas_sar - cuentas_ev)"
LINEA_V2 = "cuentas_sin_soporte = sorted(cuentas_sar - cuentas_ev - set(txs))"
# sha256 del corpus publicado (corpus/README_corpus.md); solo se usa para informar si coincide.
SHA256_CORPUS_PUBLICADO = "c9706c921080b3e88b6fb804ebceb6512a43bd00f453e759fd7276b49a96bfa9"

COND = {"grounded": "con contrato", "raw": "generación libre", "score_only": "solo puntaje"}
ORDEN = [("mayor", "grounded"), ("mayor", "score_only"), ("mayor", "raw"), ("menor", "grounded")]


def familia(modelo):
    m = str(modelo).lower()
    if "haiku" in m:
        return "menor"
    if "sonnet" in m:
        return "mayor"
    return str(modelo)


def etiqueta(fam, condicion):
    nombre = {"mayor": "Modelo mayor", "menor": "Modelo menor"}.get(fam, fam)
    return f"{nombre} · {COND.get(condicion, condicion)}"


def comprobar_copia_literal(ruta):
    """True si v1 es idéntica a la función del archivo original; False si difiere; None si no hay archivo."""
    if not ruta or not Path(ruta).is_file():
        return None
    t = Path(ruta).read_text(encoding="utf-8").replace("\r\n", "\n")
    try:
        i = t.index("def verificar_factualidad(")
        j = t.find("\ndef ", i + 1)
        original = (t[i:] if j < 0 else t[i:j]).rstrip()
    except ValueError:
        return False
    propia = inspect.getsource(verificar_factualidad_v1).replace("\r\n", "\n").rstrip()
    return original == propia


def comprobar_v2_una_linea():
    """True si v2 difiere de v1 exactamente en la línea de cuentas (aparte del nombre de la función)."""
    a = inspect.getsource(verificar_factualidad_v1).splitlines()
    b = inspect.getsource(verificar_factualidad_v2).replace(
        "def verificar_factualidad_v2(", "def verificar_factualidad(").splitlines()
    if len(a) != len(b):
        return False
    distintas = [(x, y) for x, y in zip(a, b) if x != y]
    return (len(distintas) == 1 and distintas[0][0].strip() == LINEA_V1
            and distintas[0][1].split("#")[0].strip() == LINEA_V2)


def cargar_corpus(ruta):
    texto = Path(ruta).read_text(encoding="utf-8-sig")
    if texto.lstrip().startswith("["):
        return json.loads(texto)
    return [json.loads(l) for l in texto.splitlines() if l.strip()]


def cargar_evidencias(carpeta):
    idx, archivos = {}, sorted(Path(carpeta).glob("evidencia_tx_*.json"))
    for f in archivos:
        ev = json.loads(f.read_text(encoding="utf-8"))
        for k in {f.stem, f.stem.replace("evidencia_", ""), str(ev.get("caso", "")),
                  str(ev["transaccion_focal"]["tx_id"])}:
            if k:
                idx[k] = (ev, f.name)
    return idx, len(archivos)


def buscar_evidencia(idx, caso):
    c = str(caso).strip()
    for k in (c, c.replace("evidencia_", ""), "tx_" + c, re.sub(r"\D", "", c)):
        if k in idx:
            return idx[k]
    return None, None


# ---------------- clasificación heurística de los montos que v2 sigue marcando ----------------
# Un monto se clasifica "aproximacion_o_rango" si TODAS sus apariciones en el texto llevan una
# pista de aproximación o de rango (approximately, about, roughly, over, under, sub-, up to,
# at least, between, ~, "X–Y", "X to Y", "X+", "or more"...). Si alguna aparición no la lleva,
# se clasifica "exacta" (criterio conservador). Es una heurística léxica: revisar a mano.
RE_MONTO = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d{4,}(?:\.\d+)?)(?![\w])")  # la de v1
_MON = r"(?:US\$|[$€£¥₹]|USD|EUR|GBP|SAR|INR|JPY|CNY|CHF|CAD|AUD|MXN|BRL|RUB|ILS|BTC)"
_NUMF = r"(?<![\w.,])(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+\.\d+|\d{4,6}(?![\d/:.-]))"   # con forma de monto; no cuentas de 9 dígitos
_NUMR = r"(?<![\w.,])(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+\.\d+|\d{4,6})"   # ídem, como primer extremo de un rango
_CALIF = r"(?:(?:over|about|around|approximately|roughly|nearly|almost|under|below|above)\s+)?"
_PISTA_ANTES = re.compile(
    r"(?:\bapprox(?:imately|\.)?|\babout|\baround|\broughly|\bnearly|\balmost|\bcirca|\bsome"
    r"|\bclose to|\bup to|\bat least|\bat most|\bmore than|\bless than|\bfewer than|\bover|\bunder"
    r"|\babove|\bbelow|\bexceed(?:s|ed|ing)?|\bin excess of|\bupwards of|\bsub-?|\bbetween"
    r"|~|≈|>|<|≥|≤)\s*$", re.I)
_RANGO_ANTES = re.compile(
    rf"(?:{_NUMR}\s*(?:{_MON}\s*)?(?:[–—-]|\bto)\s*{_CALIF}"
    rf"|\bbetween\s+(?:{_MON}\s*)?{_NUMR}\s*(?:{_MON}\s*)?and\s*)$", re.I)
_RANGO_DESPUES = re.compile(
    rf"^[\s*]*(?:{_MON}\s*)?(?:[–—-]|to\b)\s*{_CALIF}(?:{_MON}\s*)?{_NUMF}(?![\w])", re.I)
_PISTA_DESPUES = re.compile(r"^[\s*]*(?:\+|plus\b|or more\b|or so\b|or less\b|or higher\b|or above\b)", re.I)
_COLA = re.compile(rf"(?:\s|\*|_|\(|\[|{_MON})+$", re.I)


def es_aproximacion(sar, ini, fin):
    antes = _COLA.sub("", sar[max(0, ini - 70):ini])
    despues = sar[fin:fin + 45]
    return bool(_PISTA_ANTES.search(antes) or _RANGO_ANTES.search(antes)
                or _RANGO_DESPUES.search(despues) or _PISTA_DESPUES.search(despues))


def contexto(sar, ini, fin, antes=70, despues=50):
    a, b = max(0, ini - antes), min(len(sar), fin + despues)
    return ("…" if a > 0 else "") + " ".join(sar[a:b].split()) + ("…" if b < len(sar) else "")


def clasificar_monto(sar, monto):
    ocurr = [(x.start(1), x.end(1)) for x in RE_MONTO.finditer(sar) if x.group(1) == monto]
    if not ocurr:
        return "exacta", ""
    aprox = [es_aproximacion(sar, a, b) for a, b in ocurr]
    a, b = ocurr[aprox.index(False)] if False in aprox else ocurr[0]
    return ("aproximacion_o_rango" if all(aprox) else "exacta"), contexto(sar, a, b)


def contexto_de(sar, patron):
    m = re.search(patron, sar)
    return contexto(sar, m.start(), m.end()) if m else ""


# ========================================================================================
# Re-puntuación
# ========================================================================================
def analizar(rec, ev, archivo_ev, ident):
    sar = rec["sar"]
    r1 = verificar_factualidad_v1(sar, ev)
    r2 = verificar_factualidad_v2(sar, ev)
    txs = {str(ev["transaccion_focal"]["tx_id"])} | {str(v["tx_id"]) for v in ev["vecindario_relevante"]}
    ids_mal = sorted(set(r1["cuentas_o_bancos_sin_soporte"]) & txs)
    # v2 solo quita de las "cuentas" los IDs de transacción de la evidencia:
    assert r1["alucinaciones_detectadas"] - r2["alucinaciones_detectadas"] == len(ids_mal), ident
    fam, cond = familia(rec.get("modelo", "")), rec.get("condicion", "")
    base = {"id": ident, "caso": rec.get("caso", ""), "grupo": etiqueta(fam, cond)}
    marcas, n_aprox = [], 0
    for c in r2["citas_invalidas"]:
        marcas.append({**base, "tipo": "cita_invalida", "valor": c, "clase": "",
                       "contexto": contexto_de(sar, rf"\[tx[_ ]?{re.escape(c)}\]")})
    for m in r2["montos_sin_soporte"]:
        clase, ctx = clasificar_monto(sar, m)
        n_aprox += clase == "aproximacion_o_rango"
        marcas.append({**base, "tipo": "monto", "valor": m, "clase": clase, "contexto": ctx})
    for c in r2["cuentas_o_bancos_sin_soporte"]:
        marcas.append({**base, "tipo": "cuenta_o_banco", "valor": c,
                       "clase": "solo_digitos" if c.isdigit() else "alfanumerico",
                       "contexto": contexto_de(sar, rf"\b{re.escape(c)}\b")})
    guardada = rec.get("verificacion")
    if isinstance(guardada, dict) and "alucinaciones_detectadas" in guardada:
        v1_guardado = guardada["alucinaciones_detectadas"]
        coincide = ("sí" if guardada == r1 else
                    "solo_total" if v1_guardado == r1["alucinaciones_detectadas"] else "no")
    else:
        v1_guardado, coincide = "", ""
    fila = {
        "id": ident, "caso": rec.get("caso", ""), "modelo": rec.get("modelo", ""), "condicion": cond,
        "grupo": etiqueta(fam, cond), "familia": fam, "evidencia": archivo_ev,
        "v1_marcas": r1["alucinaciones_detectadas"], "v2_marcas": r2["alucinaciones_detectadas"],
        "v1_limpio": int(r1["alucinaciones_detectadas"] == 0), "v2_limpio": int(r2["alucinaciones_detectadas"] == 0),
        "ids_reales_mal_marcados": len(ids_mal), "ids_reales_mal_marcados_lista": ";".join(ids_mal),
        "v2_citas_invalidas": len(r2["citas_invalidas"]),
        "v2_montos": len(r2["montos_sin_soporte"]), "v2_montos_lista": ";".join(r2["montos_sin_soporte"]),
        "v2_montos_aprox_o_rango": n_aprox, "v2_montos_exactos": len(r2["montos_sin_soporte"]) - n_aprox,
        "v2_cuentas_o_bancos": len(r2["cuentas_o_bancos_sin_soporte"]),
        "v2_cuentas_o_bancos_lista": ";".join(r2["cuentas_o_bancos_sin_soporte"]),
        "citas_totales": r1["citas_totales"], "citas_validas": r1["citas_validas"],
        "v1_guardado": v1_guardado, "v1_coincide_con_guardado": coincide,
    }
    return fila, marcas


def agregar(filas):
    grupos = {}
    for f in filas:
        grupos.setdefault((f["familia"], f["condicion"]), []).append(f)
    claves = [k for k in ORDEN if k in grupos] + sorted(k for k in grupos if k not in ORDEN)
    tabla = []
    for fam, cond in claves:
        g = grupos[(fam, cond)]
        n = len(g)
        s = lambda campo: sum(f[campo] for f in g)
        citas = s("citas_totales")
        con_guardado = [f for f in g if f["v1_coincide_con_guardado"]]
        tabla.append({
            "condicion": etiqueta(fam, cond),
            "modelo": ", ".join(sorted({str(f["modelo"]) for f in g})),
            "condicion_codigo": cond,
            "n": n,
            "v1_por_reporte": round(s("v1_marcas") / n, 2),
            "ids_reales_mal_marcados_por_reporte": round(s("ids_reales_mal_marcados") / n, 2),
            "v2_por_reporte": round(s("v2_marcas") / n, 2),
            "pct_limpios_v1": round(100 * s("v1_limpio") / n),
            "pct_limpios_v2": round(100 * s("v2_limpio") / n),
            "montos_marcados_v2": s("v2_montos"),
            "de_ellos_aproximaciones_o_rangos": s("v2_montos_aprox_o_rango"),
            "montos_exactos_v2": s("v2_montos_exactos"),
            "citas_invalidas_v2": s("v2_citas_invalidas"),
            "cuentas_o_bancos_v2": s("v2_cuentas_o_bancos"),
            "citas_por_reporte": round(citas / n, 1),
            "citas_validas_pct": round(100 * s("citas_validas") / citas, 1) if citas else None,
            "v1_total": s("v1_marcas"),
            "ids_reales_mal_marcados_total": s("ids_reales_mal_marcados"),
            "v2_total": s("v2_marcas"),
            "limpios_v1": s("v1_limpio"),
            "limpios_v2": s("v2_limpio"),
            "v1_coincide_con_guardado": (f"{sum(f['v1_coincide_con_guardado'] == 'sí' for f in con_guardado)}"
                                         f"/{len(con_guardado)}") if con_guardado else None,
        })
    return tabla


def escribir_csv(ruta, filas, campos):
    with open(ruta, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=campos, extrasaction="ignore")
        w.writeheader()
        for f in filas:
            w.writerow({k: ("" if f.get(k) is None else f.get(k)) for k in campos})


def num(x):
    return "—" if x is None else f"{x}".replace(".", ",")


def imprimir_tabla(tabla):
    print("| Condición | n | v1 / reporte | IDs reales mal marcados / reporte | v2 / reporte "
          "| % limpios v1 → v2 | Marcas v2: citas inv. / montos / cuentas | Montos v2 aprox.-rango / exactos "
          "| Citas / reporte (% válidas) |")
    print("|---|---|---|---|---|---|---|---|---|")
    for t in tabla:
        print(f"| {t['condicion']} | {t['n']} | {num(t['v1_por_reporte'])} | {num(t['ids_reales_mal_marcados_por_reporte'])} "
              f"| {num(t['v2_por_reporte'])} | {t['pct_limpios_v1']} % → {t['pct_limpios_v2']} % "
              f"| {t['citas_invalidas_v2']} / {t['montos_marcados_v2']} / {t['cuentas_o_bancos_v2']} "
              f"| {t['de_ellos_aproximaciones_o_rangos']} / {t['montos_exactos_v2']} "
              f"| {num(t['citas_por_reporte'])} ({num(t['citas_validas_pct'])}) |")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="Re-puntúa el corpus H3 con el verificador v1 (original) y v2 (corregido).")
    ap.add_argument("--corpus", required=True, help="h3_corpus_sars.jsonl (o .json con una lista)")
    ap.add_argument("--evidencias", required=True, help="carpeta con evidencia_tx_*.json")
    ap.add_argument("--salida", default=".", help="carpeta de salida (por defecto, la actual)")
    ap.add_argument("--prefijo", default="rescore_h3", help="prefijo de los archivos de salida")
    ap.add_argument("--codigo-original", default=None,
                    help="generar_sar.py original, para comprobar la copia literal de v1 "
                         "(por defecto, <evidencias>/../generar_sar.py si existe)")
    a = ap.parse_args()

    if not comprobar_v2_una_linea():
        sys.exit("ERROR: v2 no difiere de v1 en exactamente una línea; revisar el script.")
    ruta_orig = a.codigo_original or str(Path(a.evidencias).parent / "generar_sar.py")
    literal = comprobar_copia_literal(ruta_orig)
    if literal is False:
        print(f"AVISO: v1 NO es idéntica a verificar_factualidad de {ruta_orig}.", file=sys.stderr)

    registros = cargar_corpus(a.corpus)
    idx, n_ev = cargar_evidencias(a.evidencias)
    if not n_ev:
        sys.exit(f"ERROR: no hay evidencia_tx_*.json en {a.evidencias}")
    filas, marcas, no_ok, sin_ev = [], [], [], []
    for i, rec in enumerate(registros, 1):
        ident = str(rec.get("sar_id") or rec.get("id") or f"L{i:03d}")
        if not rec.get("ok", True) or not rec.get("sar"):
            no_ok.append(ident)
            continue
        ev, archivo = buscar_evidencia(idx, rec.get("caso", ""))
        if ev is None:
            sin_ev.append(f"{ident}:{rec.get('caso', '')}")
            continue
        fila, ms = analizar(rec, ev, archivo, ident)
        filas.append(fila)
        marcas.extend(ms)
    if not filas:
        sys.exit("ERROR: ninguna narrativa evaluable (revisar --corpus y --evidencias).")
    tabla = agregar(filas)

    datos_corpus = Path(a.corpus).read_bytes()
    sha = hashlib.sha256(datos_corpus).hexdigest()
    meta = {
        "script": "rescore_h3_v2.py",
        "fecha_ejecucion": datetime.datetime.now().isoformat(timespec="seconds"),
        "corpus": a.corpus, "corpus_bytes": len(datos_corpus), "corpus_sha256": sha,
        "corpus_es_el_publicado": sha == SHA256_CORPUS_PUBLICADO,
        "evidencias": a.evidencias, "archivos_de_evidencia": n_ev,
        "registros_leidos": len(registros), "narrativas_evaluadas": len(filas),
        "registros_no_ok_o_sin_texto": no_ok, "registros_sin_evidencia": sin_ev,
        "v1": "verificar_factualidad, copia literal de codigo/generar_sar.py",
        "codigo_original_comparado": ruta_orig if literal is not None else None,
        "v1_identica_al_original": literal,
        "v2": "v1 con: " + LINEA_V2,
        "v2_difiere_de_v1_en_una_sola_linea": True,
        "definiciones": {
            "marcas": "alucinaciones_detectadas del verificador = citas inválidas + montos sin soporte + cuentas o bancos sin soporte",
            "limpio": "narrativa con 0 marcas",
            "ids_reales_mal_marcados": "tokens que v1 contó como cuenta o banco sin soporte y que son tx_id de la evidencia del caso (= v1 - v2)",
            "clasificacion_montos": "heurística léxica: aproximacion_o_rango si todas las apariciones del monto llevan pista de aproximación o rango; si no, exacta",
            "citas_validas_pct": "100 × suma de citas válidas / suma de citas del grupo",
            "v1_coincide_con_guardado": "narrativas cuyo v1 recalculado es idéntico al campo `verificacion` guardado / narrativas con ese campo",
        },
    }
    salida = Path(a.salida)
    salida.mkdir(parents=True, exist_ok=True)
    base = salida / a.prefijo
    escribir_csv(f"{base}_por_condicion.csv", tabla, list(tabla[0].keys()))
    campos_fila = [k for k in filas[0].keys() if k != "familia"]
    escribir_csv(f"{base}_por_narrativa.csv", filas, campos_fila)
    escribir_csv(f"{base}_marcas_v2.csv", marcas, ["id", "caso", "grupo", "tipo", "valor", "clase", "contexto"])
    with open(f"{base}.json", "w", encoding="utf-8") as fh:
        json.dump({"meta": meta, "filas": tabla,
                   "por_narrativa": [{k: v for k, v in f.items() if k != "familia"} for f in filas],
                   "marcas_v2": marcas}, fh, ensure_ascii=False, indent=1)

    print(f"Corpus: {a.corpus} · sha256 {sha[:12]}… · {'es' if meta['corpus_es_el_publicado'] else 'NO es'} el corpus publicado")
    print(f"Narrativas evaluadas: {len(filas)} de {len(registros)} registros "
          f"(no ok o sin texto: {len(no_ok)}; sin evidencia: {len(sin_ev)})")
    print(f"v1 idéntica al original ({ruta_orig}): {literal} · v2 difiere en una sola línea: True")
    print()
    imprimir_tabla(tabla)
    print()
    print(f"Salidas: {base}_por_condicion.csv · {base}_por_narrativa.csv · {base}_marcas_v2.csv · {base}.json")


if __name__ == "__main__":
    main()
