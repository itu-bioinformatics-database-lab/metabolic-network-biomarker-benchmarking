"""RefMet (Metabolomics Workbench) name standardisation for the measured metabolite names.

Runs once, during setup on a machine with internet access, and writes resources/refmet_cache.json. The pipeline itself
only reads that cache, so compute nodes need no internet access. Two public REST calls per name:
  /rest/refmet/match/<measured name>/name/   -> the RefMet standard name (or "-" if RefMet cannot standardise it)
  /rest/refmet/name/<RefMet name>/all/       -> identifiers of that RefMet entry (PubChem CID, InChIKey, ...)
Every response is stored verbatim; nothing is edited by hand."""
from __future__ import print_function
import os, sys, json, time, glob, argparse
from concurrent.futures import ThreadPoolExecutor
try:
    from urllib.request import urlopen, Request
    from urllib.parse import quote
except ImportError:                                   # pragma: no cover
    from urllib2 import urlopen, Request
    from urllib import quote

BASE = "https://www.metabolomicsworkbench.org/rest/refmet/"
ID_FIELDS = ("pubchem_cid", "inchi_key", "hmdb_id", "kegg_id", "chebi_id", "lm_id")


def _get(url, tries=4):
    for k in range(tries):
        try:
            r = urlopen(Request(url, headers={"User-Agent": "gembench"}), timeout=60)
            txt = r.read().decode("utf-8", "replace").strip()
            if not txt or txt in ("[]", "{}"):
                return {}
            d = json.loads(txt)
            if isinstance(d, list):
                d = d[0] if d else {}
            if isinstance(d, dict) and d and all(isinstance(v, dict) for v in d.values()):
                d = list(d.values())[0]
            return d if isinstance(d, dict) else {}
        except Exception as e:                         # network hiccup or rate limit: back off and retry
            err = e
            time.sleep(2.0 * (k + 1))
    raise RuntimeError("%s: %s" % (url, err))


def _safe(name):
    return quote(name.replace("/", " "), safe="")


def lookup(name):
    out = {"query": name}
    try:
        m = _get(BASE + "match/%s/name/" % _safe(name))
        rn = str(m.get("refmet_name", "") or "").strip()
        out["match_response"] = m
        if not rn or rn == "-":
            out["status"] = "no RefMet match"
            return out
        out["refmet_name"] = rn
        a = _get(BASE + "name/%s/all/" % _safe(rn))
        out["entry_response"] = a
        for k in ID_FIELDS:
            v = a.get(k, m.get(k, ""))
            if v not in (None, "", "-"):
                out[k] = str(v).strip()
        out["status"] = "ok"
    except Exception as e:
        out["status"] = "error: %s" % e
    return out


def measured_names(datasets):
    names = set()
    for f in glob.glob(os.path.join(datasets, "**", "metabData_*.csv"), recursive=True):
        with open(f, "r", encoding="utf-8-sig") as fh:
            header = fh.readline()
        import csv
        cols = next(csv.reader([header]))
        names |= set(c.strip() for c in cols[1:] if c.strip())
    return sorted(names)


def build_cache(datasets, cache, threads=4):
    old = {}
    if os.path.isfile(cache):
        with open(cache, "r", encoding="utf-8") as fh:
            old = json.load(fh)
    names = measured_names(datasets)
    todo = [n for n in names if n not in old or str(old[n].get("status", "")).startswith("error")]
    print("RefMet: %d measured names, %d already cached, %d to query" % (len(names), len(names) - len(todo), len(todo)))
    done = 0
    with ThreadPoolExecutor(max_workers=threads) as ex:
        for r in ex.map(lookup, todo):
            old[r["query"]] = r
            done += 1
            if done % 200 == 0:
                print("  %d/%d" % (done, len(todo)))
                with open(cache + ".tmp", "w", encoding="utf-8") as fh:
                    json.dump(old, fh)
                os.replace(cache + ".tmp", cache)
    with open(cache + ".tmp", "w", encoding="utf-8") as fh:
        json.dump(old, fh, indent=0, sort_keys=True)
    os.replace(cache + ".tmp", cache)
    st = {}
    for n in names:
        s = old[n].get("status", "?")
        s = "error" if s.startswith("error") else s
        st[s] = st.get(s, 0) + 1
    print("RefMet cache written: %s  %s" % (cache, st))
    return st


def load_cache(path):
    if path and os.path.isfile(path):
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    return {}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    st = build_cache(a.datasets, a.cache, a.threads)
    sys.exit(0 if st.get("error", 0) == 0 else 3)
