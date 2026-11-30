"""Transcriptome arm vs proteome arm: the same comparisons (cohort x disease) computed once from gene expression and once
from protein abundance of the same cohort. Usage: python -m gembench.armcompare <results dir of transcriptome arm>
<results dir of proteome arm> <output dir>"""
from __future__ import print_function
import os, sys
import numpy as np
import pandas as pd


def main(t_dir, p_dir, out):
    os.makedirs(out, exist_ok=True)
    rows = []
    ct = pd.read_csv(os.path.join(t_dir, "tables", "B1_concordance.csv"))
    cp = pd.read_csv(os.path.join(p_dir, "tables", "B1_concordance.csv"))
    cp["base"] = cp["cohort"].str.replace(r"_prot$", "", regex=True)
    for (base, model, method), g in cp[cp.variant == "primary"].groupby(["base", "model", "method"]):
        t = ct[(ct.cohort == base) & (ct.model == model) & (ct.method == method) & (ct.variant == "primary")]
        if not len(t):
            continue
        r = {"comparison": base, "model": model, "method": method}
        for k in ("n", "rho_signed", "p_signed", "rho_abs", "p_abs"):
            r["transcriptome_" + k] = t.iloc[0][k]
            r["proteome_" + k] = g.iloc[0][k]
        rows.append(r)
    pd.DataFrame(rows).to_csv(os.path.join(out, "A1_transcriptome_vs_proteome_concordance.csv"), index=False)
    cs = []
    for arm, d in (("transcriptome", t_dir), ("proteome", p_dir)):
        f = os.path.join(d, "tables", "P3_ceiling_summary.csv")
        if os.path.isfile(f):
            x = pd.read_csv(f)
            x.insert(0, "arm", arm)
            x["comparison"] = x["cohort"].str.replace(r"_prot$", "", regex=True)
            cs.append(x)
        f = os.path.join(d, "tables", "P1_individual_level_summary.csv")
    if cs:
        pd.concat(cs).to_csv(os.path.join(out, "A2_ceilings_by_arm.csv"), index=False)
    print("arm comparison written to", out)


if __name__ == "__main__":
    main(*sys.argv[1:4])
