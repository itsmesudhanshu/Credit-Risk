import numpy as np
import pandas as pd

def fit_woe(df,col,target ="TARGET", bins=10, eps=0.5):
    x,y =df[col], df[target]

    if pd.api.types.is_numeric_dtype(x) and x.nunique()> bins:
        kind ="numeric"
        _, edges = pd.qcut(x, q=bins, retbins=True, duplicate="drop")
        edges[0], edges[-1]= -np.inf, np.inf
        codes =pd.cut(x, bins=edges, labels =False)
        keys =codes.map(lambda c: f"{int(c):02d}" if pd.notna(c) else "Missing")
    else:
        kind, edges ="categorical", None 
        keys =x.astype(str).where(x.notna(), "Missing")

    stats = pd.DataFrame({"key":keys, "bad": y}).groupby("key")["bad"].agg(["size","sum"])
    bad = stats["sum"]
    good =stats["size"]- bad
    woe = np.log(((good+eps)/good.sum())/((bad+eps)/bad.sum()))
    return {"kind": kind, "edges": edges, "woe": woe.to_dict()}   

def apply_woe(df, col, m):
    x = df[col]
    if m["kind"] == "numeric":
        x = pd.to_numeric(x, errors="coerce")
        codes = pd.cut(x, bins=m["edges"], labels=False)
        keys = codes.map(lambda c: f"{int(c):02d}" if pd.notna(c) else "Missing")
    else:
        keys = x.astype(str).where(x.notna(), "Missing")
    return keys.map(m["woe"]).fillna(0.0)    