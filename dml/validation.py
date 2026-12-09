"""
dml/validation.py
-----------------
What can be checked about the proxies without field records (R3.1, R2.3):

    * irrigation proxy against the independent ESA WorldCereal 2021 active
      irrigation layer (a separately trained classifier with its own
      reference data): rank correlation and AUC, by season
    * cover-crop proxy: agreement between the optical definition and the
      radar-only definition (Cohen's kappa), i.e. whether two sensors with
      unrelated error sources classify the same cells
    * sowing onset: distribution and censoring by season, for comparison
      with the regional sowing calendar
    * fertilisation proxy: the fitted CCCI envelope and clipping share
    * pairwise correlations of the treatment proxies

None of these validates a proxy as a record of management; they show
whether the proxies behave as the practices they are named after would.
"""

import numpy as np
import pandas as pd


def _auc(score, label):
    score = np.asarray(score, float)
    label = np.asarray(label, bool)
    ok = np.isfinite(score)
    score, label = score[ok], label[ok]
    n1, n0 = int(label.sum()), int((~label).sum())
    if n1 == 0 or n0 == 0:
        return np.nan
    ranks = pd.Series(score).rank().values
    return float((ranks[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def _kappa(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok] > 0.5, b[ok] > 0.5
    if len(a) == 0:
        return np.nan, np.nan
    po = float(np.mean(a == b))
    pe = float(np.mean(a) * np.mean(b) + np.mean(~a) * np.mean(~b))
    return (po - pe) / (1 - pe) if pe < 1 else np.nan, po


def proxy_validation(data, proxy_spec=None):
    from dml import proxies as P
    df = data.df_raw
    season = data.meta["season_year"]
    rows = []
    if "wc_irrigation" in df and "irrigation_proxy" in data.T:
        for s in sorted(season.unique()):
            m = (season == s).values
            x = data.T["irrigation_proxy"].values[m]
            ref = df["wc_irrigation"].values[m]
            rho = pd.Series(x).corr(pd.Series(ref), method="spearman")
            rows.append({"check": "irrigation vs WorldCereal 2021 active irrigation",
                         "season": int(s), "statistic": "Spearman rho", "value": rho,
                         "n": int(m.sum())})
            rows.append({"check": "irrigation vs WorldCereal 2021 active irrigation",
                         "season": int(s), "statistic": "AUC (reference fraction >= 0.5)",
                         "value": _auc(x, ref >= 0.5), "n": int(m.sum()),
                         "n_reference_irrigated": int(np.nansum(ref >= 0.5))})
    if "wc_irrigation" in df and data.spec == "v2":
        spec0 = proxy_spec or P.ProxySpec()
        ref = df["wc_irrigation"].values
        cands = {"summer NDVI": df["ndvi_summer"].values,
                 "radar VH-VV summer": df["vhvv_summer"].values}
        for k in (2, 3):
            cands[f"radar wetting share {k} dB"] = P.irrigation_frequency(
                df, P.ProxySpec(**{**spec0.as_dict(), "wet_db": k})).values
        for name, x in cands.items():
            rows.append({"check": f"irrigation candidate vs WorldCereal: {name}",
                         "season": "all", "statistic": "AUC (reference fraction >= 0.5)",
                         "value": _auc(x, ref >= 0.5), "n": int(len(ref)),
                         "spearman": pd.Series(x).corr(pd.Series(ref), method="spearman")})
    if {"ndvi_summer", "vhvv_summer"} <= set(df.columns) and data.spec == "v2":
        spec = proxy_spec or P.ProxySpec()
        opt = P.cover_crop(df, P.ProxySpec(**{**spec.as_dict(), "cover_mode": "optical"}))
        rad = P.cover_crop(df, P.ProxySpec(**{**spec.as_dict(), "cover_mode": "radar"}))
        k, po = _kappa(opt.values, rad.values)
        rows.append({"check": "cover crop: optical vs radar-only definition",
                     "season": "all", "statistic": "Cohen kappa", "value": k,
                     "n": int(len(df)), "agreement": po,
                     "share_optical": float(np.nanmean(opt)),
                     "share_radar": float(np.nanmean(rad))})
    if "sowing_onset" in data.T:
        for s in sorted(season.unique()):
            x = data.T["sowing_onset"].values[(season == s).values]
            from bands import ONSET_CENSOR_DAY
            rows.append({"check": "sowing onset (days after 1 Oct)", "season": int(s),
                         "statistic": "median [IQR]",
                         "value": float(np.nanmedian(x)),
                         "q25": float(np.nanpercentile(x, 25)),
                         "q75": float(np.nanpercentile(x, 75)),
                         "censored_share": float(np.mean(x >= ONSET_CENSOR_DAY)),
                         "n": int(len(x))})
    env = (data.proxy_info or {}).get("ccci_envelope")
    if env:
        rows.append({"check": "CCCI envelope (NDRE vs NDVI)", "season": "all",
                     "statistic": "share clipped to 0 or 1",
                     "value": env.get("share_clipped"), **{k: v for k, v in env.items()
                                                           if k != "share_clipped"}})
    return pd.DataFrame(rows)


def treatment_correlations(data):
    c = data.T.corr(method="spearman")
    c.index.name = "treatment"
    return c


def outcome_treatment_correlations(data):
    rows = []
    for t in data.T.columns:
        for o in data.Y.columns:
            r = pd.Series(data.T[t].values).corr(pd.Series(data.Y[o].values))
            rows.append({"treatment": t, "outcome": o, "pearson_r_raw": r})
    return pd.DataFrame(rows)
