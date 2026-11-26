"""Survival analysis of heart failure patients: Kaplan-Meier, log-rank test, Cox model (all from scratch).
Data: UCI Heart Failure Clinical Records. `time` = follow-up days, DEATH_EVENT = died during follow-up."""
import numpy as np, pandas as pd, matplotlib
from scipy.stats import chi2, norm
matplotlib.use("Agg")
import matplotlib.pyplot as plt

df = pd.read_csv("data/heart_failure_clinical_records_dataset.csv")
T, E = df.time.values.astype(float), df.DEATH_EVENT.values.astype(int)
print("patients", len(df), "deaths", E.sum(), "median follow-up days", np.median(T))

def km(T, E):
    ts = np.unique(T[E == 1]); S = 1.0; out = [(0, 1.0, 1.0, 1.0)]; var = 0.0
    for t in ts:
        n = (T >= t).sum(); d = ((T == t) & (E == 1)).sum()
        S *= 1 - d / n
        if n > d: var += d / (n * (n - d))
        se = S * np.sqrt(var)
        out.append((t, S, max(S - 1.96 * se, 0), min(S + 1.96 * se, 1)))
    return pd.DataFrame(out, columns=["t", "S", "lo", "hi"])

def surv_at(k, t): return k[k.t <= t].S.iloc[-1]

def logrank(T, E, g):
    ts = np.unique(T[E == 1]); O = Ex = V = 0.0
    for t in ts:
        r = T >= t; n = r.sum(); n1 = (r & g).sum(); d = ((T == t) & (E == 1)).sum(); d1 = ((T == t) & (E == 1) & g).sum()
        O += d1; Ex += d * n1 / n
        if n > 1: V += d * (n1 / n) * (1 - n1 / n) * (n - d) / (n - 1)
    stat = (O - Ex) ** 2 / V; return O, Ex, stat, chi2.sf(stat, 1)

# ---- Kaplan-Meier by ejection fraction group and by serum creatinine group ----
rows = []; groups = {
    "Ejection fraction": (df.ejection_fraction < 30, "EF below 30%", "EF 30% or more"),
    "Serum creatinine": (df.serum_creatinine > 1.5, "Creatinine above 1.5", "Creatinine 1.5 or below"),
    "Age": (df.age >= 65, "Age 65 or older", "Younger than 65"),
    "Anaemia": (df.anaemia == 1, "Anaemia", "No anaemia"),
    "Diabetes": (df.diabetes == 1, "Diabetes", "No diabetes"),
}
fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True)
for ax, key in zip(axes, ["Ejection fraction", "Serum creatinine", "Age"]):
    g, a, b = groups[key]; g = g.values
    for m, lab, c in [(g, a, "#c0504d"), (~g, b, "#4f81bd")]:
        k = km(T[m], E[m]); ax.step(k.t, k.S, where="post", label=f"{lab} (n={m.sum()})", color=c)
        ax.fill_between(k.t, k.lo, k.hi, step="post", alpha=0.15, color=c)
    ax.set_title(key); ax.set_xlabel("Days of follow-up"); ax.legend(frameon=False, fontsize=8, loc="lower left")
axes[0].set_ylabel("Survival probability"); fig.tight_layout(); fig.savefig("figures/km_curves.png", dpi=150)
for key, (g, a, b) in groups.items():
    g = g.values; O, Ex, st, p = logrank(T, E, g)
    rows.append({"split": key, "group_a": a, "n_a": int(g.sum()), "deaths_a": int(E[g].sum()),
                 "group_b": b, "n_b": int((~g).sum()), "deaths_b": int(E[~g].sum()),
                 "surv_at_100d_a": round(surv_at(km(T[g], E[g]), 100), 3), "surv_at_100d_b": round(surv_at(km(T[~g], E[~g]), 100), 3),
                 "logrank_chi2": round(st, 2), "p_value": float(f"{p:.2g}")})
lr = pd.DataFrame(rows); lr.to_csv("data/logrank_tests.csv", index=False); print(lr.to_string())

# ---- Cox proportional hazards (Breslow ties), Newton-Raphson ----
feats = ["age", "anaemia", "creatinine_phosphokinase", "diabetes", "ejection_fraction", "high_blood_pressure", "platelets", "serum_creatinine", "serum_sodium", "sex", "smoking"]
X = df[feats].values.astype(float); mu, sd = X.mean(0), X.std(0); Z = (X - mu) / sd

def cox_fit(Z, T, E):
    b = np.zeros(Z.shape[1]); order = np.argsort(-T); Zs, Ts, Es = Z[order], T[order], E[order]
    def ll_grad_hess(b):
        eta = Zs @ b; w = np.exp(eta); S0 = np.cumsum(w); S1 = np.cumsum(w[:, None] * Zs, 0)
        S2 = np.cumsum(w[:, None, None] * (Zs[:, :, None] * Zs[:, None, :]), 0)
        # Breslow: use risk set at the last row sharing the same time (sorted descending, so take cumulative up to last index with T >= t)
        idx = np.searchsorted(-Ts, -Ts, side="right") - 1
        S0, S1, S2 = S0[idx], S1[idx], S2[idx]
        ll = np.sum(Es * (eta - np.log(S0)))
        g = ((Zs - S1 / S0[:, None]) * Es[:, None]).sum(0)
        H = -np.sum(Es[:, None, None] * (S2 / S0[:, None, None] - (S1 / S0[:, None])[:, :, None] * (S1 / S0[:, None])[:, None, :]), 0)
        return ll, g, H
    for _ in range(30):
        ll, g, H = ll_grad_hess(b); step = np.linalg.solve(-H, g); b = b + step
        if np.abs(step).max() < 1e-9: break
    ll, g, H = ll_grad_hess(b); return b, np.linalg.inv(-H), ll

b, cov, ll = cox_fit(Z, T, E); se = np.sqrt(np.diag(cov))
cox = pd.DataFrame({"feature": feats, "hazard_ratio_per_sd": np.exp(b).round(2),
                    "ci_low": np.exp(b - 1.96 * se).round(2), "ci_high": np.exp(b + 1.96 * se).round(2),
                    "p_value": (2 * norm.sf(np.abs(b / se))).round(4)}).sort_values("hazard_ratio_per_sd", ascending=False)
cox.to_csv("data/cox_model.csv", index=False); print(cox.to_string())

def cindex(risk, T, E):
    conc = tie = tot = 0
    for i in range(len(T)):
        if E[i] == 0: continue
        m = T > T[i]; tot += m.sum(); conc += (risk[m] < risk[i]).sum(); tie += (risk[m] == risk[i]).sum()
    return (conc + 0.5 * tie) / tot
ci_all = cindex(Z @ b, T, E); print("Cox C-index (training data):", round(ci_all, 3))

# 5-fold CV concordance, repeated
cis = []
for r in range(5):
    rs = np.random.default_rng(r); perm = rs.permutation(len(T)); fold = np.zeros(len(T), int); fold[perm] = np.arange(len(T)) % 5
    risk = np.zeros(len(T))
    for f in range(5):
        tr, te = fold != f, fold == f
        bf, _, _ = cox_fit(Z[tr], T[tr], E[tr]); risk[te] = Z[te] @ bf
    cis.append(cindex(risk, T, E))
print("Cox C-index, 5-fold CV x5:", round(np.mean(cis), 3), "+/-", round(np.std(cis), 3))
pd.DataFrame([{"c_index_training": round(ci_all, 3), "c_index_cv_mean": round(np.mean(cis), 3), "c_index_cv_sd": round(np.std(cis), 3)}]).to_csv("data/concordance.csv", index=False)

# forest plot
c = cox.iloc[::-1]; fig, ax = plt.subplots(figsize=(6.5, 4.8))
ax.errorbar(c.hazard_ratio_per_sd, range(len(c)), xerr=[c.hazard_ratio_per_sd - c.ci_low, c.ci_high - c.hazard_ratio_per_sd], fmt="o", color="#333")
ax.axvline(1, color="grey", ls="--"); ax.set_yticks(range(len(c))); ax.set_yticklabels(c.feature); ax.set_xscale("log")
ax.set_xlabel("Hazard ratio per 1 SD (95% CI)"); ax.set_title("Cox model, 299 patients, 96 deaths"); fig.tight_layout(); fig.savefig("figures/cox_forest.png", dpi=150)

# crude proportional-hazards check: log-rank style split of EF effect early vs late
for lab, mask in [("first 100 days", T <= 100), ("after 100 days", T > 100)]:
    Tm = np.minimum(T, 100) if lab.startswith("first") else T
    Em = np.where((T > 100) & (lab.startswith("first")), 0, E)
    sub = df.ejection_fraction.values < 30
    if lab.startswith("after"):
        keep = T > 100; O, Ex, st, p = logrank(T[keep] - 100, E[keep], sub[keep])
    else:
        O, Ex, st, p = logrank(Tm, Em, sub)
    print("EF<30 log-rank,", lab, "chi2", round(st, 2), "p", f"{p:.3g}", "obs/exp", round(O, 1), round(Ex, 1))
