
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# ============================================================
# 1. CONFIG
# ============================================================

DATA_URL = (
    "https://raw.githubusercontent.com/"
    "AdityaDabrase/ab-testing-email-marketing/"
    "main/data/raw/hillstrom.csv"
)

FIG_DIR = Path("figures")
RESULT_DIR = Path("results")
FIG_DIR.mkdir(exist_ok=True)
RESULT_DIR.mkdir(exist_ok=True)

N_SIM = 100_000
SEED = 42
rng = np.random.default_rng(SEED)

GROUPS = ["Men", "Women", "Both"]
TREATMENTS = ["Men", "Women", "No Email"]

STRATEGIES = {
    "Men-only": {"Men": "Men", "Women": "Men", "Both": "Men"},
    "Women-only": {"Men": "Women", "Women": "Women", "Both": "Women"},
    "Preference-based": {"Men": "Men", "Women": "Women", "Both": "Men"},
    "No Email": {"Men": "No Email", "Women": "No Email", "Both": "No Email"},
}

COLORS = {
    "Men-only": "royalblue",
    "Women-only": "crimson",
    "Preference-based": "mediumpurple",
    "No Email": "gray",
}

BASELINE = "No Email"
EMAIL_STRATEGIES = [s for s in STRATEGIES if s != BASELINE]

# ============================================================
# 2. DATA
# ============================================================

df = pd.read_csv(DATA_URL)

df["Group"] = np.select(
    [
        (df["mens"] == 1) & (df["womens"] == 0),
        (df["mens"] == 0) & (df["womens"] == 1),
        (df["mens"] == 1) & (df["womens"] == 1),
    ],
    ["Men", "Women", "Both"],
    default="Unknown",
)

df["Treatment"] = df["segment"].map({
    "Mens E-Mail": "Men",
    "Womens E-Mail": "Women",
    "No E-Mail": "No Email",
})

if df["Group"].eq("Unknown").any() or df["Treatment"].isna().any():
    raise ValueError("Unexpected group or treatment in dataset.")

group_weights = df["Group"].value_counts().reindex(GROUPS) / len(df)

cell_summary = (
    df.groupby(["Group", "Treatment"])["spend"]
    .agg(n="size", mean_spend="mean", total_spend="sum")
    .reset_index()
)
cell_summary.to_csv(RESULT_DIR / "RQ2_cell_summary.csv", index=False)

# ============================================================
# 3. BAYESIAN BOOTSTRAP
# ============================================================

def bb_mean(values, n_sim=N_SIM, batch=2000):
    """
    Bayesian Bootstrap posterior of mean spending.

    Dirichlet weights are generated using Gamma draws.
    Zero observations are grouped into Gamma(n_zero, 1),
    which is exactly equivalent to individual zero weights.
    """
    values = np.asarray(values, dtype=float)
    positive = values[values > 0]
    n_zero = len(values) - len(positive)

    if len(positive) == 0:
        return np.zeros(n_sim)

    out = np.empty(n_sim)

    for start in range(0, n_sim, batch):
        size = min(batch, n_sim - start)
        gamma = rng.gamma(1, 1, (size, len(positive)))
        numerator = gamma @ positive
        denominator = gamma.sum(axis=1)

        if n_zero:
            denominator += rng.gamma(n_zero, 1, size)

        out[start:start + size] = numerator / denominator

    return out

cell_draws = {
    (g, t): bb_mean(
        df.loc[
            (df["Group"] == g) & (df["Treatment"] == t),
            "spend",
        ]
    )
    for g in GROUPS
    for t in TREATMENTS
}

# ============================================================
# 4. STRATEGY POSTERIORS
# ============================================================

draws = {
    name: sum(
        group_weights[g] * cell_draws[(g, policy[g])]
        for g in GROUPS
    )
    for name, policy in STRATEGIES.items()
}

names = list(STRATEGIES)
best = np.argmax(np.column_stack([draws[s] for s in names]), axis=1)

def summarize(x):
    return {
        "Mean": np.mean(x),
        "CI_Lower": np.quantile(x, 0.025),
        "CI_Upper": np.quantile(x, 0.975),
    }

# ============================================================
# 5. RQ2: REVENUE VS NO EMAIL
# ============================================================

baseline = draws[BASELINE]

strategy_rows = []
uplift_rows = []
uplifts = {}

for i, name in enumerate(names):
    x = draws[name]
    strategy_rows.append({
        "Strategy": name,
        **summarize(x),
        "P_Beat_No_Email": (
            np.mean(x > baseline) if name != BASELINE else np.nan
        ),
        "P_Be_Best": np.mean(best == i),
    })

    if name != BASELINE:
        delta = x - baseline
        uplifts[name] = delta
        uplift_rows.append({
            "Strategy": name,
            **summarize(delta),
            "P_Positive": np.mean(delta > 0),
        })

strategy_summary = pd.DataFrame(strategy_rows)
uplift_summary = pd.DataFrame(uplift_rows)

strategy_summary.to_csv(
    RESULT_DIR / "RQ2_strategy_summary.csv", index=False
)
uplift_summary.to_csv(
    RESULT_DIR / "RQ2_uplift_vs_no_email.csv", index=False
)

print("\nRQ2: Strategy Revenue")
print(strategy_summary.to_string(index=False))

print("\nRQ2: Revenue Uplift vs No Email")
print(uplift_summary.to_string(index=False))

# ============================================================
# 6. RQ3: INFORMATION VALUE
# ============================================================

# Preference-based relative to a uniform strategy
info_delta = draws["Preference-based"] - draws["Men-only"]

info_summary = pd.DataFrame([{
    "Comparison": "Preference-based - Men-only",
    **summarize(info_delta),
    "P_Positive": np.mean(info_delta > 0),
}])

info_summary.to_csv(
    RESULT_DIR / "RQ3_information_value.csv", index=False
)

confidence = np.linspace(0.50, 0.99, 200)
threshold = np.quantile(info_delta, 1 - confidence)

curve = pd.DataFrame({
    "Confidence": confidence,
    "Revenue_Threshold_USD": threshold,
})
curve.to_csv(
    RESULT_DIR / "RQ3_confidence_curve.csv", index=False
)

print("\nRQ3: Incremental Revenue from Information")
print(info_summary.to_string(index=False))

for q in [0.50, 0.80, 0.90, 0.95, 0.99]:
    c = np.quantile(info_delta, 1 - q)
    print(f"Confidence {q:.0%}: ${c:.4f} per customer")

# ============================================================
# 7. FIGURES
# ============================================================

def savefig(filename):
    plt.tight_layout()
    plt.savefig(FIG_DIR / f"{filename}.pdf", bbox_inches="tight")
    plt.savefig(FIG_DIR / f"{filename}.png", dpi=300, bbox_inches="tight")
    plt.show()
    plt.close()

# Figure 1: Strategy posteriors
plt.figure(figsize=(9, 5))
for name in names:
    plt.hist(draws[name], bins=100, density=True, histtype="step",
             linewidth=2, color=COLORS[name], label=name)
plt.xlabel("Revenue per Customer (USD)")
plt.ylabel("Posterior Density")
plt.title("RQ2: Strategy Revenue Posteriors")
plt.legend()
savefig("RQ2_strategy_posteriors")

# Figure 2: Uplift relative to No Email
plt.figure(figsize=(9, 5))
for name in EMAIL_STRATEGIES:
    plt.hist(uplifts[name], bins=100, density=True, histtype="step",
             linewidth=2, color=COLORS[name], label=name)
plt.axvline(0, color="black", linestyle="--")
plt.xlabel("Revenue Uplift vs No Email (USD/customer)")
plt.ylabel("Posterior Density")
plt.title("RQ2: Revenue Uplift vs No Email")
plt.legend()
savefig("RQ2_uplift_vs_no_email")

# Figure 3: Personalization information value
plt.figure(figsize=(9, 5))
plt.hist(info_delta, bins=100, density=True,
         color=COLORS["Preference-based"], alpha=0.6)
plt.axvline(0, color="black", linestyle="--")
plt.axvline(np.mean(info_delta), color="darkviolet",
            label=f"Mean = ${np.mean(info_delta):.4f}")
plt.xlabel("Preference-based - Men-only (USD/customer)")
plt.ylabel("Posterior Density")
plt.title("RQ3: Incremental Revenue from Information")
plt.legend()
savefig("RQ3_information_value")

# Figure 4: Revenue-confidence curve
plt.figure(figsize=(9, 5))
plt.plot(confidence * 100, threshold,
         color=COLORS["Preference-based"], linewidth=2.5)
plt.axhline(0, color="gray", linestyle="--")
plt.xlabel("Required Posterior Confidence (%)")
plt.ylabel("Revenue Threshold (USD/customer)")
plt.title("RQ3: Revenue-Confidence Curve")
plt.grid(alpha=0.2)
savefig("RQ3_confidence_curve")

# ============================================================
# 8. EXPORT POSTERIOR DRAWS
# ============================================================

posterior_df = pd.DataFrame(draws)
posterior_df["Information_Uplift"] = info_delta

for name in EMAIL_STRATEGIES:
    posterior_df[f"{name}_vs_No_Email"] = uplifts[name]

posterior_df.to_csv(
    RESULT_DIR / "RQ2_RQ3_posterior_draws.csv",
    index=False,
)

# ============================================================
# RQ3: TWO REVENUE-CONFIDENCE CURVES
# ============================================================

delta_campaign = (
    draws["Preference-based"] - draws["No Email"]
)

delta_information = (
    draws["Preference-based"] - draws["Men-only"]
)

confidence = np.linspace(0.50, 0.99, 200)

threshold_campaign = np.quantile(
    delta_campaign, 1 - confidence
)

threshold_information = np.quantile(
    delta_information, 1 - confidence
)

# Export CSV
rq3_curve_df = pd.DataFrame({
    "Posterior_Confidence": confidence,
    "Pref_vs_NoEmail": threshold_campaign,
    "Pref_vs_MenOnly": threshold_information,
})

rq3_curve_df.to_csv(
    RESULT_DIR / "RQ3_two_confidence_curves.csv",
    index=False,
)

# ------------------------------------------------------------
# Figure 1: Preference-Based vs No Email
# ------------------------------------------------------------

fig, ax = plt.subplots(figsize=(9, 5.5))

ax.plot(
    confidence * 100,
    threshold_campaign,
    color="mediumpurple",
    linewidth=2.5,
)

ax.axhline(
    0,
    color="gray",
    linestyle="--",
    linewidth=1.2,
)

for q in [0.80, 0.90, 0.95]:
    c = np.quantile(delta_campaign, 1 - q)

    ax.scatter(
        q * 100,
        c,
        color="mediumpurple",
        s=40,
        zorder=3,
    )

    ax.annotate(
        f"{q:.0%}: ${c:.3f}",
        xy=(q * 100, c),
        xytext=(-35, 10),
        textcoords="offset points",
        fontsize=9,
    )

ax.set_title(
    "RQ3A: Revenue-Confidence Curve\nPreference-Based vs No Email",
    fontsize=14,
)
ax.set_xlabel("Posterior Confidence (%)")
ax.set_ylabel("Incremental Revenue (USD/customer)")
ax.set_xlim(50, 100)
ax.grid(alpha=0.2)

plt.tight_layout()
plt.savefig(
    FIG_DIR / "RQ3A_pref_vs_noemail_curve.pdf",
    bbox_inches="tight"
)
plt.savefig(
    FIG_DIR / "RQ3A_pref_vs_noemail_curve.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()
plt.close()

# ------------------------------------------------------------
# Figure 2: Preference-Based vs Men-only
# ------------------------------------------------------------

fig, ax = plt.subplots(figsize=(9, 5.5))

ax.plot(
    confidence * 100,
    threshold_information,
    color="mediumpurple",
    linewidth=2.5,
)

ax.axhline(
    0,
    color="gray",
    linestyle="--",
    linewidth=1.2,
)

for q in [0.80, 0.90, 0.95]:
    c = np.quantile(delta_information, 1 - q)

    ax.scatter(
        q * 100,
        c,
        color="mediumpurple",
        s=40,
        zorder=3,
    )

    ax.annotate(
        f"{q:.0%}: ${c:.3f}",
        xy=(q * 100, c),
        xytext=(-35, 10),
        textcoords="offset points",
        fontsize=9,
    )

ax.set_title(
    "RQ3B: Revenue-Confidence Curve\nPreference-Based vs Men-only",
    fontsize=14,
)
ax.set_xlabel("Posterior Confidence (%)")
ax.set_ylabel("Incremental Revenue (USD/customer)")
ax.set_xlim(50, 100)
ax.grid(alpha=0.2)

plt.tight_layout()
plt.savefig(
    FIG_DIR / "RQ3B_pref_vs_menonly_curve.pdf",
    bbox_inches="tight"
)
plt.savefig(
    FIG_DIR / "RQ3B_pref_vs_menonly_curve.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()
plt.close()

# Expected loss if we choose Preference-based
loss_preference = np.maximum(-info_delta, 0)

# Expected loss if we choose Men-only
loss_men = np.maximum(info_delta, 0)

expected_loss_preference = np.mean(loss_preference)
expected_loss_men = np.mean(loss_men)

print(f"Expected Loss (Preference-based): ${expected_loss_preference:.4f}")
print(f"Expected Loss (Men-only):         ${expected_loss_men:.4f}")

results = pd.DataFrame({
    "Strategy": ["Preference-based", "Men-only"],
    "Expected_Loss_USD_per_customer": [
        expected_loss_preference,
        expected_loss_men
    ]
})

results.to_csv(
    RESULT_DIR / "RQ3_expected_loss.csv",
    index=False
)

print("\nFinished. Results saved to results/, figures to figures/.")
