
# ============================================================
# RQ1: Bayesian A/B/n Testing of Email Targeting Strategies
# Hillstrom E-Mail Analytics Challenge
#
# Output:
#   figures/  -> PDF and PNG figures
#   results/  -> CSV result tables
# ============================================================

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import beta, gaussian_kde


# ============================================================
# 0. CONFIGURATION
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

PRIORS = {
    "Beta(1,1)": (1, 1),
    "Beta(0.5,0.5)": (0.5, 0.5),
    "Beta(2,2)": (2, 2),
}

GROUPS = ["Men", "Women", "Both"]
TREATMENTS = ["Men", "Women", "No Email"]

STRATEGIES = {
    "Men-only": {
        "Men": "Men",
        "Women": "Men",
        "Both": "Men",
    },
    "Women-only": {
        "Men": "Women",
        "Women": "Women",
        "Both": "Women",
    },
    "Preference-based": {
        "Men": "Men",
        "Women": "Women",
        "Both": "Men",
    },
    "No Email": {
        "Men": "No Email",
        "Women": "No Email",
        "Both": "No Email",
    },
}

COLORS = {
    "Men-only": "royalblue",
    "Women-only": "crimson",
    "Preference-based": "mediumpurple",
    "No Email": "gray",
}

BASELINE = "No Email"
MAIN_PRIOR = "Beta(1,1)"


# ============================================================
# 1. HELPER FUNCTIONS
# ============================================================

def save_figure(filename):
    """Save current figure in both PDF and PNG."""
    plt.savefig(
        FIG_DIR / f"{filename}.pdf",
        bbox_inches="tight"
    )
    plt.savefig(
        FIG_DIR / f"{filename}.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()


def clean_name(label):
    return (
        label.replace("(", "_")
        .replace(")", "")
        .replace(",", "_")
        .replace(".", "p")
        .replace(" ", "_")
    )


def summarize_samples(samples):
    return {
        "Posterior Mean": np.mean(samples),
        "95% CrI Lower": np.quantile(samples, 0.025),
        "95% CrI Upper": np.quantile(samples, 0.975),
    }


# ============================================================
# 2. LOAD AND VALIDATE DATA
# ============================================================

df = pd.read_csv(DATA_URL)

print("Dataset shape:", df.shape)

assert df.shape[0] == 64000
assert df["visit"].isin([0, 1]).all()

# Purchase categories are NOT customer gender.
conditions = [
    (df["mens"] == 1) & (df["womens"] == 0),
    (df["mens"] == 0) & (df["womens"] == 1),
    (df["mens"] == 1) & (df["womens"] == 1),
]

df["purchase_group"] = np.select(
    conditions,
    ["Men", "Women", "Both"],
    default="Unknown"
)

def normalize_treatment(value):
    value = "".join(
        c for c in str(value).lower()
        if c.isalpha()
    )

    if value.startswith("womens"):
        return "Women"
    if value.startswith("mens"):
        return "Men"
    if value.startswith("noemail"):
        return "No Email"

    return "Unknown"


df["treatment"] = df["segment"].apply(normalize_treatment)

assert not (df["purchase_group"] == "Unknown").any()
assert not (df["treatment"] == "Unknown").any()

summary = (
    df.groupby(["purchase_group", "treatment"])["visit"]
    .agg(
        visits="sum",
        n="count",
        observed_rate="mean"
    )
    .reindex(
        pd.MultiIndex.from_product(
            [GROUPS, TREATMENTS],
            names=["purchase_group", "treatment"]
        )
    )
)

assert not summary.isna().any().any()

summary.to_csv(RESULT_DIR / "RQ1_EDA.csv")

group_weights = (
    df["purchase_group"]
    .value_counts(normalize=True)
    .reindex(GROUPS)
)

print("\n=== EDA ===")
print(summary)

print("\n=== Purchase Group Weights ===")
print(group_weights)


# ============================================================
# 3. FIGURE 1: BETA PRIOR DISTRIBUTIONS
# ============================================================

x = np.linspace(0.001, 0.999, 1000)

plt.figure(figsize=(9, 5))

for label, (a, b) in PRIORS.items():
    plt.plot(
        x,
        beta.pdf(x, a, b),
        linewidth=2,
        label=label
    )

plt.xlabel("Visit Probability")
plt.ylabel("Prior Density")
plt.title("RQ1: Beta Prior Distributions")
plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()

save_figure("RQ1_01_Beta_Priors")


# ============================================================
# 4. CELL-LEVEL POSTERIOR SAMPLING
# ============================================================

def sample_cell_posteriors(alpha, beta_param, rng):

    draws = {}

    for group in GROUPS:
        for treatment in TREATMENTS:

            row = summary.loc[(group, treatment)]

            visits = int(row["visits"])
            n = int(row["n"])

            post_alpha = alpha + visits
            post_beta = beta_param + n - visits

            draws[(group, treatment)] = rng.beta(
                post_alpha,
                post_beta,
                size=N_SIM
            )

    return draws


# ============================================================
# 5. CONSTRUCT STRATEGY POSTERIORS
# ============================================================

def calculate_strategy_draws(cell_draws):

    strategy_draws = {}

    for strategy, assignments in STRATEGIES.items():

        rate = np.zeros(N_SIM)

        for group in GROUPS:

            treatment = assignments[group]

            rate += (
                group_weights[group]
                * cell_draws[(group, treatment)]
            )

        strategy_draws[strategy] = rate

    return strategy_draws


# ============================================================
# 6. PROBABILITY TO BEAT BASELINE / BE THE BEST
# ============================================================

def evaluate_strategies(draws):

    names = list(STRATEGIES.keys())

    matrix = np.column_stack([
        draws[name] for name in names
    ])

    winners = np.argmax(matrix, axis=1)
    baseline_samples = draws[BASELINE]

    records = []

    for i, name in enumerate(names):

        samples = draws[name]
        uplift = samples - baseline_samples

        record = {
            "Strategy": name,
            **summarize_samples(samples),
            "P(Beat No Email)": (
                np.mean(uplift > 0)
                if name != BASELINE else np.nan
            ),
            "P(Be the Best)": np.mean(winners == i),
        }

        records.append(record)

    return pd.DataFrame(records)


# ============================================================
# 7. FIGURE 2: STRATEGY POSTERIOR DENSITY
# ============================================================

def plot_strategy_density(draws, prior_name):

    plt.figure(figsize=(10, 6))

    all_samples = np.concatenate([
        draws[name] * 100
        for name in STRATEGIES
    ])

    xgrid = np.linspace(
        all_samples.min(),
        all_samples.max(),
        500
    )

    for name in STRATEGIES:

        samples = draws[name] * 100

        # Subsample ONLY for KDE plotting.
        kde = gaussian_kde(samples[::5])

        plt.plot(
            xgrid,
            kde(xgrid),
            color=COLORS[name],
            linewidth=2,
            linestyle=(
                "--" if name == BASELINE else "-"
            ),
            label=name
        )

    plt.xlabel("Overall Website Visit Rate (%)")
    plt.ylabel("Posterior Density (per percentage point)")
    plt.title(
        "RQ1: Posterior Distributions of Visit Rates\n"
        f"Prior: {prior_name}"
    )
    plt.legend()
    plt.grid(alpha=0.2)
    plt.tight_layout()

    save_figure(
        "RQ1_02_Posterior_Density_"
        + clean_name(prior_name)
    )


# ============================================================
# 8. FIGURE 3: PERSONALIZATION UPLIFT POSTERIOR
# ============================================================

def plot_uplift_density(draws, prior_name):

    uplift = (
        draws["Preference-based"]
        - draws["Men-only"]
    )

    # Convert to percentage points
    uplift_pp = uplift * 100

    plt.figure(figsize=(9, 5))

    plt.hist(
        uplift_pp,
        bins=100,
        density=True,
        alpha=0.45,
        color=COLORS["Preference-based"]
    )

    plt.axvline(
        0,
        color="black",
        linestyle="--",
        label="No uplift"
    )

    plt.axvline(
        uplift_pp.mean(),
        color=COLORS["Preference-based"],
        linewidth=2,
        label="Posterior mean"
    )

    plt.xlabel("Overall Visit Rate Uplift (percentage points)")
    plt.ylabel("Posterior Density")
    plt.title(
        "RQ1: Preference-based vs Men-only\n"
        f"Prior: {prior_name}"
    )
    plt.legend()
    plt.grid(alpha=0.2)
    plt.tight_layout()

    save_figure(
        "RQ1_03_Uplift_Density_"
        + clean_name(prior_name)
    )

    return uplift


# ============================================================
# 9. FIGURE 4: UPLIFT THRESHOLD CURVE
# ============================================================

def plot_threshold_curve(uplift, prior_name):

    # Thresholds expressed in percentage points
    threshold_pp = np.linspace(-0.5, 1.0, 300)

    probabilities = np.array([
        np.mean(uplift > d / 100)
        for d in threshold_pp
    ])

    plt.figure(figsize=(9, 5))

    plt.plot(
        threshold_pp,
        probabilities * 100,
        color=COLORS["Preference-based"],
        linewidth=2
    )

    plt.axvline(0, color="gray", linestyle="--")
    plt.axhline(50, color="gray", linestyle=":", alpha=0.6)

    plt.ylim(0, 100)

    plt.xlabel("Minimum Visit Uplift (percentage points)")
    plt.ylabel("P(Uplift > Threshold | Data) (%)")
    plt.title(
        "RQ1: Posterior Probability of Exceeding\n"
        f"Visit Uplift Thresholds — {prior_name}"
    )

    plt.grid(alpha=0.2)
    plt.tight_layout()

    save_figure(
        "RQ1_04_Threshold_Curve_"
        + clean_name(prior_name)
    )

    return pd.DataFrame({
        "Threshold (pp)": threshold_pp,
        "Posterior Probability": probabilities,
        "Prior": prior_name,
    })


# ============================================================
# 10. RUN ALL PRIOR SPECIFICATIONS
# ============================================================

all_results = []
all_uplift_results = []
all_threshold_results = []

for prior_name, (a, b) in PRIORS.items():

    print(f"\n========== {prior_name} ==========")

    rng = np.random.default_rng(SEED)

    cell_draws = sample_cell_posteriors(a, b, rng)

    strategy_draws = calculate_strategy_draws(
        cell_draws
    )

    # Strategy-level posterior evaluation
    result = evaluate_strategies(strategy_draws)
    result.insert(0, "Prior", prior_name)

    all_results.append(result)

    print("\n=== Strategy Comparison ===")
    print(result.to_string(index=False))

    # Posterior density
    plot_strategy_density(strategy_draws, prior_name)

    # Preference-based vs Men-only
    uplift = plot_uplift_density(
        strategy_draws, prior_name
    )

    uplift_record = {
        "Prior": prior_name,
        **summarize_samples(uplift),
        "P(Uplift > 0)": np.mean(uplift > 0),
        "P(Uplift > 0.1 pp)": np.mean(uplift > 0.001),
        "P(Uplift > 0.5 pp)": np.mean(uplift > 0.005),
    }

    all_uplift_results.append(uplift_record)

    # Threshold curve
    threshold_result = plot_threshold_curve(
        uplift, prior_name
    )

    all_threshold_results.append(threshold_result)

    print("\n=== Personalization Uplift ===")
    print(pd.DataFrame([uplift_record]).to_string(index=False))


# ============================================================
# 11. SAVE ALL RESULT TABLES
# ============================================================

strategy_results = pd.concat(
    all_results,
    ignore_index=True
)

uplift_results = pd.DataFrame(
    all_uplift_results
)

threshold_results = pd.concat(
    all_threshold_results,
    ignore_index=True
)

strategy_results.to_csv(
    RESULT_DIR / "RQ1_Strategy_Comparison.csv",
    index=False
)

uplift_results.to_csv(
    RESULT_DIR / "RQ1_Uplift_Sensitivity.csv",
    index=False
)

threshold_results.to_csv(
    RESULT_DIR / "RQ1_Threshold_Probabilities.csv",
    index=False
)


# ============================================================
# 12. PRINT FINAL SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("RQ1 ANALYSIS COMPLETE")
print("=" * 60)

print("\nStrategy comparison:")
print(strategy_results.to_string(index=False))

print("\nPrior sensitivity:")
print(uplift_results.to_string(index=False))

print("\nFigures saved to:", FIG_DIR.resolve())
print("Results saved to:", RESULT_DIR.resolve())
