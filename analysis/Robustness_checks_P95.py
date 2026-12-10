"""Hillstrom robustness checks for Bayesian Statistics term project.

RQ1: sensitivity to Beta prior for visit-rate policy posteriors.
RQ2: sensitivity to high spending outliers using positive-spender 95th
     percentile winsorization, followed by a new Bayesian Bootstrap.

Run:
    python hillstrom_robustness_checks.py
    python hillstrom_robustness_checks.py --data hillstrom.csv
    python hillstrom_robustness_checks.py --prior-only

Outputs: figures/robustness_*.png/.pdf and results/robustness_*.csv
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

DATA_URL = (
    "https://raw.githubusercontent.com/"
    "AdityaDabrase/ab-testing-email-marketing/"
    "main/data/raw/hillstrom.csv"
)
FIG_DIR = Path("figures")
RESULT_DIR = Path("results")
N_SIM = 100_000
SEED = 42

GROUPS = ["Men", "Women", "Both"]
TREATMENTS = ["Men", "Women", "No Email"]
STRATEGIES = {
    "Men-only": {"Men": "Men", "Women": "Men", "Both": "Men"},
    "Women-only": {"Men": "Women", "Women": "Women", "Both": "Women"},
    "Preference-based": {"Men": "Men", "Women": "Women", "Both": "Men"},
    "No Email": {"Men": "No Email", "Women": "No Email", "Both": "No Email"},
}
COLORS = {
    "Men-only": "royalblue", "Women-only": "crimson",
    "Preference-based": "mediumpurple", "No Email": "gray",
}
PRIORS = {
    "Beta(0.5,0.5)": (0.5, 0.5),
    "Beta(1,1)": (1.0, 1.0),
    "Beta(2,2)": (2.0, 2.0),
}

# Verified previously tabulated Hillstrom segment x randomized-treatment counts.
# Used for prior-only mode when raw CSV is not available.
CELL_VISITS = {
    ("Men", "Men"): (1615, 9558),
    ("Men", "Women"): (1067, 9622),
    ("Men", "No Email"): (962, 9638),
    ("Women", "Men"): (1592, 9568),
    ("Women", "Women"): (1638, 9647),
    ("Women", "No Email"): (912, 9519),
    ("Both", "Men"): (687, 2181),
    ("Both", "Women"): (533, 2118),
    ("Both", "No Email"): (388, 2149),
}


def save_figure(fig, stem):
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=230, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def summarize_delta(delta):
    return {
        "Mean_Uplift_USD": delta.mean(),
        "CrI_2.5%": np.quantile(delta, 0.025),
        "CrI_97.5%": np.quantile(delta, 0.975),
        "P_Positive": (delta > 0).mean(),
    }


def group_weights_from_counts(cell_visits):
    counts = {g: sum(cell_visits[(g, t)][1] for t in TREATMENTS)
              for g in GROUPS}
    total = sum(counts.values())
    return {g: counts[g] / total for g in GROUPS}


def run_rq1_prior_sensitivity(cell_visits, n_sim, seed):
    group_weights = group_weights_from_counts(cell_visits)
    rows, uplift_draws = [], {}
    for k, (prior_name, (a, b)) in enumerate(PRIORS.items()):
        rng = np.random.default_rng(seed + k)
        cell_draws = {}
        for group in GROUPS:
            for treatment in TREATMENTS:
                y, n = cell_visits[(group, treatment)]
                cell_draws[(group, treatment)] = rng.beta(
                    a + y, b + n - y, size=n_sim)
        policy_draws = {
            name: sum(group_weights[g] * cell_draws[(g, policy[g])]
                      for g in GROUPS)
            for name, policy in STRATEGIES.items()
        }
        delta = policy_draws["Preference-based"] - policy_draws["Men-only"]
        uplift_draws[prior_name] = delta * 100  # percentage points
        record = {"Prior": prior_name,
                  "Mean_Preference_Visit_Rate": policy_draws["Preference-based"].mean(),
                  "Mean_MenOnly_Visit_Rate": policy_draws["Men-only"].mean(),
                  "Mean_Uplift_pp": delta.mean() * 100,
                  "CrI_Lower_pp": np.quantile(delta, .025) * 100,
                  "CrI_Upper_pp": np.quantile(delta, .975) * 100,
                  "P_Preference_Beats_Men": (delta > 0).mean()}
        rows.append(record)
    table = pd.DataFrame(rows)
    table.to_csv(RESULT_DIR / "robustness_RQ1_prior_sensitivity.csv", index=False)

    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    prior_colors = ["#8FB4DB", "#376FA8", "#9874C7"]
    for (label, values), color in zip(uplift_draws.items(), prior_colors):
        ax.hist(values, bins=130, density=True, histtype="step",
                linewidth=2.0, color=color, label=label)
    ax.axvline(0, ls="--", lw=1.1, c="#697C90")
    ax.set(title="RQ1 Robustness: Beta Prior Sensitivity",
           xlabel="Preference-based − Men-only visit uplift (percentage points)",
           ylabel="Posterior density")
    ax.legend(frameon=False)
    ax.grid(alpha=.16)
    fig.tight_layout()
    save_figure(fig, "robustness_RQ1_prior_sensitivity")
    print("\nRQ1 prior sensitivity (visit-rate differences in percentage points):")
    print(table.round(5).to_string(index=False))
    return table


def load_hillstrom(source):
    data = pd.read_csv(source)
    data["Group"] = np.select(
        [(data.mens == 1) & (data.womens == 0),
         (data.mens == 0) & (data.womens == 1),
         (data.mens == 1) & (data.womens == 1)],
        ["Men", "Women", "Both"], default="Unknown")
    data["Treatment"] = data.segment.map({
        "Mens E-Mail": "Men", "Womens E-Mail": "Women",
        "No E-Mail": "No Email"})
    if data.Group.eq("Unknown").any() or data.Treatment.isna().any():
        raise ValueError("Unrecognized segment or treatment values")
    if data.spend.isna().any() or data.spend.lt(0).any():
        raise ValueError("Missing or negative spending values")
    return data


def posterior_means_two_versions(original, capped, n_sim, rng, batch_size=2000):
    """Paired Bayesian Bootstrap: SAME Dirichlet weights for both outcomes.

    Pool all zero-valued observations into Gamma(n_zero, 1) weight.
    The positive values remain separate Gamma(1,1) weights.
    This is an exact Dirichlet aggregation identity, not zero deletion.
    """
    original = np.asarray(original, dtype=float)
    capped = np.asarray(capped, dtype=float)
    if len(original) == 0 or len(original) != len(capped):
        raise ValueError("Cell must be nonempty with matched values")
    active = original > 0
    x, y = original[active], capped[active]
    zero_count = int((~active).sum())
    raw_draws = np.zeros(n_sim)
    cap_draws = np.zeros(n_sim)
    if len(x) == 0:
        return raw_draws, cap_draws
    for start in range(0, n_sim, batch_size):
        batch = min(batch_size, n_sim - start)
        g = rng.gamma(shape=1., scale=1., size=(batch, len(x)))
        denom = g.sum(axis=1)
        if zero_count:
            denom += rng.gamma(shape=zero_count, scale=1., size=batch)
        raw_draws[start:start+batch] = (g @ x) / denom
        cap_draws[start:start+batch] = (g @ y) / denom
    return raw_draws, cap_draws


def run_rq2_outlier_sensitivity(data, n_sim, seed, positive_quantile=.95):
    # Winsorization cut-off is calculated only among NONZERO spenders.
    # A 99th percentile of all observations would be zero here.
    positive = data.loc[data.spend > 0, "spend"]
    if positive.empty:
        raise ValueError("No positive spenders in data")
    cutoff = float(positive.quantile(positive_quantile))
    x_capped = data.spend.clip(upper=cutoff)
    n_affected = int((data.spend > cutoff).sum())
    print("Positive-spender spend quantiles:")
    for q in (0.90, 0.95, 0.99):
        c = float(positive.quantile(q))
        print(f"  P{int(q*100)} = ${c:,.2f}; values above threshold: {int((data.spend > c).sum())}")
    print(f"Maximum observed spend: ${float(data.spend.max()):,.2f}")
    if n_affected == 0:
        print("WARNING: No values were capped. This is not an informative winsorization sensitivity check.")
    weights = data.Group.value_counts(normalize=True).to_dict()
    rng = np.random.default_rng(seed + 99)
    cell_original, cell_capped = {}, {}
    for g in GROUPS:
        for t in TREATMENTS:
            rows = (data.Group == g) & (data.Treatment == t)
            orig, cap = posterior_means_two_versions(
                data.loc[rows, "spend"].values,
                x_capped.loc[rows].values,
                n_sim=n_sim, rng=rng)
            cell_original[(g, t)] = orig
            cell_capped[(g, t)] = cap

    def policy_means(cells):
        return {name: sum(weights[g] * cells[(g, rule[g])]
                          for g in GROUPS)
                for name, rule in STRATEGIES.items()}

    originals = policy_means(cell_original)
    capped = policy_means(cell_capped)
    rows, deltas = [], {}
    for version, policies in [("Original", originals),
                              ("Winsorized_Positive_P95", capped)]:
        delta = policies["Preference-based"] - policies["Men-only"]
        deltas[version] = delta
        rows.append({"Specification": version,
                     "Positive_Spender_P95_Cap_USD": cutoff,
                     "Number_Capped_Customers": n_affected if version != "Original" else 0,
                     "Mean_Preference_Revenue": policies["Preference-based"].mean(),
                     "Mean_MenOnly_Revenue": policies["Men-only"].mean(),
                     **summarize_delta(delta)})
    table = pd.DataFrame(rows)
    table.to_csv(RESULT_DIR / "robustness_RQ2_outlier_sensitivity.csv", index=False)

    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    for label, color in [("Original", "#376FA8"),
                         ("Winsorized_Positive_P95", "#9874C7")]:
        ax.hist(deltas[label], bins=130, density=True, histtype="step",
                lw=2, color=color, label=label.replace("_", " "))
    ax.axvline(0, c="#697C90", ls="--", lw=1.1)
    ax.set(title="RQ2 Robustness: High-Spend Outlier Sensitivity",
           xlabel="Preference-based − Men-only revenue uplift (USD/customer)",
           ylabel="Posterior density")
    ax.grid(alpha=.16)
    ax.legend(frameon=False)
    fig.tight_layout()
    save_figure(fig, "robustness_RQ2_outlier_sensitivity")
    print("\nRQ2 outlier sensitivity (positive spender P95 cap = "
          f"${cutoff:,.2f}, capped {n_affected} customers):")
    print(table.round(5).to_string(index=False))
    print("\nNote: Winsorization changes the revenue estimand. "
          "Compare as a sensitivity analysis, not a replacement estimate.")
    return table


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=DATA_URL,
                        help="Path to local Hillstrom CSV or raw GitHub URL")
    parser.add_argument("--prior-only", action="store_true",
                        help="Run RQ1 sensitivity from supplied verified counts, without CSV")
    parser.add_argument("--draws", type=int, default=N_SIM)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    FIG_DIR.mkdir(exist_ok=True)
    RESULT_DIR.mkdir(exist_ok=True)
    if args.prior_only:
        visits = CELL_VISITS
    else:
        try:
            df = load_hillstrom(args.data)
        except Exception as exc:
            raise SystemExit(
                f"Could not load Hillstrom CSV from {args.data!r}: {exc}\n"
                "Try --data path/to/hillstrom.csv, or --prior-only for RQ1.")
        visits = {}
        for g in GROUPS:
            for t in TREATMENTS:
                z = df.loc[(df.Group == g) & (df.Treatment == t), "visit"]
                visits[(g, t)] = (int(z.sum()), len(z))
    run_rq1_prior_sensitivity(visits, args.draws, args.seed)
    if not args.prior_only:
        run_rq2_outlier_sensitivity(df, args.draws, args.seed)
    print("\nFigures saved to", FIG_DIR, "; tables saved to", RESULT_DIR)


if __name__ == "__main__":
    main()
