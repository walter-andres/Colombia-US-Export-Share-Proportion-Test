"""
Two-proportion z-test — U.S. share of Colombia's exports, Uribe vs Santos
=========================================================================

Research question
-----------------
    Did the proportion of years with an above-median U.S. share of
    Colombia's exports differ between the Uribe and Santos administrations?

Design
------
    Annual U.S. export share (Dólares FOB):

        USShare_t = 100 * Exports_US,t / TotalExports_t

    One common median is computed over the combined 16 years (2002–2017).
    Each year is then classified:

        1  if USShare_t > combined-period median
        0  if USShare_t <= combined-period median

    Independent samples (calendar years are the units):

        Uribe  2002–2010   n_U = 9
        Santos 2011–2017   n_S = 7

        p_U = (# Uribe years above median) / 9
        p_S = (# Santos years above median) / 7

        H0: p_U = p_S
        H1: p_U != p_S                 two-sided, alpha = 0.05

    Test statistic (pooled two-proportion z-test):

                    p_U - p_S
        z = -----------------------------
            sqrt( p(1-p) (1/n_U + 1/n_S) )

    where p = (x_U + x_S) / (n_U + n_S) is the pooled proportion.

Data
----
    DANE, *Exportaciones de Colombia, según países de destino*,
    sheet ``Serie 1970-2026``, historical series through June 2026.
    Metric: **Dólares FOB**.  Destination filtered from column ``País``:

        numerator   = ``Estados Unidos de América`` (ISO 840)
        denominator = ``Total``
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass

os.environ.setdefault(
    "MPLCONFIGDIR",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), ".mplcache"),
)

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.proportion import (
    confint_proportions_2indep,
    proportion_confint,
    proportions_ztest,
)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


OUT_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(OUT_DIR, "data", "us_export_share_2002_2017.csv")
DEFAULT_XLS = (
    "/Users/walter/Library/Mobile Documents/com~apple~CloudDocs/"
    "UnicoWalterAndres/DataSets/"
    "anex-EXPORTACIONES-SerieHistorica1970-jun2026.xls"
)

URIBE_YEARS = range(2002, 2011)   # 9 years
SANTOS_YEARS = range(2011, 2018)  # 7 years
STUDY_YEARS = list(range(2002, 2018))
ALPHA = 0.05
US_COUNTRY = "Estados Unidos de América"
TOTAL_LABEL = "Total"


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def _year_to_usd_column(sheet) -> dict[int, int]:
    """Map calendar year -> column index of Dólares FOB (row 9 labels)."""
    mapping = {}
    for c in range(sheet.ncols):
        header = sheet.cell_value(8, c)
        if header in ("", "Código", "País"):
            continue
        raw = str(header).replace("*", "").strip()
        try:
            year = int(float(raw))
        except ValueError:
            continue
        if c + 1 >= sheet.ncols:
            continue
        metric = sheet.cell_value(9, c + 1)
        if metric != "Dólares FOB":
            raise ValueError(
                f"Expected 'Dólares FOB' next to year {year} (col {c}), got {metric!r}"
            )
        mapping[year] = c + 1
    return mapping


def extract_from_xls(xls_path: str) -> pd.DataFrame:
    """Read Dólares FOB for Total and the U.S. from the DANE workbook."""
    import xlrd

    wb = xlrd.open_workbook(xls_path)
    sheet = wb.sheet_by_name("Serie 1970-2026")
    usd_col = _year_to_usd_column(sheet)

    total_row = us_row = None
    for r in range(10, sheet.nrows):
        name = str(sheet.cell_value(r, 1)).strip()
        if name == TOTAL_LABEL:
            total_row = r
        elif name == US_COUNTRY:
            us_row = r
    if total_row is None or us_row is None:
        raise ValueError(
            f"Could not find {TOTAL_LABEL!r} and {US_COUNTRY!r} in column País"
        )

    rows = []
    for year in STUDY_YEARS:
        col = usd_col[year]
        us = float(sheet.cell_value(us_row, col))
        total = float(sheet.cell_value(total_row, col))
        if year in URIBE_YEARS:
            admin = "Uribe"
        elif year in SANTOS_YEARS:
            admin = "Santos"
        else:
            admin = ""
        rows.append(
            {
                "year": year,
                "administration": admin,
                "country": US_COUNTRY,
                "us_dollars_fob": us,
                "total_dollars_fob": total,
                "us_share_pct": 100.0 * us / total,
            }
        )
    return pd.DataFrame(rows)


def load_shares(csv_path: str = CSV_PATH, xls_path: str | None = None) -> pd.DataFrame:
    """Load the 2002–2017 U.S. share series, extracting from the xls if needed."""
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
    else:
        source = xls_path or os.environ.get("EXPORTS_XLS", DEFAULT_XLS)
        if not os.path.exists(source):
            raise FileNotFoundError(
                f"No extract at {csv_path} and workbook not found at {source}"
            )
        df = extract_from_xls(source)
        os.makedirs(os.path.dirname(csv_path), exist_ok=True)
        df.to_csv(csv_path, index=False)
    df = df.sort_values("year").reset_index(drop=True)
    df["us_share_pct"] = 100.0 * df["us_dollars_fob"] / df["total_dollars_fob"]
    return df


# --------------------------------------------------------------------------- #
# Classification and test
# --------------------------------------------------------------------------- #
@dataclass
class TwoPropResult:
    median_share: float
    x_uribe: int
    n_uribe: int
    x_santos: int
    n_santos: int
    p_uribe: float
    p_santos: float
    diff: float
    pooled: float
    z: float
    p_value: float
    ci_uribe: tuple[float, float]
    ci_santos: tuple[float, float]
    ci_diff: tuple[float, float]
    fisher_odds: float
    fisher_p: float
    reject: bool


def classify(df: pd.DataFrame) -> pd.DataFrame:
    """Add the combined-period median and the above-median indicator."""
    out = df.copy()
    median = float(np.median(out["us_share_pct"]))
    out["median_share"] = median
    out["above_median"] = (out["us_share_pct"] > median).astype(int)
    return out


def two_proportion_test(classified: pd.DataFrame, alpha: float = ALPHA) -> TwoPropResult:
    uribe = classified[classified["administration"] == "Uribe"]
    santos = classified[classified["administration"] == "Santos"]
    x_u = int(uribe["above_median"].sum())
    n_u = int(len(uribe))
    x_s = int(santos["above_median"].sum())
    n_s = int(len(santos))
    if n_u != 9 or n_s != 7:
        raise ValueError(f"Expected 9 Uribe and 7 Santos years, got {n_u} and {n_s}")

    z, p_value = proportions_ztest(
        count=np.array([x_u, x_s]),
        nobs=np.array([n_u, n_s]),
        alternative="two-sided",
    )
    p_u, p_s = x_u / n_u, x_s / n_s
    pooled = (x_u + x_s) / (n_u + n_s)
    ci_u = proportion_confint(x_u, n_u, alpha=alpha, method="wilson")
    ci_s = proportion_confint(x_s, n_s, alpha=alpha, method="wilson")
    # Newcombe is the small-sample interval for a difference of proportions;
    # Wald can overshoot [-1, 1] with n_U=9, n_S=7.
    ci_d = confint_proportions_2indep(
        x_u, n_u, x_s, n_s, compare="diff", method="newcomb", alpha=alpha
    )
    table = np.array([[x_u, n_u - x_u], [x_s, n_s - x_s]])
    odds, fisher_p = stats.fisher_exact(table, alternative="two-sided")
    return TwoPropResult(
        median_share=float(classified["median_share"].iloc[0]),
        x_uribe=x_u, n_uribe=n_u, x_santos=x_s, n_santos=n_s,
        p_uribe=float(p_u), p_santos=float(p_s),
        diff=float(p_u - p_s), pooled=float(pooled),
        z=float(z), p_value=float(p_value),
        ci_uribe=(float(ci_u[0]), float(ci_u[1])),
        ci_santos=(float(ci_s[0]), float(ci_s[1])),
        ci_diff=(float(ci_d[0]), float(ci_d[1])),
        fisher_odds=float(odds), fisher_p=float(fisher_p),
        reject=bool(p_value < alpha),
    )


def print_result(classified: pd.DataFrame, r: TwoPropResult) -> None:
    print("Year  Admin   US Dólares FOB      Total Dólares FOB   Share %  Above")
    print("-" * 74)
    for _, row in classified.iterrows():
        flag = 1 if row["above_median"] else 0
        print(
            f"{int(row['year'])}  {row['administration']:<7} "
            f"{row['us_dollars_fob']:>18,.0f}  {row['total_dollars_fob']:>18,.0f}  "
            f"{row['us_share_pct']:7.2f}    {flag}"
        )

    print()
    print("=== Two-proportion z-test — Uribe vs Santos ===")
    print("  H0: p_U = p_S")
    print(f"  H1: p_U ≠ p_S                         two-sided, alpha = {ALPHA}")
    print()
    print(f"  Combined-period median U.S. share     = {r.median_share:.4f}%")
    print(f"  (median of {r.n_uribe + r.n_santos} annual shares, 2002–2017)")
    print()
    print(f"  Uribe  (2002–2010)  x/n  = {r.x_uribe}/{r.n_uribe}   "
          f"p_U = {r.p_uribe:.4f}   95% Wilson CI [{r.ci_uribe[0]:.3f}, {r.ci_uribe[1]:.3f}]")
    print(f"  Santos (2011–2017)  x/n  = {r.x_santos}/{r.n_santos}   "
          f"p_S = {r.p_santos:.4f}   95% Wilson CI [{r.ci_santos[0]:.3f}, {r.ci_santos[1]:.3f}]")
    print(f"  difference p_U − p_S                  = {r.diff:+.4f}")
    print(f"  95% Newcombe CI for the difference    = [{r.ci_diff[0]:+.3f}, {r.ci_diff[1]:+.3f}]")
    print(f"  pooled proportion under H0            = {r.pooled:.4f}")
    print(f"  z (pooled two-proportion test)        = {r.z:.4f}")
    print(f"  two-sided p-value                     = {r.p_value:.4f}")
    print(f"  Fisher's exact two-sided p-value      = {r.fisher_p:.4f}  "
          f"(odds ratio {r.fisher_odds:.2f})")
    verdict = "REJECT H0" if r.reject else "fail to reject H0"
    print(f"  Decision: {verdict}")
    if r.reject:
        print("  Conclusion: the proportion of years with an above-median U.S.")
        print("  export share differed between the Uribe and Santos administrations.")
    else:
        print("  Conclusion: no evidence that the two proportions differed.")


# --------------------------------------------------------------------------- #
# Plot
# --------------------------------------------------------------------------- #
def make_plot(classified: pd.DataFrame, r: TwoPropResult, out_path: str) -> None:
    years = classified["year"].to_numpy()
    share = classified["us_share_pct"].to_numpy()
    admin = classified["administration"].to_numpy()
    above = classified["above_median"].to_numpy().astype(bool)

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14.4, 6.6), gridspec_kw={"width_ratios": [1.7, 1]}
    )

    uribe_mask = admin == "Uribe"
    santos_mask = admin == "Santos"
    ax1.axvspan(2001.5, 2010.5, color="#2980b9", alpha=0.08, zorder=0)
    ax1.axvspan(2010.5, 2017.5, color="#27ae60", alpha=0.08, zorder=0)
    ax1.plot(years[uribe_mask], share[uribe_mask], color="#2980b9", lw=2.0, zorder=2)
    ax1.plot(years[santos_mask], share[santos_mask], color="#27ae60", lw=2.0, zorder=2)
    ax1.scatter(
        years[uribe_mask & above], share[uribe_mask & above],
        color="#2980b9", s=70, zorder=3, label="Uribe, above median",
        edgecolors="white", linewidths=0.6,
    )
    ax1.scatter(
        years[uribe_mask & ~above], share[uribe_mask & ~above],
        facecolors="white", edgecolors="#2980b9", s=70, linewidths=1.6,
        zorder=3, label="Uribe, at or below median",
    )
    ax1.scatter(
        years[santos_mask & above], share[santos_mask & above],
        color="#27ae60", s=70, zorder=3, label="Santos, above median",
        edgecolors="white", linewidths=0.6,
    )
    ax1.scatter(
        years[santos_mask & ~above], share[santos_mask & ~above],
        facecolors="white", edgecolors="#27ae60", s=70, linewidths=1.6,
        zorder=3, label="Santos, at or below median",
    )
    ax1.axhline(
        r.median_share, color="#2c3e50", ls="--", lw=1.2,
        label=f"Combined median ({r.median_share:.2f}%)",
    )
    ax1.set_xticks(years)
    ax1.set_xticklabels([str(y) for y in years], rotation=45, ha="right")
    ax1.set_ylabel("U.S. share of Colombian exports (%)")
    ax1.set_xlabel("Year")
    ax1.set_ylim(22, 48)
    ax1.set_xlim(2001.4, 2017.6)
    ax1.set_title("Annual U.S. export share (Dólares FOB)", fontsize=11, weight="bold")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="upper right", fontsize=8, framealpha=0.95)
    ax1.text(2006.0, 23.2, "Uribe 2002–2010", ha="center", color="#2980b9", fontsize=9)
    ax1.text(2014.0, 23.2, "Santos 2011–2017", ha="center", color="#27ae60", fontsize=9)

    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 10)
    ax2.axis("off")
    ax2.set_title("Years above vs at/below the combined median", fontsize=11, weight="bold")

    cells = [
        (1.1, 5.15, r.x_uribe, "Uribe above", "#2980b9"),
        (5.3, 5.15, r.n_uribe - r.x_uribe, "Uribe ≤ median", "#7f8c8d"),
        (1.1, 1.35, r.x_santos, "Santos above", "#27ae60"),
        (5.3, 1.35, r.n_santos - r.x_santos, "Santos ≤ median", "#7f8c8d"),
    ]
    for x, y0, val, label, color in cells:
        box = FancyBboxPatch(
            (x, y0), 3.5, 3.15,
            boxstyle="round,pad=0.08,rounding_size=0.25",
            facecolor=color, edgecolor="white", alpha=0.22, linewidth=1.2,
        )
        ax2.add_patch(box)
        ax2.text(x + 1.75, y0 + 2.0, str(val), ha="center", va="center",
                 fontsize=28, weight="bold", color=color)
        ax2.text(x + 1.75, y0 + 0.7, label, ha="center", va="center",
                 fontsize=9, color="#2c3e50")

    ax2.text(2.85, 8.5, "Above median", ha="center", fontsize=10, weight="bold", color="#2c3e50")
    ax2.text(7.05, 8.5, "At or below", ha="center", fontsize=10, weight="bold", color="#2c3e50")
    ax2.text(0.35, 6.7, "Uribe", ha="center", va="center", fontsize=10, weight="bold",
             color="#2c3e50", rotation=90)
    ax2.text(0.35, 2.9, "Santos", ha="center", va="center", fontsize=10, weight="bold",
             color="#2c3e50", rotation=90)

    note = (
        f"p_U = {r.x_uribe}/{r.n_uribe} = {r.p_uribe:.1%}    "
        f"p_S = {r.x_santos}/{r.n_santos} = {r.p_santos:.1%}\n"
        f"z = {r.z:.2f}    p = {r.p_value:.3f}    "
        f"{'Reject H0' if r.reject else 'Fail to reject H0'} at α = {ALPHA}"
    )
    ax2.text(5.0, 0.32, note, ha="center", va="center", fontsize=9, color="#2c3e50")

    fig.suptitle(
        "Did above-median U.S. export-share years differ under Uribe vs Santos?\n"
        "Two-proportion z-test on DANE Dólares FOB, 2002–2017",
        fontsize=13, weight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(out_path, dpi=140)
    print(f"\nPlot saved to: {out_path}")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    xls_arg = sys.argv[1] if len(sys.argv) > 1 else None
    if xls_arg:
        df = extract_from_xls(xls_arg)
        os.makedirs(os.path.dirname(CSV_PATH), exist_ok=True)
        df.to_csv(CSV_PATH, index=False)
        print(f"Extracted {len(df)} years from {xls_arg}")
        print(f"Wrote {CSV_PATH}")
    else:
        df = load_shares()

    classified = classify(df)
    result = two_proportion_test(classified)

    print("#" * 72)
    print("  DID THE PROPORTION OF YEARS WITH AN ABOVE-MEDIAN U.S. SHARE")
    print("  OF COLOMBIA'S EXPORTS DIFFER BETWEEN URIBE AND SANTOS?")
    print("  Two-proportion z-test — DANE exportaciones, Dólares FOB")
    print("#" * 72)
    print()
    print("Source: DANE, Exportaciones de Colombia según países de destino,")
    print("        sheet Serie 1970-2026 (series through June 2026).")
    print(f"Metric: Dólares FOB.  Destination: {US_COUNTRY} (ISO 840).")
    print("Denominator: Total national exports (row Total).")
    print()
    print("Cutoff: median annual U.S. share across the combined 16 years")
    print("        (Uribe 2002–2010 and Santos 2011–2017).")
    print("Classification: 1 if share > median, 0 if share ≤ median.")
    print()

    print_result(classified, result)

    plot_path = os.path.join(OUT_DIR, "us_export_share_proportion.png")
    make_plot(classified, result, plot_path)

    classified.round(6).to_csv(CSV_PATH, index=False)
    print(f"Classified series saved to: {CSV_PATH}")


if __name__ == "__main__":
    main()
