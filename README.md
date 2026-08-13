# Did above-median U.S. export-share years differ under Uribe vs Santos?

A two-sided **two-proportion z-test** on DANE’s historical export series.
Each calendar year is classified as above or at/below the **combined-period
median** U.S. share of Colombia’s exports (Dólares FOB). Uribe years and
Santos years are independent samples.

## Research question

Did the proportion of years with an above-median U.S. share of Colombia’s
exports differ between the Uribe and Santos administrations?

```
H0: p_U = p_S
H1: p_U ≠ p_S                 two-sided, alpha = 0.05
```

## Classification

Annual U.S. export share:

```
USShare_t = 100 × Exports_US,t / TotalExports_t     (Dólares FOB)
```

One common median is computed over all **16 years** (2002–2017). Then:

| Label | Rule |
|---|---|
| Above median (`1`) | `USShare_t >` combined-period median |
| At or below (`0`) | `USShare_t ≤` combined-period median |

| Window | Years | n |
|---|---|---|
| Uribe | 2002–2010 | 9 |
| Santos | 2011–2017 | 7 |

```
p_U = (# Uribe years above median) / 9
p_S = (# Santos years above median) / 7
```

Pooled two-proportion z-test:

```
              p_U − p_S
z = ---------------------------------
    sqrt( p(1−p) (1/n_U + 1/n_S) )

p = (x_U + x_S) / (n_U + n_S)
```

## Data

DANE, *Exportaciones de Colombia, según países de destino*, sheet
**Serie 1970–2026** (series through June 2026). Tidy extract:
`data/us_export_share_2002_2017.csv`.

- **Metric:** Dólares FOB (Kilos Netos and Pesos FOB are ignored).
- **Destination filter** (column `País`): **Estados Unidos de América**
  (ISO 840). Puerto Rico and other U.S. territories are separate rows and
  are not added to the numerator.
- **Denominator:** the sheet’s **Total** row (national exports).

## Results

Combined-period median U.S. share = **37.97%**. Eight of the 16 years sit
above it and eight at or below it. Seven of the eight above-median years
fall in Uribe; the only Santos year above the median is 2011.

| Quantity | Value |
|---|---|
| p_U (Uribe) | **7/9 = 77.8%** |
| p_S (Santos) | **1/7 = 14.3%** |
| Difference p_U − p_S | **+0.635** |
| 95% Wilson CI for p_U | [0.453, 0.937] |
| 95% Wilson CI for p_S | [0.026, 0.513] |
| 95% Newcombe CI for the difference | [+0.142, +0.832] |
| z (pooled) | **2.52** |
| Two-sided p-value | **0.0117** |
| Fisher's exact two-sided p | 0.0406 |
| Decision (α = 0.05) | **reject H0** |

**Answer: Yes.** The proportion of years with an above-median U.S. export
share was significantly higher under Uribe (7 of 9 years) than under Santos
(1 of 7 years). The U.S. share itself also stepped down: it stayed near
40% through most of Uribe and then declined through Santos, reaching the
sample low of 25.9% in 2014.

> **Caveats.** (1) The units are 16 calendar years, so samples are small
> (`n_U = 9`, `n_S = 7`). Expected counts under H0 are 4.5 and 3.5; the
> usual “≥ 5” rule of thumb for the normal approximation is slightly
> missed for Santos. Fisher's exact test, which does not rely on that
> approximation, still rejects H0 (`p = 0.041`). (2) Years are treated as
> independent Bernoulli trials. Adjacent years can be serially correlated,
> which the z-test does not model. (3) The Uribe/Santos windows follow the
> specified calendar years, not exact inauguration dates (Uribe took office
> in August 2002; Santos in August 2010).

![U.S. export share, Uribe vs Santos](us_export_share_proportion.png)

## Reproduce

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python us_export_share_proportion_test.py
```

To rebuild the tidy extract from the original DANE `.xls`:

```bash
python us_export_share_proportion_test.py /path/to/anex-EXPORTACIONES-SerieHistorica1970-jun2026.xls
```

Outputs:

- `us_export_share_proportion.png` — annual U.S. share vs the combined median, plus the 2 × 2 year counts.
- `data/us_export_share_2002_2017.csv` — classified annual series.
- `run_output.txt` — captured console output of the last run.
