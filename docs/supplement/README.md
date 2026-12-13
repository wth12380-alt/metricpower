# Repository-hosted supplementary material

Wu T, Sebro RA, Zhang X. *Sample Size and Power Calculations for Artificial Intelligence / Machine Learning Studies.*

The journal supplement contains Appendix S2 (statistical methods) and Tables S2a and S2b
(type I error and power at the calculated and at the finite-sample calibrated sample sizes).
The remaining supplementary tables are hosted here, in the formatted document and as CSV files.

| File | Content |
|---|---|
| `metricpower_supplementary_tables_S1_S3_S4.pdf` (and `.docx`) | Table S1, Table S3 (a, b), Table S4 and the supplemental references S1–S134 cited in Table S1 |
| `Table_S1_metric_catalogue.csv` | Table S1. The 82 metrics by problem category: definition, original reference, per-unit variance V, sample-size formula, variance reference and existing software |
| `Table_S1_notation.csv` | Symbols used in Table S1 |
| `Table_S3a_variance_ratio.csv` | Table S3(a). Ratio of the empirical to the analytic variance at n = 25 to 5,000 |
| `Table_S3b_wald_coverage.csv` | Table S3(b). Coverage of the 95% Wald confidence interval at n = 25 to 5,000 |
| `Table_S4_data_generating_process.csv` | Table S4. Data-generating process, parameters and true metric value used in the simulation studies (Tables S2a, S2b and S3) |

The CSV files are plain-text exports of the table cells. Subscripts, superscripts and bold
marking are lost in the CSV export, so the PDF is the reference version for formulas and for the
entries flagged as outside the Monte Carlo band.

The scripts and raw outputs behind these tables are in [`../../validation/`](../../validation/):
`small_sample_all.R` → `small_sample_all.csv`, `small_sample_ratio.csv`, `small_sample_coverage.csv` (Table S3);
`oc_catalogue.R` and `operating_characteristics.R` → `operating_characteristics.csv` (Tables S2a, S2b and S4);
`exact_oc.R`, `exact_enum.R` → `exact_oc.csv` (finite-sample calibration, Tables S2a and S2b).
