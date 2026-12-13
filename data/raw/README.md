# FRED-MD vintages (not committed)

This folder holds FRED-MD monthly vintage CSVs. They are not committed to git (see `.gitignore`):
each teammate downloads the same file, and every run records the file's SHA-256 so we can check
that we all used identical data.

## Where to download

1. Go to the FRED-MD page maintained by Michael McCracken at the St. Louis Fed:
   <https://www.stlouisfed.org/research/economists/mccracken/fred-databases>
2. Under **FRED-MD → Monthly**, download either the current vintage or a specific month
   (recent months are listed individually; older ones are in the "historical vintages" zip files).
3. The appendix with series descriptions, groups and tcodes ("FRED-MD Appendix") is on the same
   page. A copy is committed in `data/metadata/FRED-MD Appendix/` and is used for every vintage;
   `data/metadata/fredmd_series.csv` is built from it.

## Naming rule

Save the file here as

```
data/raw/fred-md-YYYY-MM.csv
```

where `YYYY-MM` is the **vintage month** (the month the file was published), not the last data
month. Example: the November 2026 vintage (`2026-11-md.csv` or `current.csv` on the website)
becomes `data/raw/fred-md-2026-11.csv`.

Do not edit the file. If you need a different vintage, add it next to the old one and point
`data.vintage` in your experiment YAML at it.

## Expected format

Standard McCracken–Ng layout:

- row 0: header, `sasdate` followed by the series mnemonics;
- row 1: the transformation codes, first cell `Transform:`;
- row 2 onwards: data, dates written as `M/D/YYYY` (first day of each month).

The loader (`fredpipe.data.load.load_vintage`) checks this layout and fails loudly if it differs.
