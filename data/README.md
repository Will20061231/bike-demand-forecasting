# Data provenance

This project uses the UCI **Bike Sharing** dataset by Hadi Fanaee-T.

- Source: https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset
- DOI: https://doi.org/10.24432/C5W894
- Direct archive: https://archive.ics.uci.edu/static/public/275/bike%2Bsharing%2Bdataset.zip
- License: Creative Commons Attribution 4.0 International (CC BY 4.0)

The training pipeline records the downloaded archive SHA-256 and a structured
data audit. The columns `casual` and `registered` are prohibited model inputs
because `casual + registered == cnt`; using them would leak the target.
