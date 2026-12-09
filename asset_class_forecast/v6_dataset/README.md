# `v6` Synthetic Crop-Loan Dataset (`issue_72/v6_dataset/`)

> **Notice:** `SYNTHETIC — not PNB data.` Seed `2026`. Preserved in `issue_72/` alongside `v7_dataset/` for direct parity with `v5` benchmarks.

---

## 1. Overview & Design
- **Portfolio Scope (`11,000` Accounts, `45` Columns):** `100%` `Crop Production` (`facility type = Kisan Credit Card`, `scheme code = KCC02`) across `13` Andhra Pradesh districts (`district_code` `502`–`523`).
- **Out-of-Time Split:**
  - `Train` (`2015–2017`): **`10,004` rows** (`3,333` / `3,334` / `3,333`)
  - `Test` (`2018–2019`): **`996` rows** (`500` / `496` — exact `0` customer overlap with `Train`)
- **District Top-4 Area-Weighted Crop Allocation:** Computed strictly from `2015–2017` cultivated area in `crop_long_v1.csv`, allocating loan accounts proportionally across each district's Top-4 non-aggregate crops (`9` distinct crops overall: `rice` `5,740`, `groundnut` `1,602`, `cotton` `1,294`, `chickpea` `922`, `maize` `507`, `pigeonpea` `435`, `sugarcane` `360`, `finger_millet` `103`, `sesamum` `37`).
- **Crop-Specific Weather Sensitivity:** Uses `12` seasonal weather anomaly z-scores across `kharif`, `ne`, and `annual_crop` with per-crop weights (`crop_weather_stress_rules`), ensuring different crops in the same district-year receive distinct stress levels.
- **Target (`asset class`):** `Standard` (`~30%`), `SMA 0` (`~20%`), `SMA 1` (`~18%`), `SMA 2` (`~16%`), `NPA` (`~16%`), generated with `signal_variance_share = 0.9608` and `noise_sd = 0.25`.

---

## 2. Files in This Folder

### Scripts & Config
| File | Role |
|---|---|
| `generate_v6.py` | Reproducible `v6` generator (top-4 crop allocation, weather stress, 3-field insurance, risk ranking) |
| `synthetic_training_config_v6.json` | Seed (`2026`), split sizes, crop sensitivity weights, and asset-class shares |
| `verify_v6.py` | Structural, crop-allocation, customer-disjointness, and baseline `HistGradientBoostingClassifier` checks |

### Deliverables (`results/`)
| File | Rows × Cols | Description |
|---|---:|---|
| `synthetic_training_v6_train.csv` | `10,004 × 45` | Full modelling training matrix (`2015–2017`) |
| `synthetic_training_v6_test.csv` | `996 × 45` | Full modelling out-of-time test matrix (`2018–2019`) |
| `Financial_data_PNB_SYNTHETIC_train.csv` | `10,004 × 23` | Official 23-column PNB extract layout (`20` loan + `3` insurance fields) — train split |
| `Financial_data_PNB_SYNTHETIC_test.csv` | `996 × 23` | Official 23-column PNB extract layout — test split |
| `synthetic_training_v6_data_dictionary.csv` | `45` fields | Column roles (`feature`, `identifier_exclude`, `leakage_exclude`, `target`) |
| `district_top4_crop_allocation_v6.csv` | `52` rows | District-wise Top-4 crop shares (`13` districts × `4` crops) |
| `synthetic_training_report_v6.csv` | `25` rows | Run metadata, SHA-256 checksums, crop counts, and class breakdown |

---

## 3. Known `LOYO` Caveat & Reproduction
- Like `v5`, `v6` sourced weather and yield z-scores from `weather_anomalies_v1.csv` and `yield_anomalies_v1.csv` (`5`-year `LOYO`), meaning `2018–2019` entered the `2015–2017` normal means/SDs. This is documented transparently in `synthetic_training_v6_data_dictionary.csv`, and resolved in [`../v7_dataset/`](../v7_dataset/).

```powershell
.venv\Scripts\python.exe issue_72\v6_dataset\verify_v6.py
```
