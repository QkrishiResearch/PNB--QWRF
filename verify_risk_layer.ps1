$ErrorActionPreference = "Stop"
$PSNativeCommandUseErrorActionPreference = $false
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root
$script:failed = $false
$script:r5Skipped = $false
$pythonCmd = if (Test-Path ".venv\Scripts\python.exe") { (Resolve-Path ".venv\Scripts\python.exe").Path } else { "python" }

function Pass($message) { Write-Host "PASS: $message" -ForegroundColor Green }
function Fail($message) { Write-Host "FAIL: $message" -ForegroundColor Red; $script:failed = $true }

# 1) Required inputs
$requiredInputs = @(
    "synthetic_training_dataset\synthetic_training_config_v5.json",
    "synthetic_training_dataset\generate_training_dataset.py",
    "weather_feature_engineering\weather_anomalies_v1.csv",
    "yield_feature_engineering\yield_anomalies_v1.csv",
    "address_expansion\pincode_reference_v1.csv",
    "District Climate Zonal Clustering\district_zone_map_v1.csv",
    "risk_layer\trained_risk_score.py"
)
foreach ($p in $requiredInputs) {
    if (-not (Test-Path $p)) { Fail "missing required input $p" } else { Pass "input present $p" }
}

# 2) Tests
try {
    $prev = $ErrorActionPreference; $ErrorActionPreference = "Continue"
    & $pythonCmd -m pytest risk_layer/tests synthetic_portfolio/tests synthetic_training_dataset/tests -q 2>&1 | ForEach-Object { $_.ToString() }
    $ErrorActionPreference = $prev
    if ($LASTEXITCODE -ne 0) { Fail "tests failed" } else { Pass "tests passed" }
} catch {
    Fail "test execution error: $($_.Exception.Message)"
}

# 3) Generate v5 dataset (deterministic, synthetic/public only)
$train = "financial_train_test_data\v5\synthetic_training_v5_train.csv"
$test = "financial_train_test_data\v5\synthetic_training_v5_test.csv"
try {
    $prev = $ErrorActionPreference; $ErrorActionPreference = "Continue"
    & $pythonCmd synthetic_training_dataset\generate_training_dataset.py --config synthetic_training_dataset\synthetic_training_config_v5.json --weather-loyo weather_feature_engineering\weather_anomalies_v1.csv --yield-loyo yield_feature_engineering\yield_anomalies_v1.csv --pincode-reference address_expansion\pincode_reference_v1.csv --zone-map "District Climate Zonal Clustering\district_zone_map_v1.csv" --report-dir synthetic_training_dataset 2>&1 | ForEach-Object { $_.ToString() }
    $ErrorActionPreference = $prev
    if ($LASTEXITCODE -ne 0) { Fail "v5 dataset generation failed" } else { Pass "v5 dataset generated" }
} catch {
    Fail "v5 dataset generation error: $($_.Exception.Message)"
}

if ((Test-Path $train) -and (Test-Path $test)) {
    # 4) Run R1 exposure aggregation on generated synthetic test portfolio, then pass to R5
    $exposureOut = "risk_layer\outputs"
    try {
        $env:QWRF_PSEUDONYM_KEY = if ($env:QWRF_PSEUDONYM_KEY) { $env:QWRF_PSEUDONYM_KEY } else { "verify-risk-layer-local-key-2026" }
        $prev = $ErrorActionPreference; $ErrorActionPreference = "Continue"
        & $pythonCmd -c @"
import pandas as pd, os
from risk_layer.exposure_aggregation import aggregate_exposure
# Build a portfolio-shaped input from v5 train+test splits (synthetic/public only) so R1 join covers scored accounts.
train = pd.read_csv(r'$train')
test = pd.read_csv(r'$test')
cols = ['account number','pincode','branch ID','agri sector','balance outstanding']
for name, df in [('train', train), ('test', test)]:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise SystemExit(f'missing portfolio columns in v5 {name}: {missing}')
portfolio = pd.concat([train[cols], test[cols]], ignore_index=True)
portfolio_path = r'risk_layer\outputs\_tmp_portfolio_for_r1.csv'
os.makedirs(r'risk_layer\outputs', exist_ok=True)
portfolio.to_csv(portfolio_path, index=False)
res = aggregate_exposure(portfolio_path, r'address_expansion\pincode_reference_v1.csv', r'risk_layer\outputs')
print('r1_rows', res['portfolio_rows'])
"@ 2>&1 | ForEach-Object { $_.ToString() }
        $ErrorActionPreference = $prev
        if ($LASTEXITCODE -ne 0) { Fail "R1 exposure aggregation failed" } else { Pass "R1 exposure aggregation executed" }
    } catch {
        Fail "R1 exposure aggregation error: $($_.Exception.Message)"
    }

    $exposureCsv = "risk_layer\outputs\exposure_by_account_v1.csv"
    if (-not (Test-Path $exposureCsv)) { Fail "missing R1 account-level exposure output $exposureCsv" } else { Pass "R1 account-level exposure output present" }

    # 5) Run R5 pipeline with R1 exposure
    try {
        $prev = $ErrorActionPreference; $ErrorActionPreference = "Continue"
        & $pythonCmd -c "from risk_layer.trained_risk_score import run_risk_pipeline; r=run_risk_pipeline(r'$train', r'$test', exposure_path=r'$exposureCsv', output_dir='risk_layer/outputs'); print('rows', len(r['account_scores'])); print('features', len(r['features']))" 2>&1 | ForEach-Object { $_.ToString() }
        $ErrorActionPreference = $prev
        if ($LASTEXITCODE -ne 0) { Fail "R5 pipeline failed" } else { Pass "R5 pipeline executed with R1 exposure" }
    } catch {
        Fail "R5 pipeline execution error: $($_.Exception.Message)"
    }

    # 6) Validate outputs
    $required = @(
        "risk_layer\outputs\risk_scores_by_account_v1.csv",
        "risk_layer\outputs\risk_summary_by_group_v1.csv",
        "risk_layer\outputs\risk_score_config_v1.json",
        "risk_layer\outputs\risk_model_metrics_v1.json",
        "risk_layer\outputs\risk_model_baseline_comparison_v1.csv",
        "risk_layer\outputs\exposure_by_account_v1.csv"
    )
    foreach ($path in $required) {
        if (-not (Test-Path $path)) { Fail "missing output $path" } else { Pass "output present $path" }
    }

    if (Test-Path "risk_layer\outputs\risk_scores_by_account_v1.csv") {
        try {
            $prev = $ErrorActionPreference; $ErrorActionPreference = "Continue"
            & $pythonCmd -c @"
import json, pandas as pd
d=pd.read_csv('risk_layer/outputs/risk_scores_by_account_v1.csv')
cfg=json.load(open('risk_layer/outputs/risk_score_config_v1.json'))
assert len(d)>0, 'no account rows'
assert d['risk_score'].between(0,100).all(), 'risk_score out of range'
assert set(d['priority_class'].dropna()) <= {'Low','Medium','High','Critical'}, 'invalid priority class'
for col in ['account_ref','risk_score','priority_class','predicted_stress_probability','contributions','contribution_method','exposure']:
    assert col in d.columns, f'missing {col}'
assert d['account_ref'].isna().sum()==0 and (d['account_ref'].astype(str).str.strip()=='').sum()==0, 'missing account_ref'
assert d['account_ref'].duplicated().sum()==0, 'duplicate account_ref'
# exposure must be present (R1 joined) and not silently zero-filled from missing
assert d['exposure'].notna().all(), 'missing exposure after join'
# contributions must be meaningful (not empty dict)
contribs = d['contributions'].astype(str)
assert not (contribs == '{}').any(), 'empty contributions emitted'
parsed = [json.loads(x) for x in contribs.head(min(20,len(d)))]
assert all(isinstance(x, dict) and len(x) > 0 for x in parsed), 'invalid contribution payloads'
# selected model rationale recorded
assert cfg.get('model_selection',{}).get('test_set_used_for_selection') is False, 'test-set model selection forbidden'
assert cfg.get('contribution_method') and cfg.get('contribution_method') != 'unavailable', 'contribution method missing'
# feature list must include exposure when R1 supplied
assert 'outstanding_exposure' in cfg.get('feature_list',[]), 'R1 exposure not in feature list'
text=' '.join([c.lower() for c in d.columns])
forbidden=['customer name','customer_name','borrowers address','borrowers_address','account number','account_number','pincode','customer id','customer_id']
for f in forbidden:
    assert f.lower() not in text, f'forbidden column {f}'
print('account rows', len(d))
"@ 2>&1 | ForEach-Object { $_.ToString() }
            $ErrorActionPreference = $prev
            if ($LASTEXITCODE -ne 0) { Fail "account score validation failed" } else { Pass "account score validation passed" }
        } catch {
            Fail "account score validation error: $($_.Exception.Message)"
        }
    }

    # cleanup only temp portfolio created by this script
    if (Test-Path "risk_layer\outputs\_tmp_portfolio_for_r1.csv") { Remove-Item "risk_layer\outputs\_tmp_portfolio_for_r1.csv" -Force -ErrorAction SilentlyContinue }
    # cleanup generated artifacts created by this verification run (known paths only)
    $generatedV5 = @(
        "financial_train_test_data\v5\synthetic_training_v5_train.csv",
        "financial_train_test_data\v5\synthetic_training_v5_test.csv",
        "financial_train_test_data\v5\Financial_data_PNB_SYNTHETIC_train.csv",
        "financial_train_test_data\v5\Financial_data_PNB_SYNTHETIC_test.csv",
        "financial_train_test_data\v5\synthetic_training_v5_data_dictionary.csv"
    )
    foreach ($g in $generatedV5) { if (Test-Path $g) { Remove-Item $g -Force -ErrorAction SilentlyContinue } }
    if (Test-Path "financial_train_test_data\v5") {
        $remaining = @(Get-ChildItem "financial_train_test_data\v5" -Force -ErrorAction SilentlyContinue)
        if ($remaining.Count -eq 0) { Remove-Item "financial_train_test_data\v5" -Force -ErrorAction SilentlyContinue }
    }
    $generatedOutputs = @(
        "risk_layer\outputs\risk_scores_by_account_v1.csv",
        "risk_layer\outputs\risk_summary_by_group_v1.csv",
        "risk_layer\outputs\risk_score_config_v1.json",
        "risk_layer\outputs\risk_model_metrics_v1.json",
        "risk_layer\outputs\risk_model_baseline_comparison_v1.csv",
        "risk_layer\outputs\risk_model_baseline_comparison_v1.json",
        "risk_layer\outputs\exposure_by_account_v1.csv",
        "risk_layer\outputs\exposure_by_district_sector_v1.csv",
        "risk_layer\outputs\exposure_by_branch_v1.csv",
        "risk_layer\outputs\exposure_by_district_v1.csv",
        "risk_layer\outputs\exposure_reconciliation_v1.csv",
        "risk_layer\outputs\exposure_aggregation_excluded_v1.csv",
        "risk_layer\outputs\_tmp_portfolio_for_r1.csv"
    )
    foreach ($g in $generatedOutputs) { if (Test-Path $g) { Remove-Item $g -Force -ErrorAction SilentlyContinue } }
    if (Test-Path "risk_layer\outputs") {
        $remainingOut = @(Get-ChildItem "risk_layer\outputs" -Force -ErrorAction SilentlyContinue)
        if ($remainingOut.Count -eq 0) { Remove-Item "risk_layer\outputs" -Force -ErrorAction SilentlyContinue }
    }
} else {
    $script:r5Skipped = $true
    Write-Host "SKIP: R5 pipeline (v5 synthetic inputs are unavailable)" -ForegroundColor Yellow
}

if ($script:failed) {
    Write-Host "VERIFICATION: FAIL" -ForegroundColor Red
    exit 1
}
if ($script:r5Skipped) {
    Write-Host "VERIFICATION: INCOMPLETE (R5 pipeline skipped: v5 synthetic inputs unavailable)" -ForegroundColor Yellow
    exit 2
}
Write-Host "VERIFICATION: PASS" -ForegroundColor Green
exit 0
