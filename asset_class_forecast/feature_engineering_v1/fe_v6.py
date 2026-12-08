"""Feature engineering, selection and transformation for the v6 asset-class model.
Run:  python3 -I fe_v6.py --train <v6_train.csv> --test <v6_test.csv> --out .
Rules: selection uses TRAIN years only (2015-2017) with leave-one-year-out folds inside the
train years (forward chaining is reported as an appendix check); the test file is only
transformed, never scored. Run on v7 (leak-free anomalies) via run_all.py.
"""
import argparse, json, warnings
import numpy as np, pandas as pd, joblib
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier as GB
from sklearn.metrics import f1_score, accuracy_score, log_loss
from sklearn.feature_selection import mutual_info_classif
from sklearn.inspection import permutation_importance
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
warnings.filterwarnings('ignore')
ORDER = ['Standard', 'SMA 0', 'SMA 1', 'SMA 2', 'NPA']
ap = argparse.ArgumentParser(); ap.add_argument('--train'); ap.add_argument('--test'); ap.add_argument('--out', default='.')
a = ap.parse_args()
tr = pd.read_csv(a.train); te = pd.read_csv(a.test)

# ---------- Stage 1: rule-based exclusion (documented, no data-driven choice) ----------
EXCLUDE = {
 'split':'constant / bookkeeping', 'zone':'constant (one value)', 'facility type':'constant', 'scheme code':'constant',
 'agri sector':'constant (100% Crop Production)', 'yield_anomaly_status':'constant (all calculated)',
 'branch ID':'identifier (185 levels)', 'branch name':'identifier', 'customer ID':'identifier', 'customer name':'identifier',
 'borrowers address':'identifier', 'account number':'identifier', 'pincode':'geo identifier (1,207 levels, nested in district)',
 'days_past_due':'LEAKAGE: determines the asset class one-to-one', 'overdue amount':'LEAKAGE: determined by the class',
 'asset class':'target', 'npa_flag':'target-derived', 'snapshot_year':'time index: test years never seen in training, cannot generalise',
 'district_code':'identity: only 39 district-year weather values, lets a model memorise district-year (climate_zone and circle kept as coarser geography)',
 'district_name':'same as district_code',
 'reporting_date':'raw date: used only to derive features', 'account open date':'raw date: loan_age_days already given',
 'insurance_start_date':'raw date: used only to derive features', 'insurance_end_date':'raw date: used only to derive features',
 'balance outstanding':'state at the reporting date; excluded by the Issue #72 feature rule (see FORBIDDEN_COLS in the tests), with its derivatives log_balance and utilisation, not left to redundancy pruning'}

# ---------- Stage 2: engineered candidates ----------
CROP_GROUP = {'rice':'cereal','maize':'cereal','finger_millet':'cereal','pearl_millet':'cereal','rabi_sorghum':'cereal',
              'pigeonpea':'pulse','chickpea':'pulse','groundnut':'oilseed','sesamum':'oilseed','sunflower':'oilseed',
              'cotton':'fibre','sugarcane':'sugar'}
# weather window per crop from the (user-supplied, unverified) crop calendar; rain z only exists for kharif/annual_crop
WIN_RAIN = {c:'wx_kharif__rain_sum_z' for c in CROP_GROUP}; WIN_RAIN.update(chickpea='wx_annual_crop__rain_sum_z', sugarcane='wx_annual_crop__rain_sum_z')
WIN_TMAX = {c:'wx_kharif__tmax_mean_z' for c in CROP_GROUP}; WIN_TMAX.update(chickpea='wx_ne__tmax_mean_z', rabi_sorghum='wx_ne__tmax_mean_z', sugarcane='wx_annual_crop__tmax_mean_z')
def build(d):
    d = d.copy()
    rep = pd.to_datetime(d.reporting_date); s = pd.to_datetime(d.insurance_start_date); e = pd.to_datetime(d.insurance_end_date)
    d['log_sanction'] = np.log(d['sanction amount']); d['log_balance'] = np.log(d['balance outstanding'])
    d['utilisation'] = d['balance outstanding']/d['sanction amount']; d['loan_age_years'] = d.loan_age_days/365.25
    d['insured'] = (d.crop_insurance_available=='Y').astype(int)
    d['ins_active'] = ((rep>=s)&(rep<=e)).astype(int)
    d['ins_days_to_expiry'] = (e-rep).dt.days.where(d.insured==1)          # NaN when uninsured (structural, flagged by `insured`)
    z = d.yield_anomaly_zscore
    d['yield_shortfall'] = (-z).clip(lower=0); d['yield_surplus'] = z.clip(lower=0)
    d['shortfall_x_insured'] = d.yield_shortfall*d.insured
    d['heat_idx_kharif'] = d[['wx_kharif__tmax_mean_z','wx_kharif__tmin_mean_z','wx_kharif__hot_days_z']].mean(axis=1)
    d['rain_deficit_kharif'] = (-d['wx_kharif__rain_sum_z']).clip(lower=0)
    d['wet_extreme_kharif'] = d['wx_kharif__max_5day_rain_z']
    d['ne_heat_idx'] = d[['wx_ne__tmax_mean_z','wx_ne__hot_days_z']].mean(axis=1)   # NaN only if both missing
    d['crop_win_rain_z'] = [r[WIN_RAIN[c]] for c,(_,r) in zip(d.crop, d.iterrows())]
    d['crop_win_tmax_z'] = [r[WIN_TMAX[c]] for c,(_,r) in zip(d.crop, d.iterrows())]
    d['crop_group'] = d.crop.map(CROP_GROUP)
    d['crop_model'] = d.crop.where(~d.crop.isin(['sesamum','finger_millet']), 'minor_other')
    return d
trb, teb = build(tr), build(te)
y_all = tr['asset class'].map(ORDER.index).values; yr = tr.snapshot_year.values

WX = [c for c in tr.columns if c.startswith('wx_')]
BLOCKS = {
 'loan_raw':['sanction amount','rate_of_interest' if 'rate_of_interest' in tr else 'rate of interest','loan_age_days'],
 'loan_eng':['log_sanction','loan_age_years','rate of interest'],
 'ins_raw':['insured'], 'ins_eng':['ins_active','ins_days_to_expiry'],
 'yield_raw':['yield_anomaly_zscore'], 'yield_eng':['yield_shortfall','yield_surplus','shortfall_x_insured'],
 'wx_raw':WX, 'wx_comp':['heat_idx_kharif','rain_deficit_kharif','wet_extreme_kharif','ne_heat_idx','crop_win_rain_z','crop_win_tmax_z'],
 'geo':['climate_zone','circle'], 'crop_raw':['crop'], 'crop_eng':['crop_group','crop_model']}
# balance outstanding and its derivatives (log_balance, utilisation) are excluded by rule, see EXCLUDE
BLOCKS['loan_raw'] = ['sanction amount','rate of interest','loan_age_days']
CATS = {'climate_zone','circle','crop','crop_group','crop_model'}

def prep(df, cols):
    X = df[cols].copy()
    for c in cols:
        if c in CATS: X[c] = pd.Categorical(X[c], categories=sorted(trb[c].dropna().unique()))
    return X
# Shallow, heavily regularised trees: with only 39 district-year weather values a deep model memorises district-years
def model(): return GB(max_iter=40, learning_rate=0.05, max_depth=2, l2_regularization=10.0, min_samples_leaf=200, random_state=0, categorical_features='from_dtype')
# Selection scheme: leave-one-year-out across the three TRAIN years (2 years to fit, 1 to validate). Test years are never used.
# Forward-chaining (fit 2015 -> predict 2016; fit 2015-16 -> predict 2017) is reported in the appendix: it leaves 13-26 weather points and cannot learn weather at all.
FOLDS = [([2016,2017],2015), ([2015,2017],2016), ([2015,2016],2017)]
FWD = [([2015],2016), ([2015,2016],2017)]
PRIOR = float(-(np.bincount(y_all, minlength=5)/len(y_all) * np.log(np.bincount(y_all, minlength=5)/len(y_all))).sum())
def evaluate(cols, folds=None):
    res = []
    for tri, v in (folds or FOLDS):
        mtr = np.isin(yr, tri); mv = yr==v
        m = model().fit(prep(trb[mtr], cols), y_all[mtr]); P = m.predict_proba(prep(trb[mv], cols)); pr = P.argmax(1)
        res.append((f1_score(y_all[mv], pr, average='macro'), accuracy_score(y_all[mv], pr), log_loss(y_all[mv], P, labels=range(5))))
    return np.array(res)

# ---------- Stage 3: block-wise forward selection on validation folds ----------
def cols_of(blocks): return [c for b in blocks for c in BLOCKS[b]]
base = ['loan_raw','ins_raw','yield_raw','wx_raw','geo','crop_raw']
rows = []; cur = list(base); r0 = evaluate(cols_of(cur))
rows.append(dict(step='E0 baseline (raw features)', blocks='+'.join(cur), fold_ll_2015=r0[0,2], fold_ll_2016=r0[1,2], fold_ll_2017=r0[2,2], mean_f1=r0[:,0].mean(), mean_acc=r0[:,1].mean(), mean_logloss=r0[:,2].mean(), decision='start'))
best = r0
def test_block(name, add=None, remove=None, parsimony=False):
    global cur, best
    cand = [b for b in cur if b not in (remove or [])] + ([add] if add else [])
    r = evaluate(cols_of(cand))
    if parsimony:   # fewer features accepted if the validation log-loss is not worse (39 district-year weather points support ~8 weather predictors at 5 per predictor)
        ok = (r[:,2].mean() <= best[:,2].mean()+0.002) and (r[:,0].mean() >= best[:,0].mean()-0.005)
    else:
        ok = (r[:,2].mean() < best[:,2].mean()) and ((r[:,2] < best[:,2]).sum() >= 2) and (r[:,0].mean() >= best[:,0].mean()-0.005)
    rows.append(dict(step=name, blocks='+'.join(cand), fold_ll_2015=r[0,2], fold_ll_2016=r[1,2], fold_ll_2017=r[2,2], mean_f1=r[:,0].mean(), mean_acc=r[:,1].mean(), mean_logloss=r[:,2].mean(), decision='ADOPT' if ok else 'reject'))
    if ok: cur, best = cand, r
test_block('swap loan_raw -> loan_eng', 'loan_eng', ['loan_raw'])
test_block('add ins_eng', 'ins_eng')
test_block('add yield_eng', 'yield_eng')
test_block('add wx_comp', 'wx_comp')
test_block('swap crop_raw -> crop_eng', 'crop_eng', ['crop_raw'])
test_block('drop wx_raw (keep 6 composite weather features)', None, ['wx_raw'], parsimony=True)
# reference: no weather at all (reported only; weather is the project's purpose, so it is kept on domain grounds)
r_nowx = evaluate(cols_of([b for b in cur if not b.startswith('wx')]))
sel_log = pd.DataFrame(rows); sel_log.to_csv(f'{a.out}/tables/selection_steps_loyo.csv', index=False)

# ---------- ablation of the chosen set (what each block contributes) ----------
final_blocks = list(cur); abl = []; rf = evaluate(cols_of(final_blocks))
abl.append(dict(removed='(none) final set', mean_f1=rf[:,0].mean(), mean_acc=rf[:,1].mean(), mean_logloss=rf[:,2].mean()))
for b in final_blocks:
    if b == 'yield_raw': pass
    r = evaluate(cols_of([x for x in final_blocks if x != b]))
    abl.append(dict(removed=b, mean_f1=r[:,0].mean(), mean_acc=r[:,1].mean(), mean_logloss=r[:,2].mean()))
abl = pd.DataFrame(abl); abl['d_f1_vs_final']=abl.mean_f1-rf[:,0].mean(); abl['d_logloss_vs_final']=abl.mean_logloss-rf[:,2].mean()
abl.to_csv(f'{a.out}/tables/block_ablation_final_set.csv', index=False)
FINAL = cols_of(final_blocks)

# ---------- relevance tables (train years only) ----------
cand_all = sorted({c for b in BLOCKS.values() for c in b})
num_c = [c for c in cand_all if c not in CATS]
Xn = trb[num_c].copy(); med = Xn.median()
mi = mutual_info_classif(Xn.fillna(med), y_all, random_state=0)
rows = []
for c, m_ in zip(num_c, mi):
    ok = trb[c].notna()
    rows.append(dict(feature=c, missing_pct=round(100*(~ok).mean(),1), mutual_info=round(m_,4),
                     spearman_with_class_rank=round(spearmanr(trb.loc[ok,c], y_all[ok.values])[0],3), in_final=c in FINAL))
pd.DataFrame(rows).sort_values('mutual_info', ascending=False).to_csv(f'{a.out}/tables/relevance_mi_spearman_train.csv', index=False)
# permutation importance of final set on the last validation fold
pis = []
for tri, v in FOLDS:
    mtr = np.isin(yr,tri); mv = yr==v
    m = model().fit(prep(trb[mtr],FINAL), y_all[mtr])
    pis.append(permutation_importance(m, prep(trb[mv],FINAL), y_all[mv], n_repeats=8, random_state=0, scoring='neg_log_loss').importances_mean)
pis = np.array(pis)
imp = pd.DataFrame({'feature':FINAL,'perm_importance_logloss_mean':pis.mean(0),'folds_positive':(pis>0).sum(0)}).sort_values('perm_importance_logloss_mean', ascending=False)
imp.to_csv(f'{a.out}/tables/permutation_importance_final_loyo.csv', index=False)
# appendix: forward-chaining check of baseline vs final vs no-weather
fw = []
for nm, bl in [('baseline raw', base), ('final set', final_blocks), ('final without weather', [b for b in final_blocks if not b.startswith('wx')])]:
    r = evaluate(cols_of(bl), FWD); fw.append(dict(feature_set=nm, ll_fit2015_pred2016=r[0,2], ll_fit1516_pred2017=r[1,2], f1_2016=r[0,0], f1_2017=r[1,0], acc_2016=r[0,1], acc_2017=r[1,1], uniform_prior_logloss=PRIOR))
pd.DataFrame(fw).to_csv(f'{a.out}/tables/appendix_forward_chaining_check.csv', index=False)
pd.DataFrame([dict(final_set_mean_logloss=rf[:,2].mean(), no_weather_mean_logloss=r_nowx[:,2].mean(), uniform_prior_logloss=PRIOR, final_f1=rf[:,0].mean(), no_weather_f1=r_nowx[:,0].mean(), final_acc=rf[:,1].mean(), no_weather_acc=r_nowx[:,1].mean())]).to_csv(f'{a.out}/tables/weather_vs_noweather_loyo.csv', index=False)
# redundancy among final numeric features
fn = [c for c in FINAL if c not in CATS]; cm = trb[fn].corr(method='spearman')
pairs = [(i,j,cm.loc[i,j]) for k,i in enumerate(fn) for j in fn[k+1:] if abs(cm.loc[i,j])>=0.7]
pd.DataFrame(pairs, columns=['feature_a','feature_b','spearman']).sort_values('spearman', key=abs, ascending=False).to_csv(f'{a.out}/tables/redundancy_pairs_final_abs_ge_0.7.csv', index=False)
cm.to_csv(f'{a.out}/tables/final_numeric_spearman_matrix.csv')
# Stage 4: redundancy rule - of any pair with |rho| >= 0.90 drop the one with the lower mean permutation importance
pm = dict(zip(imp.feature, imp.perm_importance_logloss_mean)); DROP = []
for i, j, r_ in pairs:
    if abs(r_) >= 0.90: DROP.append(i if pm[i] < pm[j] else j)
DROP = sorted(set(DROP)); FINAL_PRE = list(FINAL); FINAL = [c for c in FINAL if c not in DROP]
rr = evaluate(FINAL)
pd.DataFrame([dict(dropped_for_redundancy=','.join(DROP), n_before=len(FINAL_PRE), n_after=len(FINAL), mean_f1_before=rf[:,0].mean(), mean_f1_after=rr[:,0].mean(), mean_logloss_before=rf[:,2].mean(), mean_logloss_after=rr[:,2].mean())]).to_csv(f'{a.out}/tables/redundancy_drop_effect.csv', index=False)

# ---------- catalogue ----------
cat = [dict(column=k, decision='EXCLUDED', reason=v) for k, v in EXCLUDE.items()]
for b, cs in BLOCKS.items():
    for c in cs:
        if not any(r['column']==c for r in cat if r['decision']!='EXCLUDED'):
            cat.append(dict(column=c, decision='SELECTED' if c in FINAL else 'candidate, not adopted', reason=f'block {b}'))
pd.DataFrame(cat).to_csv(f'{a.out}/tables/feature_catalogue.csv', index=False)

# ---------- Stage 4: transformation (fit on TRAIN only) ----------
num_f = [c for c in FINAL if c not in CATS]
skew = {c: float(trb[c].skew()) for c in num_f}
flags = [c for c in num_f if set(trb[c].dropna().unique()) <= {0,1}]
cont = [c for c in num_f if c not in flags]
pipe_lin = ColumnTransformer([
  ('cont', Pipeline([('sc', StandardScaler()), ('imp', SimpleImputer(strategy='constant', fill_value=0.0, add_indicator=True))]), cont),
  ('flag', 'passthrough', flags),
  ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), [c for c in FINAL if c in CATS])])
pipe_lin.fit(trb[FINAL])
names = pipe_lin.get_feature_names_out()
Xl_tr = pd.DataFrame(pipe_lin.transform(trb[FINAL]), columns=names); Xl_te = pd.DataFrame(pipe_lin.transform(teb[FINAL]), columns=names)
Xl_tr['asset_class']=tr['asset class'].values; Xl_tr['snapshot_year']=tr.snapshot_year.values
Xl_te['asset_class']=te['asset class'].values; Xl_te['snapshot_year']=te.snapshot_year.values
Xl_tr.to_csv(f'{a.out}/transformed_train_linear.csv', index=False); Xl_te.to_csv(f'{a.out}/transformed_test_linear.csv', index=False)
# tree matrix: raw engineered values, NaN preserved, categoricals as codes
Xt_tr = trb[FINAL].copy(); Xt_te = teb[FINAL].copy()
for c in FINAL:
    if c in CATS:
        cats = sorted(trb[c].dropna().unique()); Xt_tr[c] = pd.Categorical(Xt_tr[c], categories=cats).codes; Xt_te[c] = pd.Categorical(Xt_te[c], categories=cats).codes
Xt_tr['asset_class']=tr['asset class'].values; Xt_tr['snapshot_year']=tr.snapshot_year.values; Xt_te['asset_class']=te['asset class'].values; Xt_te['snapshot_year']=te.snapshot_year.values
Xt_tr.to_csv(f'{a.out}/transformed_train_tree.csv', index=False); Xt_te.to_csv(f'{a.out}/transformed_test_tree.csv', index=False)
joblib.dump(dict(pipeline=pipe_lin, final_features=FINAL, final_blocks=final_blocks), f'{a.out}/feature_pipeline_v6.joblib')
tf = []
for c in FINAL:
    if c in CATS: tf.append((c,'categorical','one-hot (linear); integer code (tree); unseen level -> all zeros'))
    elif c in flags: tf.append((c,'binary flag','passthrough'))
    else: tf.append((c,'continuous', f'z-score using TRAIN mean/sd (linear); raw (tree); skew={skew[c]:.2f}'+('; NaN -> 0 plus explicit missing-indicator column (linear); NaN kept (tree)' if trb[c].isna().any() else '')))
pd.DataFrame(tf, columns=['feature','type','transformation']).to_csv(f'{a.out}/tables/transformation_spec.csv', index=False)
print('FINAL blocks:', final_blocks); print('n features', len(FINAL), 'linear cols', Xl_tr.shape[1]-2)
print('prior ll',PRIOR);print(sel_log[['step','mean_f1','mean_acc','mean_logloss','decision']].round(4).to_string()); print(abl.round(4).to_string()); print(imp.round(4).to_string())
print('test check: NaN in test linear', int(Xl_te.drop(columns=['asset_class']).isna().sum().sum()))
