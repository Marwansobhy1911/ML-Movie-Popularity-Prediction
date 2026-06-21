import pandas as pd
import numpy as np
import pickle
import time
import warnings
from sklearn.metrics import (accuracy_score, classification_report,
                             f1_score, precision_score, recall_score)
from sklearn.preprocessing import StandardScaler
from scipy.sparse import hstack as sp_hstack, csr_matrix
import scipy.sparse as sp

warnings.filterwarnings('ignore')

# ════════════════════════════════════════════════════════════════
#  CUSTOM CLASSES FOR PICKLE
# ════════════════════════════════════════════════════════════════
class PreFittedVoting:
    def __init__(self, models, weights):
        self.models  = models
        self.weights = weights
    def fit(self, X, y): pass
    def predict(self, X):
        proba = sum(w * m.predict_proba(X) for m, w in zip(self.models, self.weights))
        return np.argmax(proba, axis=1)

class SGDWrapper:
    def __init__(self, m, Xtr, Xte):
        self.m = m; self._Xtr = Xtr; self._Xte = Xte
    def predict_proba(self, X):
        if X.shape[0] == self._Xtr.shape[0]: return self.m.predict_proba(self._Xtr)
        return self.m.predict_proba(self._Xte)

class FullEnsemble:
    def __init__(self, tree_models, lr_m, sgd_wrap, Xtr_comb, Xte_comb):
        self.trees = tree_models; self.lr = lr_m; self.sgd = sgd_wrap
        self.Xtr_comb = Xtr_comb; self.Xte_comb = Xte_comb
    def fit(self, X, y): return self
    def predict(self, X):
        proba = sum(m.predict_proba(X) for m in self.trees)
        lr_input = self.Xtr_comb if X.shape[0] == self.Xtr_comb.shape[0] else self.Xte_comb
        proba += self.lr.predict_proba(lr_input)
        proba += self.sgd.predict_proba(X)
        proba /= (len(self.trees) + 2)
        return np.argmax(proba, axis=1)


# ════════════════════════════════════════════════════════════════
#  HELPERS & PREPROCESSING
# ════════════════════════════════════════════════════════════════
def get_season(month):
    if pd.isna(month):    return 'Unknown'
    if month in [12,1,2]: return 'Winter'
    if month in [3,4,5]:  return 'Spring'
    if month in [6,7,8]:  return 'Summer'
    return 'Fall'

def wr(vc, va, m, C):
    return (vc/(vc+m+1e-8))*va + (m/(vc+m+1e-8))*C

def section(title):
    bar = '═'*66
    print(f"\n{bar}\n  {title}\n{bar}")

def tick(msg): print(f"  ✔  {msg}")
def warn(msg): print(f"  ⚠  {msg}")

def preprocess_ms2(df_raw, pipeline):
    df = df_raw.copy()

    df['runtime'] = df['runtime'].clip(0,600).replace(0,np.nan) if 'runtime' in df.columns else np.nan
    df['revenue'] = df['revenue'].clip(0).replace(0,np.nan)     if 'revenue' in df.columns else np.nan
    df['budget']  = df['budget'].clip(0).replace(0,np.nan)      if 'budget'  in df.columns else np.nan
    df['budget_missing']  = df['budget'].isna().astype(int)  if 'budget'  in df.columns else 0
    df['revenue_missing'] = df['revenue'].isna().astype(int) if 'revenue' in df.columns else 0
    df['runtime_missing'] = df['runtime'].isna().astype(int) if 'runtime' in df.columns else 0

    for c in ['tagline','overview','backdrop_path','poster_path','homepage','title','original_title']:
        df[c] = df[c].fillna('').astype(str).str.strip() if c in df.columns else ''

    df['original_language'] = (df['original_language'].fillna('unknown')
                                .astype(str).str.lower().str.strip()
                                if 'original_language' in df.columns else 'unknown')

    for c in ['genres','spoken_languages','production_companies','production_countries']:
        df[c] = df[c].fillna('') if c in df.columns else ''

    df['genres_list']    = df['genres'].str.split(',').apply(lambda x: [i.strip() for i in x if i.strip()])
    df['languages_list'] = df['spoken_languages'].str.split(',').apply(lambda x: [i.strip() for i in x if i.strip()])
    df['companies_list'] = df['production_companies'].str.split(',').apply(lambda x: [i.strip() for i in x if i.strip()])
    df['countries_list'] = df['production_countries'].str.split(',').apply(lambda x: [i.strip() for i in x if i.strip()])

    df['release_date'] = pd.to_datetime(df['release_date'], errors='coerce') if 'release_date' in df.columns else pd.NaT
    df['adult']      = (df['adult'].astype(str).str.lower().map({'true':1,'false':0}).fillna(0).astype(int)
                        if 'adult' in df.columns else 0)
    df['theatrical'] = (df['theatrical'].fillna(False).astype(bool).astype(int)
                        if 'theatrical' in df.columns else 0)
    df['status']  = df['status'].fillna('Unknown').astype(str).str.strip()  if 'status'  in df.columns else 'Unknown'
    df['quality'] = df['quality'].fillna('real_uncertain').astype(str).str.strip() if 'quality' in df.columns else 'real_uncertain'

    df['genre_count']      = df['genres_list'].apply(len)
    df['language_count']   = df['languages_list'].apply(len)
    df['company_count']    = df['companies_list'].apply(len)
    df['country_count']    = df['countries_list'].apply(len)
    df['is_international'] = (df['language_count'] > 1).astype(int)
    df['is_coproduction']  = (df['country_count']  > 1).astype(int)
    df['is_english']       = (df['spoken_languages'].str.contains('English', case=False, na=False).astype(int)
                               if 'spoken_languages' in df.columns else 0)

    MAJORS = pipeline.get('major_studios',
        'Warner Bros|Universal|Walt Disney|Paramount|Sony|Columbia|20th Century|Netflix|Amazon')
    if isinstance(MAJORS, list): MAJORS = '|'.join(MAJORS)
    df['is_major_studio'] = (df['production_companies'].str.contains(MAJORS, case=False, na=False).astype(int)
                              if 'production_companies' in df.columns else 0)

    df['release_year']   = df['release_date'].dt.year  if 'release_date' in df.columns else np.nan
    df['release_month']  = df['release_date'].dt.month if 'release_date' in df.columns else np.nan
    df['release_season'] = df['release_month'].apply(get_season)
    df['release_era']    = pd.cut(
        df['release_year'].fillna(0),
        bins=[0,1950,1970,1990,2000,2010,2020,2030],
        labels=['Pre-1950','1950s-60s','1970s-80s','1990s','2000s','2010s','2020s']
    ).astype(str)

    df['log_budget']     = np.log1p(df['budget'].fillna(0))
    df['log_revenue']    = np.log1p(df['revenue'].fillna(0))
    df['log_vote_count'] = np.log1p(df['vote_count'].fillna(0)) if 'vote_count' in df.columns else 0

    df['budget_x_major']  = df['log_budget']  * df['is_major_studio']
    df['revenue_x_major'] = df['log_revenue'] * df['is_major_studio']
    df['budget_x_eng']    = df['log_budget']  * df['is_english']
    df['vote_x_major']    = df['log_vote_count'] * df['is_major_studio']
    df['vote_x_english']  = df['log_vote_count'] * df['is_english']

    QMAP = pipeline.get('quality_map',
        {'spam_uncertain':0,'stub_uncertain':1,'stub_legitimate':2,
         'real_uncertain':3,'real_likely':4,'real_confident':5})
    df['quality_encoded'] = df['quality'].map(QMAP).fillna(0).astype(int)
    df['quality_x_vote']  = df['log_vote_count'] * df['quality_encoded']

    df['overview_word_count'] = df['overview'].str.split().str.len().fillna(0)
    df['has_tagline']  = (df['tagline'].str.strip()     != '').astype(int)
    df['has_homepage'] = (df['homepage'].str.strip()    != '').astype(int)
    df['has_poster']   = (df['poster_path'].str.strip() != '').astype(int)
    df['title_word_count']   = df['title'].str.split().str.len().fillna(0).astype(int)
    df['title_char_count']   = df['title'].str.len().fillna(0).astype(int)
    df['tagline_word_count'] = df['tagline'].str.split().str.len().fillna(0).astype(int)

    overview_col = df['overview'].copy()
    tagline_col  = df['tagline'].copy()
    lang_col     = df['original_language'].copy()
    va_col = df['vote_average'].copy() if 'vote_average' in df.columns else pd.Series([0]*len(df), index=df.index)
    vc_col = df['vote_count'].copy()   if 'vote_count'   in df.columns else pd.Series([0]*len(df), index=df.index)

    for g in pipeline['top_genres']:
        df[f"genre_{g.lower().replace(' ','_')}"] = df['genres_list'].apply(lambda x, gg=g: 1 if gg in x else 0)
    df.drop(columns=['genres_list'], inplace=True)

    df['release_year'] = df['release_year'].fillna(pipeline['year_mode'])

    emo_grp = pipeline.get('emo_grp_med', {})
    emo_glob = pipeline.get('emo_glob_med', {})
    for col in [c for c in df.columns if c.startswith('movie_')]:
        if col in emo_grp:
            df[col] = df[col].fillna(df['quality_encoded'].map(emo_grp[col])).fillna(emo_glob.get(col, 0))

    num_meds = pipeline.get('num_meds', {})
    for col in df.select_dtypes(include=[np.number]).columns:
        df[col] = df[col].fillna(num_meds.get(col, 0))

    ohe_info = pipeline.get('ohe_info', {})
    for col in ['status','release_season','release_era']:
        if col not in df.columns: continue
        info = ohe_info.get(col, {})
        cats = info.get('categories', df[col].unique().tolist())
        mode = info.get('mode', df[col].mode()[0] if len(df) > 0 else 'Unknown')
        vals = df[col].where(df[col].isin(cats), other=mode)
        dum  = pd.get_dummies(vals, prefix=col[:6])
        for cat in cats:
            dc = f"{col[:6]}_{cat}"
            if dc not in dum.columns: dum[dc] = 0
        exp = [f"{col[:6]}_{cat}" for cat in cats]
        dum = dum[[c for c in exp if c in dum.columns]]
        dum.index = df.index
        df[list(dum.columns)] = dum.values
        df.drop(columns=[col], inplace=True)

    lang_freq = pipeline.get('lang_freq', {})
    df['lang_freq'] = lang_col.map(lang_freq).fillna(0).values

    C_wr = pipeline['C_wr']
    m_wr = pipeline['m_wr']
    vat  = pipeline.get('vat_med', 6.0)
    vct  = pipeline.get('vct_med', 10.0)
    va_f = va_col.fillna(vat)
    vc_f = vc_col.fillna(vct)
    df['weighted_rating'] = wr(vc_f.values, va_f.values, m_wr, C_wr)
    df['vote_average']    = va_f.values
    df['vote_count']      = vc_f.values
    df['log_vote_count']  = np.log1p(vc_f.values)

    drop_cols = [
        'languages_list','companies_list','countries_list',
        'id','imdb_id','title','original_title','backdrop_path',
        'poster_path','homepage','tagline','overview',
        'genres','spoken_languages','production_companies','production_countries',
        'release_date','release_month','quality','original_language','status',
        'popularity','log_popularity','popularityLevel','budget','revenue'
    ]
    df.drop(columns=[c for c in drop_cols if c in df.columns], inplace=True)
    df = df.select_dtypes(include=[np.number])

    feature_cols = pipeline['feature_columns']
    for fc in feature_cols:
        if fc not in df.columns: df[fc] = 0
    df = df[feature_cols].fillna(0)

    scaler = pipeline['scaler']
    X_sc   = scaler.transform(df).astype(np.float32)

    tfidf     = pipeline['tfidf']
    tfidf_tag = pipeline['tfidf_tag']
    X_tf      = tfidf.transform(overview_col.fillna('')).astype(np.float32)
    X_tf_tag  = tfidf_tag.transform(tagline_col.fillna('')).astype(np.float32)

    X_combined = sp_hstack([csr_matrix(X_sc), X_tf, X_tf_tag]).astype(np.float32)

    return X_sc, X_combined

# ════════════════════════════════════════════════════════════════
#  MAIN SCRIPT
# ════════════════════════════════════════════════════════════════
def main():
    import argparse
    parser = argparse.ArgumentParser(description="MS2 Test Script — Classification")
    parser.add_argument('--data',     default='test_data.csv',       help='Path to test CSV')
    parser.add_argument('--pipeline', default='MS2_pipeline.pkl',    help='Path to MS2 pipeline pkl')
    parser.add_argument('--output',   default='ms2_predictions.csv', help='Output CSV path')
    args = parser.parse_args()

    section("MS2 TEST — LOADING")
    t0 = time.time()

    tick(f"Loading pipeline: {args.pipeline}")
    with open(args.pipeline, 'rb') as f:
        pipeline = pickle.load(f)
    le          = pipeline['label_encoder']
    class_names = pipeline['class_names']
    tick(f"Pipeline loaded ✓  |  Classes: {class_names}")

    tick(f"Loading data: {args.data}")
    try:
        df_raw = pd.read_csv(args.data, engine='pyarrow')
    except Exception:
        df_raw = pd.read_csv(args.data, low_memory=False)
    tick(f"Loaded {len(df_raw):,} rows × {df_raw.shape[1]} cols")

    TARGET_COL = 'popularityLevel'
    has_target = TARGET_COL in df_raw.columns
    if has_target:
        tick(f"Target '{TARGET_COL}' found → metrics will be computed")
    else:
        warn(f"Target '{TARGET_COL}' not found → metrics skipped")

    before = len(df_raw)
    df_raw = df_raw[df_raw.get('quality', pd.Series(['real_confident']*len(df_raw))) != 'spam_confident'].copy() \
        if 'quality' in df_raw.columns else df_raw
    df_raw = df_raw[df_raw.get('status', pd.Series(['Released']*len(df_raw))) == 'Released'].copy() \
        if 'status' in df_raw.columns else df_raw
    tick(f"After filtering: {len(df_raw):,} rows (removed {before-len(df_raw):,})")

    if has_target:
        VALID = {'Very Low','Low','Medium','High'}
        y_actual_str = df_raw[TARGET_COL].astype(str).str.strip()
        valid_mask   = y_actual_str.isin(VALID)
        if not valid_mask.all():
            warn(f"Dropping {(~valid_mask).sum()} rows with invalid target values")
            df_raw    = df_raw[valid_mask].copy()
            y_actual_str = y_actual_str[valid_mask]
        y_actual = le.transform(y_actual_str)

    titles = df_raw['title'].values if 'title' in df_raw.columns else [f"Movie_{i}" for i in range(len(df_raw))]

    section("MS2 TEST — PREPROCESSING")
    X_sc, X_combined = preprocess_ms2(df_raw, pipeline)
    tick(f"X_sc: {X_sc.shape}   X_combined: {X_combined.shape}")

    section("MS2 TEST — PREDICTIONS")
    models  = pipeline['models']
    results = pd.DataFrame({'title': titles})

    SPARSE_MODELS = {'lr', 'sgd', 'logistic_regression', 'stacking', 'ensemble'}

    for model_key, model_obj in models.items():
        t1    = time.time()
        key_l = model_key.lower()

        needs_sparse = any(s in key_l for s in SPARSE_MODELS)
        X_input = X_combined if needs_sparse else X_sc

        try:
            preds = model_obj.predict(X_input)

            if hasattr(preds, 'flatten'): preds = preds.flatten()
            pred_labels = le.inverse_transform(preds.astype(int))
            results[model_key] = pred_labels

            if hasattr(model_obj, 'predict_proba'):
                proba = model_obj.predict_proba(X_input)
                results[f'{model_key}_confidence'] = (proba.max(axis=1)*100).round(1).astype(str) + '%'

            tick(f"{model_key:35s} predicted in {time.time()-t1:.2f}s")
        except Exception as e:
            warn(f"{model_key}: prediction failed — {e}")

    if has_target:
        section("MS2 TEST — METRICS")
        pred_cols = [c for c in results.columns if c != 'title' and not c.endswith('_confidence')]

        print(f"\n  {'Model':<35}  {'Accuracy':>10}  {'F1 (w)':>10}  {'F1 (mac)':>10}  {'Precision':>10}  {'Recall':>10}")
        print(f"  {'-'*35}  {'-'*10}  {'-'*10}  {'-'*10}  {'-'*10}  {'-'*10}")

        for col in pred_cols:
            pred_str = results[col].values
            try:
                y_pred = le.transform(pred_str)
                acc  = accuracy_score(y_actual, y_pred)
                f1w  = f1_score(y_actual, y_pred, average='weighted')
                f1m  = f1_score(y_actual, y_pred, average='macro')
                prec = precision_score(y_actual, y_pred, average='weighted', zero_division=0)
                rec  = recall_score(y_actual, y_pred, average='weighted')
                verdict = '✅' if acc >= 0.75 else '⚠️'
                print(f"  {col:<35}  {acc:>10.4f}  {f1w:>10.4f}  {f1m:>10.4f}  {prec:>10.4f}  {rec:>10.4f}  {verdict}")
            except Exception as e:
                warn(f"  {col}: metrics failed — {e}")

        if pred_cols:
            best_col = pred_cols[0]
            print(f"\n  ── Detailed Report: {best_col} ──")
            y_pred_best = le.transform(results[best_col].values)
            print(classification_report(y_actual, y_pred_best, target_names=class_names, digits=4))

    section("MS2 TEST — SAVING")
    results.to_csv(args.output, index=False)
    tick(f"Predictions saved → {args.output}  ({len(results):,} rows)")

    elapsed = time.time()-t0
    print(f"\n{'═'*66}")
    print(f"  Total time: {elapsed:.1f}s")
    print(f"{'═'*66}")

if __name__ == '__main__':
    main()