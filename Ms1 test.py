import pandas as pd
import numpy as np
import pickle
import scipy.sparse as sp
from sklearn.metrics import mean_squared_error, r2_score
import sys
import os

# ── helpers ──────────────────────────────────────────────

def safe_split(val, sep=','):
    if pd.isna(val) or str(val).strip() == '':
        return []
    return [x.strip() for x in str(val).split(sep) if x.strip()]


def get_season(month):
    if pd.isna(month): return 'Unknown'
    if month in [12, 1, 2]: return 'Winter'
    if month in [3, 4, 5]:  return 'Spring'
    if month in [6, 7, 8]:  return 'Summer'
    return 'Fall'


def clip_log_pop(series, upper_cap):
    """Clip in original space, re-log — matches training exactly."""
    return np.log1p(np.expm1(series).clip(upper=upper_cap))


# ── load ──────────────────────────────────────────────────────────────────────

PIPELINE_PATH = 'ms1_pipeline.pkl'

if not os.path.exists(PIPELINE_PATH):
    print(f"[ERROR] Pipeline file not found: {PIPELINE_PATH}")
    sys.exit(1)

try:
    with open(PIPELINE_PATH, 'rb') as f:
        p = pickle.load(f)
except Exception as e:
    print(f"[ERROR] Failed to load pipeline: {e}")
    sys.exit(1)

# Required keys ————————— 
REQUIRED_KEYS = [
    'scaler', 'tfidf', 'ridge', 'xgb_model', 'lgb_model',
    'top_genres', 'lang_freq_train', 'year_mode', 'upper_cap',
    'C', 'm', 'feature_cols', 'high_corr_cols', 'train_medians',
    'ohe_categories', 'emotion_group_medians', 'emotion_global_medians',
    'lgb_val_r2', 'xgb_val_r2',   # needed for weighted ensemble
]
missing_keys = [k for k in REQUIRED_KEYS if k not in p]
if missing_keys:
    print(f"[WARNING] Pipeline is missing keys (may affect ensemble weighting): {missing_keys}")
    print("          Re-train with the updated training script to get weighted ensemble support.")

scaler             = p['scaler']
tfidf              = p['tfidf']
ridge              = p['ridge']
xgb_model          = p['xgb_model']
lgb_model          = p['lgb_model']
top_genres         = p['top_genres']
lang_freq_train    = p['lang_freq_train']
year_mode          = p['year_mode']
upper_cap          = p['upper_cap']
C                  = p['C']
m                  = p['m']
feature_cols       = p['feature_cols']
high_corr_cols     = p['high_corr_cols']
train_medians      = p['train_medians']
ohe_categories     = p['ohe_categories']
emotion_group_med  = p['emotion_group_medians']
emotion_global_med = p['emotion_global_medians']

# Weighted ensemble weights 
lgb_val_r2 = p.get('lgb_val_r2', 1.0)
xgb_val_r2 = p.get('xgb_val_r2', 1.0)
w_lgb      = lgb_val_r2 ** 2
w_xgb      = xgb_val_r2 ** 2
w_total    = w_lgb + w_xgb


# ── preprocessing ─────────────────────────────────────────────────────────────

def preprocess(df: pd.DataFrame):
    df = df.copy()

    # ── 1. Ensure all required columns exist ──────────────────────────────────
    required_cols = [
        'runtime', 'revenue', 'budget', 'overview', 'genres',
        'spoken_languages', 'production_companies', 'production_countries',
        'release_date', 'vote_average', 'vote_count', 'original_language',
        'status', 'quality', 'adult', 'theatrical',
        'tagline', 'backdrop_path', 'poster_path', 'homepage',
        'title', 'original_title', 'id', 'imdb_id',
    ]
    for col in required_cols:
        if col not in df.columns:
            df[col] = np.nan

    # ── 2. Numeric cleaning ───────────────────────────────────────────────────
    df['runtime'] = df['runtime'].clip(lower=0, upper=600)
    df['revenue'] = df['revenue'].clip(lower=0)
    df['budget']  = df['budget'].clip(lower=0)

    df['budget']  = df['budget'].replace(0, np.nan)
    df['revenue'] = df['revenue'].replace(0, np.nan)
    df['runtime'] = df['runtime'].replace(0, np.nan)

    df['budget_missing']  = df['budget'].isna().astype(int)
    df['revenue_missing'] = df['revenue'].isna().astype(int)
    df['runtime_missing'] = df['runtime'].isna().astype(int)

    # ── 3. Text columns ───────────────────────────────────────────────────────
    for col in ['tagline', 'overview', 'backdrop_path', 'poster_path',
                'homepage', 'title', 'original_title']:
        df[col] = df[col].fillna('').astype(str).str.strip()

    for col in ['id', 'imdb_id']:
        df[col] = df[col].fillna('UNKNOWN').astype(str)

    # ── 4. Language ───────────────────────────────────────────────────────────
    df['original_language'] = (df['original_language']
                                .fillna('unknown').astype(str)
                                .str.lower().str.strip())

    # ── 5. List-valued columns ────────────────────────────────────────────────
    for col in ['genres', 'spoken_languages',
                'production_companies', 'production_countries']:
        df[col] = df[col].fillna('')

    df['genres_list']    = df['genres'].apply(safe_split)
    df['languages_list'] = df['spoken_languages'].apply(safe_split)
    df['companies_list'] = df['production_companies'].apply(safe_split)
    df['countries_list'] = df['production_countries'].apply(safe_split)

    # ── 6. Datetime ───────────────────────────────────────────────────────────
    df['release_date'] = pd.to_datetime(df['release_date'], errors='coerce')

    # ── 7. Categoricals ───────────────────────────────────────────────────────
    df['adult'] = (df['adult'].astype(str).str.lower()
                   .map({'true': 1, 'false': 0, 'nan': 0})
                   .fillna(0).astype(int))
    df['theatrical'] = df['theatrical'].fillna(False).astype(bool).astype(int)
    df['status']     = df['status'].fillna('Unknown').astype(str).str.strip()
    df['quality']    = df['quality'].fillna('real_uncertain').astype(str).str.strip()

    # ── 8. Feature engineering ────────────────────────────────────────────────
    df['genre_count']      = df['genres_list'].apply(len)
    df['language_count']   = df['languages_list'].apply(len)
    df['is_english']       = df['languages_list'].apply(lambda x: 1 if 'English' in x else 0)
    df['is_international'] = (df['language_count'] > 1).astype(int)
    df['company_count']    = df['companies_list'].apply(len)
    df['country_count']    = df['countries_list'].apply(len)
    df['is_coproduction']  = (df['country_count'] > 1).astype(int)

    major_studios = ['Warner Bros', 'Universal', 'Walt Disney', 'Paramount',
                     'Sony', 'Columbia', '20th Century', 'Netflix', 'Amazon']
    df['is_major_studio'] = df['companies_list'].apply(
        lambda companies: 1 if any(
            studio in company for studio in major_studios for company in companies
        ) else 0
    )

    df['release_year']   = df['release_date'].dt.year
    df['release_month']  = df['release_date'].dt.month
    df['release_season'] = df['release_month'].apply(get_season)

    bins   = [0, 1950, 1970, 1990, 2000, 2010, 2020, 2030]
    labels = ['Pre-1950', '1950s-60s', '1970s-80s', '1990s', '2000s', '2010s', '2020s']
    df['release_era'] = pd.cut(
        df['release_year'].fillna(0), bins=bins, labels=labels
    ).astype(str)

    df['log_budget']     = np.log1p(df['budget'].fillna(0))
    df['log_revenue']    = np.log1p(df['revenue'].fillna(0))
    df['log_vote_count'] = np.log1p(df['vote_count'].fillna(0))

    df['budget_x_major_studio']  = df['log_budget']  * df['is_major_studio']
    df['revenue_x_major_studio'] = df['log_revenue'] * df['is_major_studio']
    df['budget_x_english']       = df['log_budget']  * df['is_english']

    quality_order = {
        'spam_uncertain': 0, 'stub_uncertain': 1, 'stub_legitimate': 2,
        'real_uncertain': 3, 'real_likely':    4, 'real_confident':  5
    }
    df['quality_encoded'] = df['quality'].map(quality_order).fillna(0).astype(int)

    df['overview_word_count'] = df['overview'].str.split().str.len().fillna(0)
    df['has_tagline']  = (df['tagline'].str.strip()   != '').astype(int)
    df['has_homepage'] = (df['homepage'].str.strip()  != '').astype(int)
    df['has_poster']   = (df['poster_path'].str.strip() != '').astype(int)

    # ── 9. Emotion columns (impute using saved train group medians) ───────────
    emotion_cols = [c for c in df.columns if c.startswith('movie_')]
    for col in emotion_cols:
        grp_med  = emotion_group_med.get(col, {})
        glob_med = emotion_global_med.get(col, 0)
        df[col] = df[col].fillna(df['quality_encoded'].map(grp_med)).fillna(glob_med)

    # ── 10. Save columns needed after dropping ────────────────────────────────
    overview_col = df['overview'].copy()
    lang_col     = df['original_language'].copy()
    vote_avg     = df['vote_average'].fillna(5.0)
    vote_cnt     = df['vote_count'].fillna(0)

    # ── 11. Drop raw / replaced columns ──────────────────────────────────────
    drop_cols = [
        'id', 'imdb_id', 'title', 'original_title',
        'backdrop_path', 'poster_path', 'homepage', 'tagline', 'overview',
        'genres', 'spoken_languages', 'production_companies', 'production_countries',
        'release_date', 'release_month',
        'vote_average', 'budget', 'revenue', 'vote_count',
        'quality', 'original_language', 'status',           # status handled via OHE below
        'languages_list', 'companies_list', 'countries_list',
    ]
    df.drop(columns=[c for c in drop_cols if c in df.columns], inplace=True)

    # ── 12. Genre binary dummies (train top-10 only) ──────────────────────────
    for genre in top_genres:
        col = f"genre_{genre.lower().replace(' ', '_')}"
        df[col] = df['genres_list'].apply(lambda x, g=genre: 1 if g in x else 0)
    df.drop(columns=['genres_list'], inplace=True)

    # ── 13. release_year fill ─────────────────────────────────────────────────
    df['release_year'] = df['release_year'].fillna(year_mode)

    # ── 14. General numeric imputation (train medians) ────────────────────────
    for col in df.select_dtypes(include=[np.number]).columns:
        df[col] = df[col].fillna(train_medians.get(col, 0))

    # ── 15. One-hot encoding (train categories only) ──────────────────────────
    for col in ['status', 'release_season', 'release_era']:
        if col not in df.columns:
            continue
        cats = ohe_categories[col]['categories']
        mode = ohe_categories[col]['mode']
        vals = df[col].where(df[col].isin(cats), other=mode)
        dummies = pd.get_dummies(vals, prefix=col[:6])
        for cat in cats:
            dummy_col = f"{col[:6]}_{cat}"
            if dummy_col not in dummies.columns:
                dummies[dummy_col] = 0
        expected = [f"{col[:6]}_{c}" for c in cats]
        dummies  = dummies[[c for c in expected if c in dummies.columns]]
        dummies.index = df.index
        df = pd.concat([df, dummies], axis=1)
        df.drop(columns=[col], inplace=True)

    # ── 16. Language frequency encoding ──────────────────────────────────────
    df['lang_freq'] = lang_col.map(lang_freq_train).fillna(0)

    # ── 17. Weighted rating (Bayesian, train C & m) ───────────────────────────
    denom = vote_cnt + m + 1e-8
    df['weighted_rating'] = (vote_cnt / denom) * vote_avg + (m / denom) * C

    # ── 18. Drop highly correlated features ────────────────────────
    df.drop(columns=[c for c in high_corr_cols if c in df.columns], inplace=True)

    # ── 19. Numeric only ──────────────────────────────────────────────────────
    df = df.select_dtypes(include=[np.number])

    # ── 20. Align to exact training feature set ───────────────────────────────
    missing_in_test = [c for c in feature_cols if c not in df.columns]
    extra_in_test   = [c for c in df.columns if c not in feature_cols]
    if missing_in_test:
        print(f"  [INFO] {len(missing_in_test)} feature(s) absent in test data — filled with 0: "
              f"{missing_in_test[:5]}{'...' if len(missing_in_test) > 5 else ''}")
    if extra_in_test:
        print(f"  [INFO] {len(extra_in_test)} extra feature(s) in test data — dropped.")

    for col in missing_in_test:
        df[col] = 0

    df = df[feature_cols]

    return df, overview_col, lang_col


# ── main ──────────────────────────────────────────────────────────────────────

def run_test(csv_path: str, output_path: str = 'ms1_predictions.csv'):
    # ── Load data ─────────────────────────────────────────────────────────────
    if not os.path.exists(csv_path):
        print(f"[ERROR] CSV not found: {csv_path}")
        sys.exit(1)

    try:
        df_raw = pd.read_csv(csv_path, low_memory=False)
    except Exception as e:
        print(f"[ERROR] Failed to read CSV: {e}")
        sys.exit(1)

    print(f"Loaded: {df_raw.shape[0]:,} rows × {df_raw.shape[1]} columns  ←  {csv_path}")

    # ── Target (evaluation mode) ──────────────────────────────────────────────
    has_target = (
        'popularity' in df_raw.columns
        and df_raw['popularity'].notna().any()
        and (df_raw['popularity'] > 0).any()
    )

    y_true = None
    if has_target:
        print("Target column detected — will compute MSE and R² on all models.")
        y_true_full = clip_log_pop(np.log1p(df_raw['popularity'].clip(lower=0)), upper_cap)
    else:
        print("No target column — prediction-only mode.")

    # ── Preprocess ────────────────────────────────────────────────────────────
    print("\nPreprocessing...")
    X, overview_col, _ = preprocess(df_raw)
    print(f"Feature matrix shape: {X.shape}")

    remaining_nulls = X.isnull().sum().sum()
    if remaining_nulls > 0:
        print(f"  [WARNING] {remaining_nulls} null(s) remain after preprocessing — "
              f"filling with 0.")
        X = X.fillna(0)

    # Align y_true to rows that survived preprocessing
    if has_target:
        y_true = y_true_full.loc[X.index]

    # ── Build input matrices ──────────────────────────────────────────────────
    X_scaled = scaler.transform(X).astype(np.float32)
    X_tfidf  = tfidf.transform(overview_col.reindex(X.index).fillna('')).astype(np.float32)
    X_ridge  = sp.hstack([sp.csr_matrix(X_scaled), X_tfidf], format='csr')
    X_tree   = X  # unscaled for tree models

    # ── Predict ───────────────────────────────────────────────────────────────
    preds_ridge = np.clip(ridge.predict(X_ridge), 0, None)
    preds_xgb   = np.clip(xgb_model.predict(X_tree), 0, None)
    preds_lgb   = np.clip(lgb_model.predict(X_tree), 0, None)

    # Weighted ensemble — matches training (val-R²-squared weights)
    preds_ensemble = np.clip(
        (w_lgb * preds_lgb + w_xgb * preds_xgb) / w_total, 0, None
    )

    # ── Report ────────────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)

    all_preds = {
        'Ridge':    preds_ridge,
        'XGBoost':  preds_xgb,
        'LightGBM': preds_lgb,
        'Ensemble': preds_ensemble,
    }

    if has_target:
        print(f"{'Model':<12s}  {'MSE':>8s}  {'RMSE':>8s}  {'R²':>8s}")
        print("-" * 42)
        for name, preds in all_preds.items():
            mse  = mean_squared_error(y_true, preds)
            rmse = np.sqrt(mse)
            r2   = r2_score(y_true, preds)
            print(f"  {name:<10s}  {mse:8.4f}  {rmse:8.4f}  {r2:8.4f}")
    else:
        print(f"{'Model':<12s}  {'# Predictions':>15s}  {'Min':>8s}  {'Max':>8s}  {'Mean':>8s}")
        print("-" * 57)
        for name, preds in all_preds.items():
            print(f"  {name:<10s}  {len(preds):>15,}  {preds.min():8.4f}  "
                  f"{preds.max():8.4f}  {preds.mean():8.4f}")

    print("=" * 60)

    # ── Save ──────────────────────────────────────────────────────────────────
    out_df = pd.DataFrame(all_preds, index=X.index)
    out_df.to_csv(output_path, index=False)
    print(f"\nPredictions saved → {output_path}  ({len(out_df):,} rows)")


# ── entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    csv_path    = sys.argv[1] if len(sys.argv) > 1 else "test_data.csv"
    output_path = sys.argv[2] if len(sys.argv) > 2 else "ms1_predictions.csv"
    run_test(csv_path, output_path)