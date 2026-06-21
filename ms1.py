import pandas as pd
import numpy as np
from collections import Counter
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.feature_extraction.text import TfidfVectorizer
import scipy.sparse as sp
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns
import time
import lightgbm as lgb
import pickle

# Load data
start_time_total = time.time()
df = pd.read_csv('train_data.csv', low_memory=False)
print(f"Original shape: {df.shape}")

# cleaning data (safe to do before splitting)
# duplicate dropping, -ve /zero popularity
before = len(df)
df.drop_duplicates(inplace=True)
print(f"Dropped {before - len(df)} duplicate rows")

before = len(df)
df.dropna(subset=['popularity'], inplace=True)
df = df[df['popularity'] > 0]
print(f"Dropped {before - len(df)} rows with zero/missing popularity")
# bensheel elrows elfeeha data spam aw films msh released w benseeb copy menhom felmemory 3alshan law habena n modify 3aldf mayedelnash error
df = df[df['quality'] != 'spam_confident'].copy()
df = df[df['status'] == 'Released'].copy()
print(f"After noise filtering: {df.shape}")

# handels outliers and missing data
#nurmerical clipping
df['runtime'] = df['runtime'].clip(lower=0, upper=600)
df['revenue'] = df['revenue'].clip(lower=0)
df['budget']  = df['budget'].clip(lower=0)

# Zero → unknown, doesnt actually mean zero
df['budget']  = df['budget'].replace(0, np.nan)
df['revenue'] = df['revenue'].replace(0, np.nan)
df['runtime'] = df['runtime'].replace(0, np.nan)

# missing value flags
# haykono filled in fel preprocessing b avg which isnt their actual value fa benhot flag 3alshan elmodel yekon 3aref en dool filled in msh el actual values
df['budget_missing']  = df['budget'].isna().astype(int)
df['revenue_missing'] = df['revenue'].isna().astype(int)
df['runtime_missing'] = df['runtime'].isna().astype(int)
# data normaliztaion and cleaning
#text cols
# fills in nan b empty string 3alshan lama nygy ne3ml test analysis (TD-IDF) maygebsh error
text_cols = ['tagline', 'overview', 'backdrop_path', 'poster_path', 'homepage',
             'title', 'original_title']
for col in text_cols:
    if col in df.columns:
        df[col] = df[col].fillna('').astype(str).str.strip()

#id cols
for col in ['id', 'imdb_id']:
    if col in df.columns:
        df[col] = df[col].fillna('UNKNOWN').astype(str)

#languages
# convert kollo l lowecase 3alashan ykon kollo ay ba3d
df['original_language'] = (df['original_language']
                            .fillna('unknown').astype(str)
                            .str.lower().str.strip())
# feature engineering
#list valued cols-> convet string to lists
def safe_split(val, sep=','):
    if pd.isna(val) or str(val).strip() == '':
        return []
    return [x.strip() for x in str(val).split(sep) if x.strip()]

for col in ['genres', 'spoken_languages', 'production_companies', 'production_countries']:
    if col in df.columns:
        df[col] = df[col].fillna('')

df['genres_list']    = df['genres'].apply(safe_split)
df['languages_list'] = df['spoken_languages'].apply(safe_split)
df['companies_list'] = df['production_companies'].apply(safe_split)
df['countries_list'] = df['production_countries'].apply(safe_split)


df['release_date'] = pd.to_datetime(df['release_date'], errors='coerce')

df['adult'] = (df['adult'].astype(str).str.strip().str.lower()
               .map({'true': 1, 'false': 0, 'nan': 0}).fillna(0).astype(int))
df['theatrical'] = df['theatrical'].fillna(False).astype(bool).astype(int)

df['status']  = df['status'].fillna('Unknown').astype(str).str.strip()
df['quality'] = df['quality'].fillna('real_uncertain').astype(str).str.strip()

#deterministic feature engineering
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
# preprocess date , release year->era, month -> season
df['release_year']  = df['release_date'].dt.year
df['release_month'] = df['release_date'].dt.month

def get_season(month):
    if pd.isna(month): return 'Unknown'
    if month in [12, 1, 2]:  return 'Winter'
    if month in [3, 4, 5]:   return 'Spring'
    if month in [6, 7, 8]:   return 'Summer'
    return 'Fall'
df['release_season'] = df['release_month'].apply(get_season)

bins   = [0, 1950, 1970, 1990, 2000, 2010, 2020, 2030]
labels = ['Pre-1950', '1950s-60s', '1970s-80s', '1990s', '2000s', '2010s', '2020s']
df['release_era'] = pd.cut(
    df['release_year'].fillna(0), bins=bins, labels=labels
).astype(str)

# Log transforms on raw columns 3alshan a fix skewed data
df['log_budget']     = np.log1p(df['budget'].fillna(0))
df['log_revenue']    = np.log1p(df['revenue'].fillna(0))
df['log_vote_count'] = np.log1p(df['vote_count'].fillna(0))

# interaction features
# 3alashan l masalan l platform zay netflix lama yekono hatten buget 100M l movie 8air lma ykon production company msh ma3rofa hatta nafs el bugdet
df['budget_x_major_studio']  = df['log_budget']  * df['is_major_studio']
df['revenue_x_major_studio'] = df['log_revenue'] * df['is_major_studio']
df['budget_x_english']       = df['log_budget']  * df['is_english']

# Quality ordinal encoding
quality_order = {
    'spam_uncertain': 0, 'stub_uncertain': 1, 'stub_legitimate': 2,
    'real_uncertain': 3, 'real_likely':    4, 'real_confident':  5
}
df['quality_encoded'] = df['quality'].map(quality_order).fillna(0).astype(int)

# Target
# log popularity 3alshan eltarget skewed moot fa elmodel "haytoh" fel outliers fa benzabat eldistribution
df['log_popularity'] = np.log1p(df['popularity'])

# Text / URL flags
# elmovies el3ndha elhagat deh usually betkon actual movie releases msh hagat ay kalam
df['overview_word_count'] = df['overview'].str.split().str.len().fillna(0)
df['has_tagline']  = (df['tagline'].str.strip()  != '').astype(int)
df['has_homepage'] = (df['homepage'].str.strip() != '').astype(int)
df['has_poster']   = (df['poster_path'].str.strip() != '').astype(int)

#save series needed for after split encoding
overview_series   = df['overview'].copy()
lang_series       = df['original_language'].copy()
vote_avg_series   = df['vote_average'].copy()
vote_count_series = df['vote_count'].copy()


# EDA  (computed on full cleaned dataset BEFORE split — for report only)
print("\n" + "="*65)
print("EDA — DATASET OVERVIEW")
print("="*65)
print(f"\nShape after cleaning: {df.shape}")
print("\n[Numeric feature summary]")
print(df[['popularity', 'vote_average', 'vote_count',
          'runtime', 'budget', 'revenue']].describe().round(2))

print("\n[Missing values (top 15)]")
missing = df.isnull().sum()
print(missing[missing > 0].sort_values(ascending=False).head(15))

print("\n[Target — popularity distribution]")
print(df['popularity'].describe().round(2))
print(f"  Skewness : {df['popularity'].skew():.3f}")
print(f"  Kurtosis : {df['popularity'].kurt():.3f}")

print("\n[Categorical value counts]")
print(f"  original_language top-10:\n{df['original_language'].value_counts().head(10)}")
print(f"\n  quality distribution:\n{df['quality'].value_counts()}")
print(f"\n  adult flag:\n{df['adult'].value_counts()}")
print(f"\n  release_era distribution:\n{df['release_era'].value_counts().sort_index()}")

#EDA Plots
# 1. Popularity distribution (raw)
fig, axes = plt.subplots(1, 2, figsize=(14, 4))
axes[0].hist(df['popularity'].clip(upper=df['popularity'].quantile(0.99)),
             bins=100, color='steelblue', edgecolor='none', alpha=0.8)
axes[0].set_xlabel("popularity (clipped at 99th pct)")
axes[0].set_ylabel("Count")
axes[0].set_title("Raw Popularity Distribution")
axes[1].hist(np.log1p(df['popularity']), bins=100,
             color='steelblue', edgecolor='none', alpha=0.8)
axes[1].set_xlabel("log1p(popularity)")
axes[1].set_ylabel("Count")
axes[1].set_title("Log Popularity Distribution")
plt.suptitle("Target Distribution — Before and After Log Transform",
             fontsize=13, fontweight='bold')
plt.tight_layout()
plt.show()

#Feature correlation with target
eda_numeric = df.select_dtypes(include=[np.number]).copy()
eda_numeric['log_popularity'] = np.log1p(df['popularity'])
target_corr = (eda_numeric.corr()['log_popularity']
               .drop('log_popularity')
               .abs()
               .sort_values(ascending=False)
               .head(20))
fig, ax = plt.subplots(figsize=(10, 6))
target_corr[::-1].plot(kind='barh', ax=ax, color='steelblue', edgecolor='none')
ax.set_xlabel("Absolute Pearson Correlation with log(popularity)")
ax.set_title("Top 20 Features Correlated with Target", fontsize=13, fontweight='bold')
plt.tight_layout()
plt.show()

#Pairwise correlation heatmap among top numeric features
top_feat_cols = target_corr.head(12).index.tolist() + ['log_popularity']
fig, ax = plt.subplots(figsize=(12, 10))
sns.heatmap(eda_numeric[top_feat_cols].corr(), annot=True, fmt=".2f",
            cmap='coolwarm', center=0, ax=ax, linewidths=0.5)
ax.set_title("Feature Inter-Correlation Heatmap (Top 12 Features + Target)",
             fontsize=12, fontweight='bold')
plt.tight_layout()
plt.show()

#Key numeric features vs popularity (scatter grid)
scatter_feats = ['vote_average', 'vote_count', 'runtime', 'budget', 'revenue']
scatter_feats = [c for c in scatter_feats if c in df.columns]
fig, axes = plt.subplots(1, len(scatter_feats), figsize=(5 * len(scatter_feats), 4))
for ax, feat in zip(axes, scatter_feats):
    ax.scatter(df[feat].clip(upper=df[feat].quantile(0.99)),
               np.log1p(df['popularity']),
               alpha=0.05, s=1, color='steelblue')
    ax.set_xlabel(feat)
    ax.set_ylabel("log(popularity)")
    ax.set_title(f"{feat} vs popularity")
plt.suptitle("Key Features vs log(popularity)", fontsize=13, fontweight='bold')
plt.tight_layout()
plt.show()

#Feature disposal log (for report)
DROPPED_FEATURES = {
    'id':                    'Identifier — no predictive value',
    'imdb_id':               'Identifier — no predictive value',
    'title':                 'Free text — replaced by overview TF-IDF; title itself not used',
    'original_title':        'Redundant with title',
    'backdrop_path':         'URL — presence captured by binary flag has_poster',
    'poster_path':           'URL — presence captured by binary flag has_poster',
    'homepage':              'URL — presence captured by binary flag has_homepage',
    'tagline':               'Free text — presence captured by binary flag has_tagline',
    'overview':              'Free text — replaced by TF-IDF 200-feature matrix',
    'genres':                'Raw string — replaced by top-10 genre binary dummies',
    'spoken_languages':      'Raw string — replaced by language_count, is_english, is_international',
    'production_companies':  'Raw string — replaced by company_count, is_major_studio',
    'production_countries':  'Raw string — replaced by country_count, is_coproduction',
    'release_date':          'Datetime — replaced by release_year, release_season, release_era',
    'release_month':         'Redundant — absorbed into release_season',
    'vote_average':          'Raw — replaced by weighted_rating (Bayesian, train-stats)',
    'budget':                'Raw — replaced by log_budget + budget_missing flag',
    'revenue':               'Raw — replaced by log_revenue + revenue_missing flag',
    'vote_count':            'Raw — replaced by log_vote_count + weighted_rating',
    'quality':               'Categorical — replaced by quality_encoded (ordinal 0-5)',
    'original_language':     'High-cardinality string — replaced by lang_freq (frequency encoding)',
}
print("\n" + "="*65)
print("FEATURE DISPOSAL LOG")
print("="*65)
for feat, reason in DROPPED_FEATURES.items():
    print(f"  {feat:<28s} → {reason}")

#Drop replaced / not needed cols
cols_to_drop = list(DROPPED_FEATURES.keys()) + ['languages_list', 'companies_list', 'countries_list']
df.drop(columns=[c for c in cols_to_drop if c in df.columns], inplace=True)

# data split-> train , test and validation sets

X = df.drop(columns=['popularity', 'log_popularity'])
y = df['log_popularity']

X_train_full, X_test, y_train_full, y_test = train_test_split(
    X, y, test_size=0.10, random_state=42
)
X_train, X_val, y_train, y_val = train_test_split(
    X_train_full, y_train_full, test_size=0.111, random_state=42
)

total = len(X_train) + len(X_val) + len(X_test)
print(f"\n--- Dataset Split ---")
print(f"  Total rows      : {total:,}")
print(f"  Training rows   : {len(X_train):,}  ({len(X_train)/total*100:.1f}%)")
print(f"  Validation rows : {len(X_val):,}   ({len(X_val)/total*100:.1f}%)")
print(f"  Test rows       : {len(X_test):,}   ({len(X_test)/total*100:.1f}%)")

train_idx = X_train.index
val_idx   = X_val.index
test_idx  = X_test.index

# Align series to splits
overview_train = overview_series.loc[train_idx]
overview_val   = overview_series.loc[val_idx]
overview_test  = overview_series.loc[test_idx]

# preprocessing (post split)

#Target clipping (threshold from train only)
upper_cap = y_train.apply(lambda v: np.expm1(v)).quantile(0.99)
#beygeeb popularity el a3la mn 99% mn eltraining dataset el3andena w beykhaleeha heya elmax ay haga a3la mn keda set popularity l elvalue deh
def clip_log_pop(s):
    return np.log1p(np.expm1(s).clip(upper=upper_cap))

y_train = clip_log_pop(y_train)
y_val   = clip_log_pop(y_val)
y_test  = clip_log_pop(y_test)

#Genre binary features (top 10 genres from train only), ohe eltop 10 bass
all_genres_train = [g for sublist in X_train['genres_list'] for g in sublist]
top_genres = [g for g, _ in Counter(all_genres_train).most_common(10)]
print(f"Top 10 genres (train): {top_genres}")

for split_X in [X_train, X_val, X_test]:
    for genre in top_genres:
        col = f"genre_{genre.lower().replace(' ', '_')}"
        split_X[col] = split_X['genres_list'].apply(lambda x, g=genre: 1 if g in x else 0)
# drop ellist ba3d ma tala3t menha top 10 w 3amltelhom encoding
for split_X in [X_train, X_val, X_test]:
    split_X.drop(columns=['genres_list'], inplace=True)

# release_year (fill missing with train mode)
year_mode = X_train['release_year'].mode()[0]
for s in [X_train, X_val, X_test]:
    s['release_year'] = s['release_year'].fillna(year_mode)

#Emotion column imputation (group medians from train only)
# handel missing values fel emotion col
# 1-group by quaility median  2- group by overall medain
emotion_cols = [c for c in X_train.columns if c.startswith('movie_')]
for col in emotion_cols:
    group_medians = X_train.groupby(X_train['quality_encoded'])[col].median()
    global_median = X_train[col].median()
    for split_X in [X_train, X_val, X_test]:
        split_X[col] = split_X[col].fillna(
            split_X['quality_encoded'].map(group_medians)
        ).fillna(global_median)

# Save emotion medians for test script
emotion_group_medians  = {}
emotion_global_medians = {}
for col in emotion_cols:
    emotion_group_medians[col]  = X_train.groupby(X_train['quality_encoded'])[col].median().to_dict()
    emotion_global_medians[col] = X_train[col].median()

#General numeric imputation (train medians only)
for col in X_train.select_dtypes(include=[np.number]).columns:
    train_median = X_train[col].median()
    X_train[col] = X_train[col].fillna(train_median)
    X_val[col]   = X_val[col].fillna(train_median)
    X_test[col]  = X_test[col].fillna(train_median)

# Save OHE categories before they get dropped
ohe_categories = {}
for col in ['status', 'release_season', 'release_era']:
    ohe_categories[col] = {
        'categories': X_train[col].unique().tolist(),
        'mode':       X_train[col].mode()[0]
    }

#one hot encoding (categories from train only)
for col in ['status', 'release_season', 'release_era']:
    train_categories = X_train[col].unique().tolist()
    train_mode = X_train[col].mode()[0]
# handels unknown categories-> train mode
    for split_X in [X_train, X_val, X_test]:
        col_values = split_X[col].where(split_X[col].isin(train_categories), other=train_mode)
        dummies = pd.get_dummies(col_values, prefix=col[:6])
        # law el training set feeha col msh feltest set add it w set elvalues elfeeha b 0
        for cat in train_categories:
            dummy_col = f"{col[:6]}_{cat}"
            if dummy_col not in dummies.columns:
                dummies[dummy_col] = 0
        expected = [f"{col[:6]}_{cat}" for cat in train_categories]
        dummies  = dummies[[c for c in expected if c in dummies.columns]]
        dummies.index = split_X.index
        split_X[list(dummies.columns)] = dummies.values

    for split_X in [X_train, X_val, X_test]:
        split_X.drop(columns=[col], inplace=True)

print("One-hot encoding done using train categories only.")

#Language frequency encoding (train frequencies only)
lang_freq_train = lang_series.loc[train_idx].value_counts(normalize=True)
X_train['lang_freq'] = lang_series.loc[train_idx].map(lang_freq_train).fillna(0).values
X_val['lang_freq']   = lang_series.loc[val_idx].map(lang_freq_train).fillna(0).values
X_test['lang_freq']  = lang_series.loc[test_idx].map(lang_freq_train).fillna(0).values

#Weighted rating (C and m from train only)(beygeeb global avg 3alashan a 10/10 rated movie had wahed 3amalo rating isnt better than 9/10 rated movie 1000 had 3amal voting 3alih)
vote_avg_train_median   = vote_avg_series.loc[train_idx].median()
vote_count_train_median = vote_count_series.loc[train_idx].median()
vote_avg_series   = vote_avg_series.fillna(vote_avg_train_median)
vote_count_series = vote_count_series.fillna(vote_count_train_median)

C = vote_avg_series.loc[train_idx].mean()
m = vote_count_series.loc[train_idx].quantile(0.10)

def weighted_rating(vc, va):
    denom = vc + m + 1e-8
    return (vc / denom) * va + (m / denom) * C

for split_idx, split_X in [(train_idx, X_train), (val_idx, X_val), (test_idx, X_test)]:
    vc = vote_count_series.loc[split_idx].values
    va = vote_avg_series.loc[split_idx].values
    split_X['weighted_rating'] = weighted_rating(vc, va)

#safety-net null fill for any remaining nulls
binary_cols   = [c for c in X_train.columns
                 if set(X_train[c].dropna().unique()).issubset({0, 1})]
ordinal_cols  = ['quality_encoded']
continuous_cols = [c for c in X_train.columns
                   if c not in binary_cols and c not in ordinal_cols]

for col in binary_cols:
    for s in [X_train, X_val, X_test]:
        s[col] = s[col].fillna(0)

for col in ordinal_cols:
    fallback = X_train[col].mode()[0]
    for s in [X_train, X_val, X_test]:
        s[col] = s[col].fillna(fallback)

for col in continuous_cols:
    fallback = X_train[col].median()
    for s in [X_train, X_val, X_test]:
        s[col] = s[col].fillna(fallback)

print(f"Nulls after safety net — train: {X_train.isnull().sum().sum()}, "
      f"val: {X_val.isnull().sum().sum()}, test: {X_test.isnull().sum().sum()}")

#Drop highly correlated features (correlation matrix from train only)
X_train_numeric  = X_train.select_dtypes(include=[np.number])
corr_matrix      = X_train_numeric.corr().abs()
upper_tri        = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
high_corr_cols   = [c for c in upper_tri.columns if any(upper_tri[c] > 0.95)]
print(f"Dropped {len(high_corr_cols)} highly correlated features: {high_corr_cols}")

for s in [X_train, X_val, X_test]:
    s.drop(columns=high_corr_cols, errors='ignore', inplace=True)

# Keep only numeric vals
X_train = X_train.select_dtypes(include=[np.number])
X_val   = X_val.select_dtypes(include=[np.number])
X_test  = X_test.select_dtypes(include=[np.number])

print(f"\n--- Pre-Modeling Data ---")
print(f"Final train shape: {X_train.shape}")
print(f"Remaining nulls — train: {X_train.isnull().sum().sum()}, "
      f"val: {X_val.isnull().sum().sum()}, test: {X_test.isnull().sum().sum()}")

#Feature scaling (fit on train only)
scaler = StandardScaler()
X_train_scaled_arr = scaler.fit_transform(X_train).astype(np.float32)
X_val_scaled_arr   = scaler.transform(X_val).astype(np.float32)
X_test_scaled_arr  = scaler.transform(X_test).astype(np.float32)

# Keep as sparse for memory-efficient hstack with TF-IDF below
# bte3mel matrix feeha a list of coordinates lelnon zero values
X_train_scaled_sp = sp.csr_matrix(X_train_scaled_arr)
X_val_scaled_sp   = sp.csr_matrix(X_val_scaled_arr)
X_test_scaled_sp  = sp.csr_matrix(X_test_scaled_arr)

# Keep dense DataFrames for tree models (unscaled)
X_train_tree = X_train.copy()
X_val_tree   = X_val.copy()
X_test_tree  = X_test.copy()

#TF-IDF (fit on train overviews only)
# beygeeb el overview w beyedy scores 3alia lelkalam elmohem w scores olayela lelkalam el redundant ex (the , a , movie )
tfidf = TfidfVectorizer(max_features=200, ngram_range=(1, 1),
                        stop_words='english', lowercase=True)
tfidf_train = tfidf.fit_transform(overview_train).astype(np.float32)
tfidf_val   = tfidf.transform(overview_val).astype(np.float32)
tfidf_test  = tfidf.transform(overview_test).astype(np.float32)

#Final feature matrices (kept sparese)
X_train_final = sp.hstack([X_train_scaled_sp, tfidf_train], format='csr')
X_val_final   = sp.hstack([X_val_scaled_sp,   tfidf_val],   format='csr')
X_test_final  = sp.hstack([X_test_scaled_sp,  tfidf_test],  format='csr')

numeric_cols   = list(X_train.columns)
tfidf_cols     = list(tfidf.get_feature_names_out())
all_ridge_cols = numeric_cols + tfidf_cols

print(f"Tree feature count:  {X_train_tree.shape[1]}")
print(f"Ridge feature count: {X_train_final.shape[1]}")
print(f"Ridge matrix type:   {type(X_train_final).__name__}  "
      f"(nnz={X_train_final.nnz:,}, "
      f"density={X_train_final.nnz / (X_train_final.shape[0]*X_train_final.shape[1]):.4f})")

# Models
model_results = []

def evaluate(name, y_true, y_pred, start_time, cv_r2=None, val_r2=None):
    mse  = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2   = r2_score(y_true, y_pred)
    dur  = time.time() - start_time
    row  = {"Model": name, "MSE": mse, "RMSE": rmse,
            "R2 (Test)": r2, "Time (s)": round(dur, 2)}
    if cv_r2 is not None:
        row["CV R2 (mean)"] = round(cv_r2.mean(), 4)
        row["CV R2 (std)"]  = round(cv_r2.std(),  4)
    if val_r2 is not None:
        row["Val R2"] = round(val_r2, 4)
    model_results.append(row)
    cv_str  = f" | CV R²: {cv_r2.mean():.4f} ± {cv_r2.std():.4f}" if cv_r2 is not None else ""
    val_str = f" | Val R²: {val_r2:.4f}" if val_r2 is not None else ""
    print(f"{name:22s} → MSE: {mse:.4f} | RMSE: {rmse:.4f} | "
          f"R²: {r2:.4f} | Time: {dur:.1f}s{cv_str}{val_str}")


y_train_arr = y_train.values

_, X_cv_ridge, _, y_cv_ridge = train_test_split(
    X_train_final, y_train_arr, test_size=0.20, random_state=42)
_, X_cv_tree, _, y_cv_tree = train_test_split(
    X_train_tree, y_train, test_size=0.20, random_state=42)

print(f"CV subsample — Ridge: {X_cv_ridge.shape[0]:,} | Trees: {len(X_cv_tree):,}")
kf = KFold(n_splits=3, shuffle=True, random_state=42)

#Ridge training
print("\nTraining Ridge...")
start = time.time()
ridge = Ridge(alpha=1.0)
ridge.fit(X_train_final, y_train_arr)
ridge_preds_val  = ridge.predict(X_val_final)
ridge_preds_test = ridge.predict(X_test_final)
ridge_val_r2     = r2_score(y_val, ridge_preds_val)
cv_scores_ridge  = cross_val_score(Ridge(alpha=1.0), X_cv_ridge, y_cv_ridge,
                                    cv=kf, scoring='r2', n_jobs=1)
evaluate("Ridge", y_test, ridge_preds_test, start, cv_scores_ridge, ridge_val_r2)

#XGBoost training
# tree_method='hist' enables histogram-based splitting which is faster on large datasets while matching or exceeding 'exact' accuracy.
print("\nTraining XGBoost...")
start = time.time()
xgb_model = xgb.XGBRegressor(
    n_estimators=1000, learning_rate=0.05, max_depth=6,
    subsample=0.8, colsample_bytree=0.8,
    tree_method='hist',                  # ← faster histogram algorithm
    early_stopping_rounds=15, n_jobs=1, random_state=42
)
xgb_model.fit(X_train_tree, y_train,
               eval_set=[(X_val_tree, y_val)], verbose=False)
xgb_preds_val  = xgb_model.predict(X_val_tree)
xgb_preds_test = xgb_model.predict(X_test_tree)
xgb_val_r2     = r2_score(y_val, xgb_preds_val)
cv_scores_xgb  = cross_val_score(
    xgb.XGBRegressor(
        n_estimators=200, learning_rate=0.05, max_depth=6,
        subsample=0.8, colsample_bytree=0.8,
        tree_method='hist',              # ← match final model settings
        n_jobs=1, random_state=42, verbosity=0
    ),
    X_cv_tree, y_cv_tree, cv=kf, scoring='r2', n_jobs=1
)
evaluate("XGBoost", y_test, xgb_preds_test, start, cv_scores_xgb, xgb_val_r2)

# LGB training
print("\nTraining LightGBM...")
start = time.time()
lgb_model = lgb.LGBMRegressor(
    n_estimators=1000, learning_rate=0.05, max_depth=6, num_leaves=63,
    subsample=0.8, colsample_bytree=0.8, min_child_samples=20,
    n_jobs=-1, random_state=42, verbose=-1
)
lgb_model.fit(X_train_tree, y_train,
               eval_set=[(X_val_tree, y_val)],
               callbacks=[lgb.early_stopping(15, verbose=False),
                          lgb.log_evaluation(period=-1)])
lgb_preds_val  = lgb_model.predict(X_val_tree)
lgb_preds_test = lgb_model.predict(X_test_tree)
lgb_val_r2     = r2_score(y_val, lgb_preds_val)
cv_scores_lgb  = cross_val_score(
    lgb.LGBMRegressor(n_estimators=200, learning_rate=0.05, max_depth=6,
                       num_leaves=63, n_jobs=-1, random_state=42, verbose=-1),
    X_cv_tree, y_cv_tree, cv=kf, scoring='r2', n_jobs=1
)
evaluate("LightGBM", y_test, lgb_preds_test, start, cv_scores_lgb, lgb_val_r2)

#Ensemble model to reduce overall error of tree methods
w_lgb   = lgb_val_r2 ** 2
w_xgb   = xgb_val_r2 ** 2
w_total = w_lgb + w_xgb
start = time.time()
ensemble_preds_test = (w_lgb * lgb_preds_test + w_xgb * xgb_preds_test) / w_total
evaluate("Ensemble", y_test, ensemble_preds_test, start)

#overall summary
comparison_df = pd.DataFrame(model_results)
print("\n" + "=" * 65)
print("FINAL SUMMARY")
print("=" * 65)
print(f"\n[Dataset Split]")
print(f"  Training set   : {len(X_train):,} rows  ({len(X_train)/total*100:.1f}%)")
print(f"  Validation set : {len(X_val):,} rows   ({len(X_val)/total*100:.1f}%)")
print(f"  Test set       : {len(X_test):,} rows   ({len(X_test)/total*100:.1f}%)")
print(f"  Features used  : {X_train_final.shape[1]}")

print("\n[Model Results on Test Set]")
print(comparison_df.sort_values('MSE').to_string(index=False))
print("\n[Overfitting Check: CV — Val — Test R² Gap]")
for name, cv_sc, val_sc, test_sc in [
    ("Ridge",    cv_scores_ridge.mean(), ridge_val_r2, r2_score(y_test, ridge_preds_test)),
    ("XGBoost",  cv_scores_xgb.mean(),  xgb_val_r2,   r2_score(y_test, xgb_preds_test)),
    ("LightGBM", cv_scores_lgb.mean(),  lgb_val_r2,   r2_score(y_test, lgb_preds_test)),
]:
    gap     = abs(cv_sc - test_sc)
    verdict = "Low overfit" if gap < 0.03 else ("Moderate" if gap < 0.06 else "High overfit")
    print(f"  {name:15s} | CV R²: {cv_sc:.4f} | Val R²: {val_sc:.4f} "
          f"| Test R²: {test_sc:.4f} | Gap: {gap:.4f} → {verdict}")

# graphs
models_plot = [
    ("Ridge",    ridge_preds_test),
    ("XGBoost",  xgb_preds_test),
    ("LightGBM", lgb_preds_test),
]

# Predicted vs Actual
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for ax, (name, preds) in zip(axes, models_plot):
    ax.scatter(y_test, preds, alpha=0.1, s=1, color='steelblue')
    mn, mx = y_test.min(), y_test.max()
    ax.plot([mn, mx], [mn, mx], 'r--', linewidth=1.5, label='Perfect fit')
    ax.set_xlabel("Actual log(popularity)")
    ax.set_ylabel("Predicted log(popularity)")
    ax.set_title(f"{name}  (R²={r2_score(y_test, preds):.4f})")
    ax.legend()
plt.suptitle("Predicted vs Actual — Test Set", fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()

# Residual distribution
fig, axes = plt.subplots(1, 3, figsize=(18, 4))
for ax, (name, preds) in zip(axes, models_plot):
    residuals = y_test - preds
    ax.hist(residuals, bins=80, color='steelblue', edgecolor='none', alpha=0.8)
    ax.axvline(0, color='red', linestyle='--', linewidth=1.5)
    ax.set_xlabel("Residual")
    ax.set_ylabel("Count")
    ax.set_title(f"{name} Residuals")
plt.suptitle("Residual Distributions — Test Set", fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()

# Model comparison bar chart
model_names_bar = ["Ridge", "XGBoost", "LightGBM", "Ensemble"]
r2_scores_bar   = [r2_score(y_test, ridge_preds_test), r2_score(y_test, xgb_preds_test),
                   r2_score(y_test, lgb_preds_test),   r2_score(y_test, ensemble_preds_test)]
colors = ['#d9534f', '#5cb85c', '#5bc0de', '#f0ad4e']
fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.bar(model_names_bar, r2_scores_bar, color=colors, edgecolor='black', width=0.5)
ax.set_ylim(0.60, 0.80)
ax.set_ylabel("R² Score")
ax.set_title("Model Comparison — R² on Test Set", fontsize=13, fontweight='bold')
for bar, score in zip(bars, r2_scores_bar):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
            f"{score:.4f}", ha='center', va='bottom', fontsize=10)
plt.tight_layout()
plt.show()

# Feature importance — XGBoost top 20
importance_df = pd.DataFrame({
    'feature':    X_train_tree.columns,
    'importance': xgb_model.feature_importances_
}).sort_values('importance', ascending=False).head(20)
fig, ax = plt.subplots(figsize=(10, 7))
ax.barh(importance_df['feature'][::-1], importance_df['importance'][::-1],
        color='steelblue', edgecolor='none')
ax.set_xlabel("Importance Score")
ax.set_title("Top 20 Feature Importances — XGBoost", fontsize=13, fontweight='bold')
plt.tight_layout()
plt.show()

# Popularity distribution
fig, axes = plt.subplots(1, 2, figsize=(14, 4))
axes[0].hist(np.expm1(y_train), bins=100, color='steelblue', edgecolor='none', alpha=0.8)
axes[0].set_xlabel("popularity")
axes[0].set_ylabel("Count")
axes[0].set_title("Raw Popularity Distribution (train)")
axes[1].hist(y_train, bins=100, color='steelblue', edgecolor='none', alpha=0.8)
axes[1].set_xlabel("log(popularity)")
axes[1].set_ylabel("Count")
axes[1].set_title("Log Popularity Distribution (train)")
plt.suptitle("Target Distribution Before and After Log Transform",
             fontsize=13, fontweight='bold')
plt.tight_layout()
plt.show()

# Correlation heatmap
corr_df = X_train_tree.copy()
corr_df['log_popularity'] = y_train.values
top_corr_cols = (corr_df.corr()['log_popularity']
                 .drop('log_popularity').abs()
                 .sort_values(ascending=False).head(15).index.tolist())
fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(corr_df[top_corr_cols + ['log_popularity']].corr(),
            annot=True, fmt=".2f", cmap='coolwarm',
            center=0, ax=ax, linewidths=0.5)
ax.set_title("Correlation Heatmap — Top 15 Features vs log(popularity)",
             fontsize=12, fontweight='bold')
plt.tight_layout()
plt.show()

# Regression line plots — original popularity space
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for ax, (name, preds) in zip(axes, models_plot):
    actual_orig = np.expm1(y_test)
    pred_orig   = np.expm1(preds)
    cap  = np.percentile(actual_orig, 99)
    mask = actual_orig <= cap
    ax.scatter(actual_orig[mask], pred_orig[mask],
               alpha=0.1, s=1, color='steelblue')
    ax.plot([0, cap], [0, cap], 'r--', linewidth=1.5, label='Perfect fit')
    ax.set_xlabel("Actual popularity")
    ax.set_ylabel("Predicted popularity")
    ax.set_title(f"{name}  (R²={r2_score(y_test, preds):.4f})")
    ax.legend()
plt.suptitle("Regression Line Plots — Original Popularity Scale (Test Set)",
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()
# Residual density cloud
plt.figure(figsize=(12, 6))
for name, preds in models_plot:
    sns.kdeplot(y_test - preds, label=f'Residuals {name}', fill=True, alpha=0.3)
plt.axvline(0, color='black', linestyle='--')
plt.title("Error Density Cloud (Residuals)", fontsize=14, fontweight='bold')
plt.xlabel("Prediction Error")
plt.ylabel("Density")
plt.legend()
plt.show()
# CV vs Val vs Test R²
model_names_ov = ["Ridge", "XGBoost", "LightGBM"]
cv_r2s   = [cv_scores_ridge.mean(), cv_scores_xgb.mean(), cv_scores_lgb.mean()]
val_r2s  = [ridge_val_r2,           xgb_val_r2,           lgb_val_r2]
test_r2s = [r2_score(y_test, ridge_preds_test),
            r2_score(y_test, xgb_preds_test),
            r2_score(y_test, lgb_preds_test)]
x     = np.arange(len(model_names_ov))
width = 0.25
fig, ax = plt.subplots(figsize=(9, 5))
ax.bar(x - width, cv_r2s,   width, label='CV R²',  color='#5cb85c', edgecolor='black')
ax.bar(x,         val_r2s,  width, label='Val R²', color='#5bc0de', edgecolor='black')
ax.bar(x + width, test_r2s, width, label='Test R²',color='#f0ad4e', edgecolor='black')
ax.set_xticks(x)
ax.set_xticklabels(model_names_ov)
ax.set_ylim(0.60, 0.80)
ax.set_ylabel("R² Score")
ax.set_title("CV vs Validation vs Test R² — Overfitting Check",
             fontsize=12, fontweight='bold')
ax.legend()
plt.tight_layout()
plt.show()
# total execution time
total_end_time = time.time()
print(f"Total Execution Time: {round((total_end_time - start_time_total)/60, 2)} minutes")

# Save everything learned from train
pipeline = {
    'scaler':              scaler,
    'tfidf':               tfidf,
    'ridge':               ridge,
    'xgb_model':           xgb_model,
    'lgb_model':           lgb_model,
    'top_genres':          top_genres,
    'lang_freq_train':     lang_freq_train,
    'year_mode':           year_mode,
    'upper_cap':           upper_cap,
    'C':                   C,
    'm':                   m,
    'feature_cols':        list(X_train.columns),
    'high_corr_cols':      high_corr_cols,
    'train_medians':       {col: X_train[col].median() for col in X_train.columns},
    'ohe_categories':      ohe_categories,
    'emotion_group_medians':  emotion_group_medians,
    'emotion_global_medians': emotion_global_medians,
    'lgb_val_r2':          lgb_val_r2,
    'xgb_val_r2':          xgb_val_r2,
}

with open('ms1_pipeline.pkl', 'wb') as f:
    pickle.dump(pipeline, f)

print("MS1 pipeline saved.")