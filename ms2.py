

import pandas as pd
import numpy as np
import pickle, time, warnings
from collections import Counter

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay,
                             f1_score, precision_score, recall_score)
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.feature_extraction.text import TfidfVectorizer
import scipy.sparse as sp
from scipy.sparse import hstack as sp_hstack, csr_matrix
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)   # suppress per-trial noise
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

warnings.filterwarnings('ignore')

# ── Plot style ────────────────────────────────────────────────────────
plt.style.use('dark_background')
plt.rcParams.update({
    'figure.dpi':       130,
    'font.size':        10,
    'axes.titlesize':   12,
    'axes.titleweight': 'bold',
    'axes.edgecolor':   '#444444',
    'axes.linewidth':   0.8,
})
PALETTE = ['#E74C3C', '#2ECC71', '#3498DB', '#F39C12', '#9B59B6', '#1ABC9C']
ORDER   = ['Very Low', 'Low', 'Medium', 'High']

# ════════════════════════════════════════════════════════════════════
#  HELPERS
# ════════════════════════════════════════════════════════════════════
def safe_split(val, sep=','):
    if pd.isna(val) or str(val).strip() == '': return []
    return [x.strip() for x in str(val).split(sep) if x.strip()]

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

def tick(msg):
    print(f"  ✔  {msg}")

# ════════════════════════════════════════════════════════════════════
# score for evaluating models — combines test accuracy + macro F1, penalises overfit > 5 %
# ════════════════════════════════════════════════════════════════════
def composite_score(acc_tr, acc_te, f1_mac):
    gap     = acc_tr - acc_te
    penalty = max(0.0, gap - 0.05) * 2.0
    return 0.5 * f1_mac + 0.5 * acc_te - penalty

# ════════════════════════════════════════════════════════════════════
#  1.  LOAD & CLEAN
# ════════════════════════════════════════════════════════════════════
section("1 · LOADING DATA")
t0_total   = time.time()
TARGET_COL = 'popularityLevel'

try:
    df = pd.read_csv('train_data.csv', engine='pyarrow')
except Exception:
    df = pd.read_csv('train_data.csv', low_memory=False)
tick(f"Loaded  {df.shape[0]:,} rows × {df.shape[1]} cols")

before = len(df)
df.drop_duplicates(inplace=True)
df.dropna(subset=[TARGET_COL], inplace=True)
df = df[df['quality'] != 'spam_confident'].copy()
df = df[df['status']  == 'Released'].copy()
tick(f"Cleaned → {len(df):,} rows  (dropped {before-len(df):,})")

VALID = {'Very Low','Low','Medium','High'}
df[TARGET_COL] = df[TARGET_COL].astype(str).str.strip()
if not set(df[TARGET_COL].unique()).issubset(VALID):
    remap = {'verylow':'Very Low','very_low':'Very Low','very low':'Very Low',
             'low':'Low','medium':'Medium','mid':'Medium',
             'high':'High','0':'Very Low','1':'Low','2':'Medium','3':'High'}
    df[TARGET_COL] = df[TARGET_COL].apply(lambda x: remap.get(x.lower(), x))
df = df[df[TARGET_COL].isin(VALID)].copy()
tick(f"Classes : {df[TARGET_COL].value_counts().to_dict()}")

# ════════════════════════════════════════════════════════════════════
#  2.  FEATURE ENGINEERING
# ════════════════════════════════════════════════════════════════════
section("2 · FEATURE ENGINEERING")

df['runtime'] = df['runtime'].clip(0,600).replace(0,np.nan)
df['revenue'] = df['revenue'].clip(0).replace(0,np.nan)
df['budget']  = df['budget'].clip(0).replace(0,np.nan)
df['budget_missing']  = df['budget'].isna().astype(int)
df['revenue_missing'] = df['revenue'].isna().astype(int)
df['runtime_missing'] = df['runtime'].isna().astype(int)

for c in ['tagline','overview','backdrop_path','poster_path',
          'homepage','title','original_title']:
    df[c] = df[c].fillna('').astype(str).str.strip() if c in df.columns else ''

df['original_language'] = df['original_language'].fillna('unknown').astype(str).str.lower().str.strip()
for c in ['genres','spoken_languages','production_companies','production_countries']:
    df[c] = df[c].fillna('')

df['genres_list']    = df['genres'].str.split(',').apply(lambda x: [i.strip() for i in x if i.strip()])
df['languages_list'] = df['spoken_languages'].str.split(',').apply(lambda x: [i.strip() for i in x if i.strip()])
df['companies_list'] = df['production_companies'].str.split(',').apply(lambda x: [i.strip() for i in x if i.strip()])
df['countries_list'] = df['production_countries'].str.split(',').apply(lambda x: [i.strip() for i in x if i.strip()])

df['release_date'] = pd.to_datetime(df['release_date'], errors='coerce')
df['adult']      = df['adult'].astype(str).str.lower().map({'true':1,'false':0}).fillna(0).astype(int)
df['theatrical'] = df['theatrical'].fillna(False).astype(bool).astype(int)
df['status']     = df['status'].fillna('Unknown').astype(str).str.strip()
df['quality']    = df['quality'].fillna('real_uncertain').astype(str).str.strip()

df['genre_count']      = df['genres_list'].apply(len)
df['language_count']   = df['languages_list'].apply(len)
df['company_count']    = df['companies_list'].apply(len)
df['country_count']    = df['countries_list'].apply(len)
df['is_international'] = (df['language_count']>1).astype(int)
df['is_coproduction']  = (df['country_count']>1).astype(int)
df['is_english']       = df['spoken_languages'].str.contains('English', case=False, na=False).astype(int)

MAJORS = 'Warner Bros|Universal|Walt Disney|Paramount|Sony|Columbia|20th Century|Netflix|Amazon'
df['is_major_studio'] = df['production_companies'].str.contains(MAJORS, case=False, na=False).astype(int)

df['release_year']   = df['release_date'].dt.year
df['release_month']  = df['release_date'].dt.month
df['release_season'] = df['release_month'].apply(get_season)
df['release_era']    = pd.cut(
    df['release_year'].fillna(0),
    bins=[0,1950,1970,1990,2000,2010,2020,2030],
    labels=['Pre-1950','1950s-60s','1970s-80s','1990s','2000s','2010s','2020s']
).astype(str)

df['log_budget']      = np.log1p(df['budget'].fillna(0))
df['log_revenue']     = np.log1p(df['revenue'].fillna(0))
df['log_vote_count']  = np.log1p(df['vote_count'].fillna(0))
df['budget_x_major']  = df['log_budget']  * df['is_major_studio']
df['revenue_x_major'] = df['log_revenue'] * df['is_major_studio']
df['budget_x_eng']    = df['log_budget']  * df['is_english']
df['vote_x_major']    = df['log_vote_count'] * df['is_major_studio']
df['vote_x_english']  = df['log_vote_count'] * df['is_english']
df['quality_x_vote']  = df['log_vote_count'] * df['quality'].map(
    {'spam_uncertain':0,'stub_uncertain':1,'stub_legitimate':2,
     'real_uncertain':3,'real_likely':4,'real_confident':5}).fillna(0)

QMAP = {'spam_uncertain':0,'stub_uncertain':1,'stub_legitimate':2,
        'real_uncertain':3,'real_likely':4,'real_confident':5}
df['quality_encoded']     = df['quality'].map(QMAP).fillna(0).astype(int)
df['overview_word_count'] = df['overview'].str.split().str.len().fillna(0)
df['has_tagline']  = (df['tagline'].str.strip()    != '').astype(int)
df['has_homepage'] = (df['homepage'].str.strip()   != '').astype(int)
df['has_poster']   = (df['poster_path'].str.strip()!= '').astype(int)

df['title_word_count']    = df['title'].str.split().str.len().fillna(0).astype(int)
df['title_char_count']    = df['title'].str.len().fillna(0).astype(int)
df['tagline_word_count']  = df['tagline'].str.split().str.len().fillna(0).astype(int)

overview_series   = df['overview'].copy()
tagline_series    = df['tagline'].copy()
lang_series       = df['original_language'].copy()
vote_avg_series   = df['vote_average'].copy()
vote_count_series = df['vote_count'].copy()
tick("Feature engineering done")

# ════════════════════════════════════════════════════════════════════
#  3.  EDA PLOTS
# ════════════════════════════════════════════════════════════════════
section("3 · EDA PLOTS")

counts = df[TARGET_COL].value_counts().reindex(ORDER, fill_value=0)

fig, axes = plt.subplots(1, 2, figsize=(13,5))
fig.suptitle("Target Distribution — popularityLevel", fontsize=14)
bars = axes[0].bar(counts.index, counts.values,
                   color=PALETTE[:4], edgecolor='white', linewidth=1.2)
axes[0].set_xlabel("Popularity Class"); axes[0].set_ylabel("Count")
axes[0].set_title("Class Frequency")
axes[0].yaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f'{int(x):,}'))
for b,v in zip(bars, counts.values):
    axes[0].text(b.get_x()+b.get_width()/2, b.get_height()+len(df)*0.004,
                 f"{v:,}\n{v/len(df)*100:.1f}%", ha='center', fontsize=9)
axes[1].pie(counts.values, labels=counts.index, colors=PALETTE[:4],
            autopct='%1.1f%%', startangle=90,
            wedgeprops={'edgecolor':'white','linewidth':1.5})
axes[1].set_title("Class Share")
plt.tight_layout(); plt.show()

fig, axes = plt.subplots(1, 3, figsize=(16,5))
fig.suptitle("Key Features per Popularity Class")
for ax, feat, label in zip(axes,
        ['log_vote_count','log_budget','log_revenue'],
        ['log(Vote Count)','log(Budget)','log(Revenue)']):
    sns.boxplot(data=df, x=TARGET_COL, y=feat, order=ORDER,
                palette=PALETTE[:4], ax=ax, linewidth=1.2,
                flierprops=dict(marker='o',markersize=1,alpha=0.3))
    ax.set_xlabel(""); ax.set_ylabel(label); ax.set_title(label)
plt.tight_layout(); plt.show()

era_order = ['Pre-1950','1950s-60s','1970s-80s','1990s','2000s','2010s','2020s']
ct = (df.groupby(['release_era',TARGET_COL]).size()
        .unstack(fill_value=0).reindex(era_order,fill_value=0)[ORDER])
ct_pct = ct.div(ct.sum(axis=1), axis=0)*100
fig, axes = plt.subplots(1, 2, figsize=(16,5))
fig.suptitle("Release Era vs Popularity Class")
ct.plot(kind='bar', ax=axes[0], color=PALETTE[:4], edgecolor='white', linewidth=0.8)
axes[0].set_title("Count by Era"); axes[0].set_xlabel("")
axes[0].tick_params(axis='x', rotation=35)
axes[0].legend(title='Class', bbox_to_anchor=(1,1))
axes[0].yaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f'{int(x):,}'))
ct_pct.plot(kind='bar', stacked=True, ax=axes[1], color=PALETTE[:4], edgecolor='white', linewidth=0.8)
axes[1].set_title("% Share by Era"); axes[1].set_xlabel("")
axes[1].tick_params(axis='x', rotation=35); axes[1].set_ylabel("Percentage")
axes[1].legend(title='Class', bbox_to_anchor=(1,1))
plt.tight_layout(); plt.show()

num_cols = ['log_vote_count','log_budget','log_revenue','genre_count',
            'company_count','is_major_studio','quality_encoded',
            'overview_word_count','is_english','vote_x_major','runtime']
num_cols = [c for c in num_cols if c in df.columns]
fig, ax = plt.subplots(figsize=(11,9))
sns.heatmap(df[num_cols].corr(), annot=True, fmt='.2f', cmap='coolwarm',
            center=0, ax=ax, linewidths=0.4, annot_kws={'size':8})
ax.set_title("Feature Correlation Heatmap")
plt.tight_layout(); plt.show()

df_g   = df[[TARGET_COL,'genres_list']].explode('genres_list')
df_g   = df_g[df_g['genres_list'] != '']
top10g = df_g['genres_list'].value_counts().head(10).index
g_ct   = (df_g[df_g['genres_list'].isin(top10g)]
           .groupby(['genres_list',TARGET_COL]).size()
           .unstack(fill_value=0).reindex(columns=ORDER, fill_value=0))
fig, ax = plt.subplots(figsize=(13,6))
g_ct.plot(kind='bar', ax=ax, color=PALETTE[:4], edgecolor='white', linewidth=0.8)
ax.set_title("Top 10 Genres — Count per Popularity Class")
ax.set_xlabel("Genre"); ax.set_ylabel("Count")
ax.tick_params(axis='x', rotation=35); ax.legend(title='Class')
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f'{int(x):,}'))
plt.tight_layout(); plt.show()

tick("All EDA plots shown")

# ════════════════════════════════════════════════════════════════════
#  4.  TRAIN / TEST SPLIT  80 / 20
# ════════════════════════════════════════════════════════════════════
section("4 · TRAIN / TEST SPLIT  (80 / 20 stratified)")

DROP = ['id','imdb_id','backdrop_path','poster_path',
        'homepage','overview','tagline','title','original_title',
        'genres','spoken_languages',
        'production_companies','production_countries','release_date','release_month',
        'quality','original_language',
        'languages_list','companies_list','countries_list', TARGET_COL]

X = df.drop(columns=[c for c in DROP if c in df.columns])
y = df[TARGET_COL]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y)

train_idx = X_train.index
test_idx  = X_test.index
tick(f"Train: {len(X_train):,}   Test: {len(X_test):,}")

# ════════════════════════════════════════════════════════════════════
#  5.  POST-SPLIT PREPROCESSING
# ════════════════════════════════════════════════════════════════════
section("5 · PREPROCESSING  ")

all_g      = [g for gl in X_train['genres_list'] for g in gl]
top_genres = [g for g,_ in Counter(all_g).most_common(10)]
for sx in [X_train, X_test]:
    for g in top_genres:
        sx[f"genre_{g.lower().replace(' ','_')}"] = sx['genres_list'].apply(
            lambda x, gg=g: 1 if gg in x else 0)
for sx in [X_train, X_test]:
    sx.drop(columns=['genres_list'], inplace=True)
tick(f"Top genres: {top_genres}")

year_mode = int(X_train['release_year'].mode()[0])
for sx in [X_train, X_test]:
    sx['release_year'] = sx['release_year'].fillna(year_mode)

emotion_cols = [c for c in X_train.columns if c.startswith('movie_')]
emo_grp_med  = {}
emo_glob_med = {}
for col in emotion_cols:
    gm  = X_train.groupby('quality_encoded')[col].median()
    glo = X_train[col].median()
    emo_grp_med[col]  = gm
    emo_glob_med[col] = glo
    for sx in [X_train, X_test]:
        sx[col] = sx[col].fillna(sx['quality_encoded'].map(gm)).fillna(glo)

num_meds = {}
for col in X_train.select_dtypes(include=[np.number]).columns:
    m = X_train[col].median()
    num_meds[col] = m
    X_train[col]  = X_train[col].fillna(m)
    X_test[col]   = X_test[col].fillna(m)

ohe_info = {}
for col in ['status','release_season','release_era']:
    if col not in X_train.columns: continue
    cats = X_train[col].unique().tolist()
    mode = X_train[col].mode()[0]
    ohe_info[col] = {'categories':cats, 'mode':mode}
    for sx in [X_train, X_test]:
        vals = sx[col].where(sx[col].isin(cats), other=mode)
        dum  = pd.get_dummies(vals, prefix=col[:6])
        for cat in cats:
            dc = f"{col[:6]}_{cat}"
            if dc not in dum.columns: dum[dc] = 0
        exp = [f"{col[:6]}_{cat}" for cat in cats]
        dum = dum[[c for c in exp if c in dum.columns]]
        dum.index = sx.index
        sx[list(dum.columns)] = dum.values
    for sx in [X_train, X_test]:
        sx.drop(columns=[col], inplace=True)

lang_freq    = lang_series.loc[train_idx].value_counts(normalize=True)
X_train['lang_freq'] = lang_series.loc[train_idx].map(lang_freq).fillna(0).values
X_test['lang_freq']  = lang_series.loc[test_idx].map(lang_freq).fillna(0).values

vat_med = vote_avg_series.loc[train_idx].median()
vct_med = vote_count_series.loc[train_idx].median()
va_f    = vote_avg_series.fillna(vat_med)
vc_f    = vote_count_series.fillna(vct_med)
C_wr    = va_f.loc[train_idx].mean()
m_wr    = vc_f.loc[train_idx].quantile(0.10)
for idx, sx in [(train_idx, X_train),(test_idx, X_test)]:
    sx['weighted_rating'] = wr(vc_f.loc[idx].values, va_f.loc[idx].values, m_wr, C_wr)

for idx, sx in [(train_idx, X_train),(test_idx, X_test)]:
    sx['vote_average'] = va_f.loc[idx].values
    sx['vote_count']   = vc_f.loc[idx].values
    sx['log_vote_count'] = np.log1p(vc_f.loc[idx].values)

bin_c  = [c for c in X_train.columns if set(X_train[c].dropna().unique()).issubset({0,1})]
ord_c  = ['quality_encoded']
cont_c = [c for c in X_train.columns if c not in bin_c and c not in ord_c]
for c in bin_c:
    for s in [X_train,X_test]: s[c] = s[c].fillna(0)
for c in ord_c:
    fb = X_train[c].mode()[0]
    for s in [X_train,X_test]: s[c] = s[c].fillna(fb)
for c in cont_c:
    fb = X_train[c].median()
    for s in [X_train,X_test]: s[c] = s[c].fillna(fb)

X_train = X_train.select_dtypes(include=[np.number])
X_test  = X_test.select_dtypes(include=[np.number])
for sx in [X_train, X_test]:
    fc = sx.select_dtypes('float64').columns
    sx[fc] = sx[fc].astype(np.float32)

tick(f"Feature count: {X_train.shape[1]}   "
     f"Nulls: train={X_train.isnull().sum().sum()} "
     f"test={X_test.isnull().sum().sum()}")

scaler   = StandardScaler()
X_tr_sc  = scaler.fit_transform(X_train).astype(np.float32)
X_te_sc  = scaler.transform(X_test).astype(np.float32)

tfidf = TfidfVectorizer(max_features=200, stop_words='english', lowercase=True)
tfidf_tr = tfidf.fit_transform(overview_series.loc[train_idx]).astype(np.float32)
tfidf_te = tfidf.transform(overview_series.loc[test_idx]).astype(np.float32)

tfidf_tag = TfidfVectorizer(max_features=50, stop_words='english', lowercase=True)
tfidf_tag_tr = tfidf_tag.fit_transform(tagline_series.loc[train_idx]).astype(np.float32)
tfidf_tag_te = tfidf_tag.transform(tagline_series.loc[test_idx]).astype(np.float32)

tfidf_cols     = [f"tfidf_{w}"     for w in tfidf.get_feature_names_out()]
tfidf_tag_cols = [f"tfidf_tag_{w}" for w in tfidf_tag.get_feature_names_out()]
all_tfidf_cols = tfidf_cols + tfidf_tag_cols

X_tr_combined = sp_hstack([csr_matrix(X_tr_sc), tfidf_tr, tfidf_tag_tr]).astype(np.float32)
X_te_combined = sp_hstack([csr_matrix(X_te_sc), tfidf_te, tfidf_tag_te]).astype(np.float32)
tick(f"TF-IDF: overview={tfidf_tr.shape[1]}  tagline={tfidf_tag_tr.shape[1]}")

le   = LabelEncoder()
y_tr = le.fit_transform(y_train)
y_te = le.transform(y_test)
tick(f"Classes: {list(le.classes_)}")

tick("Computing feature importances …")
rf_imp = RandomForestClassifier(n_estimators=80, max_depth=10, n_jobs=-1, random_state=42)
rf_imp.fit(X_train, y_tr)
imp = (pd.DataFrame({'feature':X_train.columns, 'importance':rf_imp.feature_importances_})
         .sort_values('importance', ascending=False).head(20))
fig, ax = plt.subplots(figsize=(10,7))
ax.barh(imp['feature'][::-1], imp['importance'][::-1], color='steelblue', edgecolor='none')
ax.set_xlabel("Mean Decrease in Impurity")
ax.set_title("Top 20 Feature Importances — Random Forest")
plt.tight_layout(); plt.show()
tick(f"Top 5 features: {imp['feature'].head(5).tolist()}")

# ════════════════════════════════════════════════════════════════════
#  6.  TRAIN 6 CLASSIFIERS
# ════════════════════════════════════════════════════════════════════
section("6 · MODEL TRAINING")

results = []

def fit_eval(name, model, Xtr, ytr, Xte, yte, sw=None):
    print(f"  Training {name} …", end='', flush=True)
    t0 = time.time()
    if sw is not None:
        model.fit(Xtr, ytr, sample_weight=sw)
    else:
        model.fit(Xtr, ytr)
    t_tr = time.time()-t0

    t0      = time.time()
    pred_tr = model.predict(Xtr)
    pred_te = model.predict(Xte)
    t_te    = time.time()-t0

    acc_tr  = accuracy_score(ytr,  pred_tr)
    acc_te  = accuracy_score(yte,  pred_te)
    f1_w    = f1_score(yte,        pred_te, average='weighted')
    f1_mac  = f1_score(yte,        pred_te, average='macro')
    prec    = precision_score(yte, pred_te, average='weighted', zero_division=0)
    rec     = recall_score(yte,    pred_te, average='weighted')
    gap     = acc_tr - acc_te
    comp    = composite_score(acc_tr, acc_te, f1_mac)
    verdict = ("✅ Good fit"        if gap < 0.03
               else "⚠️ Slight overfit" if gap < 0.08
               else "❌ Overfit")

    print(f"\r  ✔  {name:30s}  "
          f"TrainAcc={acc_tr:.4f}  TestAcc={acc_te:.4f}  "
          f"F1w={f1_w:.4f}  F1mac={f1_mac:.4f}  Score={comp:.4f}  Gap={gap:+.4f}  {verdict}")

    results.append({'name':name,'train_acc':acc_tr,'accuracy':acc_te,
                    'f1':f1_w, 'f1_macro':f1_mac, 'composite':comp,
                    'precision':prec,'recall':rec,
                    'train_time':t_tr,'test_time':t_te,
                    'model':model,'preds':pred_te,'preds_tr':pred_tr})

rng = np.random.RandomState(42)

CW_MODERATE = {0:10, 1:4, 2:3, 3:1}
CW_RF       = 'balanced'
CW_CAT      = {0:4, 1:2, 2:3, 3:1}

fit_eval("Logistic Regression",
         LogisticRegression(C=1.0, max_iter=200, tol=1e-3, solver='saga',
                            class_weight='balanced', n_jobs=-1, random_state=42),
         X_tr_combined, y_tr, X_te_combined, y_te)

fit_eval("Random Forest",
         RandomForestClassifier(n_estimators=200, max_depth=12,
                                min_samples_leaf=5, class_weight='balanced',
                                n_jobs=-1, random_state=42),
         X_tr_sc, y_tr, X_te_sc, y_te)

fit_eval("LightGBM",
         lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, max_depth=6,
                             num_leaves=63, subsample=0.8, colsample_bytree=0.8,
                             min_child_samples=20, class_weight='balanced',
                             n_jobs=-1, random_state=42, verbose=-1),
         X_tr_sc, y_tr, X_te_sc, y_te)

_xgb_sw = compute_sample_weight('balanced', y_tr)
fit_eval("XGBoost",
         xgb.XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=6,
                            subsample=0.8, colsample_bytree=0.8,
                            tree_method='hist', eval_metric='mlogloss',
                            n_jobs=-1, random_state=42, verbosity=0),
         X_tr_sc, y_tr, X_te_sc, y_te, sw=_xgb_sw)

fit_eval("SGD (Logistic)",
         SGDClassifier(loss='log_loss', penalty='elasticnet', alpha=1e-4,
                       l1_ratio=0.15, max_iter=1000, tol=1e-3,
                       class_weight='balanced', n_jobs=-1, random_state=42),
         X_tr_combined, y_tr, X_te_combined, y_te)

fit_eval("CatBoost",
         CatBoostClassifier(iterations=300, depth=6, learning_rate=0.1,
                            loss_function='MultiClass', eval_metric='Accuracy',
                            class_weights={0:4,1:2,2:3,3:1},
                            random_seed=42, verbose=0, thread_count=-1),
         X_tr_sc, y_tr, X_te_sc, y_te)

section("  ENSEMBLE — Weighted Voting  (RF×1 + LGBM×1 + XGB×1 + CatBoost×3)")

class PreFittedVoting:
    def __init__(self, models, weights):
        self.models  = models
        self.weights = weights
    def fit(self, X, y): pass
    def predict(self, X):
        proba = sum(w * m.predict_proba(X)
                    for m, w in zip(self.models, self.weights))
        return np.argmax(proba, axis=1)

rf_m   = results[1]['model']
lgbm_m = results[2]['model']
xgb_m  = results[3]['model']
cat_m  = results[5]['model']
ensemble = PreFittedVoting([rf_m, lgbm_m, xgb_m, cat_m], weights=[1,1,1,3])
fit_eval("Ensemble (Voting)", ensemble, X_tr_sc, y_tr, X_te_sc, y_te)

# ════════════════════════════════════════════════════════════════════
#  8.  HYPERPARAMETER TUNING — OPTUNA
# ════════════════════════════════════════════════════════════════════
section("8 · HYPERPARAMETER TUNING  (Optuna)")

SUB_TR = 80_000
SUB_TE = 25_000
idx_tr = rng.choice(len(X_tr_sc), min(SUB_TR, len(X_tr_sc)), replace=False)
idx_te = rng.choice(len(X_te_sc), min(SUB_TE, len(X_te_sc)), replace=False)

Xtr_sc_s    = X_tr_sc[idx_tr]
ytr_s       = y_tr[idx_tr]
Xte_sc_s    = X_te_sc[idx_te]
yte_s       = y_te[idx_te]
Xtr_comb_s  = X_tr_combined[idx_tr]
Xte_comb_s  = X_te_combined[idx_te]

CAT_SUB_TR = 30_000
CAT_SUB_TE = 10_000
cat_idx_tr = rng.choice(len(X_tr_sc), min(CAT_SUB_TR, len(X_tr_sc)), replace=False)
cat_idx_te = rng.choice(len(X_te_sc), min(CAT_SUB_TE, len(X_te_sc)), replace=False)
Xtr_sc_cat  = X_tr_sc[cat_idx_tr]
ytr_cat     = y_tr[cat_idx_tr]
Xte_sc_cat  = X_te_sc[cat_idx_te]
yte_cat     = y_te[cat_idx_te]

N_TRIALS     = 40
N_TRIALS_CAT = 25

hp_results  = []
best_params = {}

def run_optuna(name, objective_fn, n_trials=N_TRIALS, timeout=None):

    print(f"\n  [{name}]  Optuna — {n_trials} trials"
          + (f"  (timeout={timeout}s)" if timeout else ""))
    study = optuna.create_study(
        direction='maximize',
        sampler=optuna.samplers.TPESampler(seed=42)
    )
    study.optimize(objective_fn, n_trials=n_trials,
                   timeout=timeout, show_progress_bar=False,
                   catch=(Exception,))
    if study.best_trial is None:
        print(f"  ⚠  {name}: no successful trials — keeping defaults")
        best_params[name] = {}
        return {}
    best = study.best_params
    best_val = study.best_value
    print(f"  ✔  {name} best → {best}  score={best_val:.4f}")
    for t in study.trials:
        hp_results.append({
            'label':    f"{name} trial_{t.number}",
            'accuracy': t.value if t.value is not None else 0,
            'train_time': t.duration.total_seconds() if t.duration else 0
        })
    best_params[name] = best
    return best

def lr_objective(trial):
    C        = trial.suggest_categorical('C',        [0.01, 0.1, 1.0, 5.0, 10.0])
    penalty  = trial.suggest_categorical('penalty',  ['l1', 'l2', None])
    max_iter = trial.suggest_categorical('max_iter', [50, 100, 200])
    tol      = trial.suggest_categorical('tol',      [1e-4, 1e-3, 1e-2])
    mdl = LogisticRegression(C=C, penalty=penalty, max_iter=max_iter, tol=tol,
                             solver='saga', class_weight=CW_MODERATE,
                             n_jobs=-1, random_state=42)
    mdl.fit(Xtr_comb_s, ytr_s)
    acc_tr  = accuracy_score(ytr_s, mdl.predict(Xtr_comb_s))
    pred_te = mdl.predict(Xte_comb_s)
    acc_te  = accuracy_score(yte_s, pred_te)
    f1_mac  = f1_score(yte_s, pred_te, average='macro')
    return composite_score(acc_tr, acc_te, f1_mac)

run_optuna('LR', lr_objective)

def rf_objective(trial):
    n_est   = trial.suggest_categorical('n_estimators',     [100, 200, 300, 500])
    depth   = trial.suggest_categorical('max_depth',        [10, 15, 20, None])
    leaf    = trial.suggest_categorical('min_samples_leaf', [1, 3, 5, 10])
    feats   = trial.suggest_categorical('max_features',     ['sqrt', 'log2'])
    mdl = RandomForestClassifier(n_estimators=n_est, max_depth=depth,
                                  min_samples_leaf=leaf, max_features=feats,
                                  class_weight=CW_RF, n_jobs=-1, random_state=42)
    mdl.fit(Xtr_sc_s, ytr_s)
    acc_tr  = accuracy_score(ytr_s, mdl.predict(Xtr_sc_s))
    pred_te = mdl.predict(Xte_sc_s)
    acc_te  = accuracy_score(yte_s, pred_te)
    f1_mac  = f1_score(yte_s, pred_te, average='macro')
    return composite_score(acc_tr, acc_te, f1_mac)

run_optuna('RF', rf_objective)


def lgbm_objective(trial):
    lr     = trial.suggest_categorical('learning_rate', [0.03, 0.05, 0.1, 0.15, 0.2])
    n_est  = trial.suggest_categorical('n_estimators',  [200, 400, 600, 800])
    leaves = trial.suggest_categorical('num_leaves',    [63, 127, 255])
    reg_l  = trial.suggest_categorical('reg_lambda',    [0.1, 1.0, 5.0, 10.0])
    mdl = lgb.LGBMClassifier(learning_rate=lr, n_estimators=n_est,
                               num_leaves=leaves, reg_lambda=reg_l,
                               min_child_samples=30,   # anti-overfit guard
                               subsample=0.8, colsample_bytree=0.8,
                               class_weight=CW_MODERATE,
                               n_jobs=-1, random_state=42, verbose=-1)
    mdl.fit(Xtr_sc_s, ytr_s)
    acc_tr  = accuracy_score(ytr_s, mdl.predict(Xtr_sc_s))
    pred_te = mdl.predict(Xte_sc_s)
    acc_te  = accuracy_score(yte_s, pred_te)
    f1_mac  = f1_score(yte_s, pred_te, average='macro')
    return composite_score(acc_tr, acc_te, f1_mac)

run_optuna('LGBM', lgbm_objective)


_sw_s = np.array([CW_MODERATE[c] for c in ytr_s], dtype=np.float32)

def xgb_objective(trial):
    lr     = trial.suggest_categorical('learning_rate', [0.03, 0.05, 0.1, 0.15, 0.2])
    depth  = trial.suggest_categorical('max_depth',     [4, 6, 8, 10])
    n_est  = trial.suggest_categorical('n_estimators',  [200, 400, 600])
    reg_l  = trial.suggest_categorical('reg_lambda',    [0.5, 1.0, 5.0, 10.0])
    mdl = xgb.XGBClassifier(learning_rate=lr, max_depth=depth,
                              n_estimators=n_est, reg_lambda=reg_l,
                              subsample=0.8, colsample_bytree=0.8,
                              min_child_weight=5,   # anti-overfit guard
                              tree_method='hist', eval_metric='mlogloss',
                              n_jobs=-1, random_state=42, verbosity=0)
    mdl.fit(Xtr_sc_s, ytr_s, sample_weight=_sw_s)
    acc_tr  = accuracy_score(ytr_s, mdl.predict(Xtr_sc_s))
    pred_te = mdl.predict(Xte_sc_s)
    acc_te  = accuracy_score(yte_s, pred_te)
    f1_mac  = f1_score(yte_s, pred_te, average='macro')
    return composite_score(acc_tr, acc_te, f1_mac)

run_optuna('XGB', xgb_objective)

def sgd_objective(trial):
    alpha   = trial.suggest_categorical('alpha',    [1e-4, 5e-4, 1e-3, 5e-3])
    l1r     = trial.suggest_categorical('l1_ratio', [0.0, 0.1, 0.2, 0.5])
    penalty = trial.suggest_categorical('penalty',  ['l1', 'l2', 'elasticnet'])
    max_it  = trial.suggest_categorical('max_iter', [50, 100, 200])
    mdl = SGDClassifier(loss='log_loss', alpha=alpha, l1_ratio=l1r,
                        penalty=penalty, max_iter=max_it,
                        class_weight=CW_MODERATE, n_jobs=-1, random_state=42)
    mdl.fit(Xtr_comb_s, ytr_s)
    acc_tr  = accuracy_score(ytr_s, mdl.predict(Xtr_comb_s))
    pred_te = mdl.predict(Xte_comb_s)
    acc_te  = accuracy_score(yte_s, pred_te)
    f1_mac  = f1_score(yte_s, pred_te, average='macro')
    return composite_score(acc_tr, acc_te, f1_mac)

run_optuna('SGD', sgd_objective)

def cat_objective(trial):
    iters  = trial.suggest_categorical('iterations',    [200, 400, 600])
    depth  = trial.suggest_categorical('depth',         [4, 6, 8])
    lr     = trial.suggest_categorical('learning_rate', [0.05, 0.1, 0.15, 0.2])
    l2     = trial.suggest_categorical('l2_leaf_reg',   [1, 3, 5, 10])
    mdl = CatBoostClassifier(iterations=iters, depth=depth,
                              learning_rate=lr, l2_leaf_reg=l2,
                              loss_function='MultiClass',
                              class_weights=CW_CAT,
                              random_seed=42, verbose=0, thread_count=-1)
    mdl.fit(Xtr_sc_cat, ytr_cat)                    # smaller subset
    acc_tr  = accuracy_score(ytr_cat, mdl.predict(Xtr_sc_cat))
    pred_te = mdl.predict(Xte_sc_cat)
    acc_te  = accuracy_score(yte_cat, pred_te)
    f1_mac  = f1_score(yte_cat, pred_te, average='macro')
    return composite_score(acc_tr, acc_te, f1_mac)

run_optuna('CatBoost', cat_objective, n_trials=N_TRIALS_CAT, timeout=900)

hp_df = pd.DataFrame(hp_results)

# ════════════════════════════════════════════════════════════════════
#  RETRAIN ON FULL DATA WITH BEST PARAMS
# ════════════════════════════════════════════════════════════════════
section("8b · RETRAIN ON FULL DATA WITH BEST PARAMS")

bp_lr  = best_params.get('LR',  {})
bp_rf  = best_params.get('RF',  {})
bp_lgb = best_params.get('LGBM',{})
bp_xgb = best_params.get('XGB', {})
bp_sgd = best_params.get('SGD', {})


_cat_defaults = {'iterations': 500, 'depth': 6, 'learning_rate': 0.1, 'l2_leaf_reg': 3}
bp_cat = best_params.get('CatBoost', {}) or _cat_defaults
if not bp_cat:
    bp_cat = _cat_defaults
    print("  ⚠  CatBoost: using fallback defaults (Optuna may have been interrupted)")

fit_eval("LR (tuned)",
         LogisticRegression(**bp_lr, solver='saga',
                            class_weight=CW_MODERATE,
                            n_jobs=-1, random_state=42),
         X_tr_combined, y_tr, X_te_combined, y_te)

fit_eval("RF (tuned)",
         RandomForestClassifier(**bp_rf, class_weight=CW_RF,
                                n_jobs=-1, random_state=42),
         X_tr_sc, y_tr, X_te_sc, y_te)

fit_eval("LGBM (tuned)",
         lgb.LGBMClassifier(**bp_lgb,
                             min_child_samples=30,
                             subsample=0.8, colsample_bytree=0.8,
                             class_weight=CW_MODERATE,
                             n_jobs=-1, random_state=42, verbose=-1),
         X_tr_sc, y_tr, X_te_sc, y_te)

_xgb_sw_full = np.array([CW_MODERATE[c] for c in y_tr], dtype=np.float32)
fit_eval("XGB (tuned)",
         xgb.XGBClassifier(**bp_xgb,
                            subsample=0.8, colsample_bytree=0.8,
                            min_child_weight=5,
                            tree_method='hist', eval_metric='mlogloss',
                            n_jobs=-1, random_state=42, verbosity=0),
         X_tr_sc, y_tr, X_te_sc, y_te, sw=_xgb_sw_full)

fit_eval("SGD (tuned)",
         SGDClassifier(**bp_sgd, loss='log_loss',
                       class_weight=CW_MODERATE,
                       n_jobs=-1, random_state=42),
         X_tr_combined, y_tr, X_te_combined, y_te)

fit_eval("CatBoost (tuned)",
         CatBoostClassifier(
             **{k: v for k, v in bp_cat.items()},
             loss_function='MultiClass',
             class_weights=CW_CAT,
             random_seed=42, verbose=0, thread_count=-1),
         X_tr_sc, y_tr, X_te_sc, y_te)

# ── Ensemble All Tuned ──────────────────────────────────────────────
def get_model(name):
    for r in results:
        if r['name'] == name:
            return r['model']
    return None

lr_t   = get_model("LR (tuned)")
rf_t   = get_model("RF (tuned)")
lgbm_t = get_model("LGBM (tuned)")
xgb_t  = get_model("XGB (tuned)")
cat_t  = get_model("CatBoost (tuned)")

class SGDWrapper:
    def __init__(self, m, Xtr, Xte):
        self.m = m; self._Xtr = Xtr; self._Xte = Xte
    def predict_proba(self, X):
        if X.shape[0] == self._Xtr.shape[0]: return self.m.predict_proba(self._Xtr)
        return self.m.predict_proba(self._Xte)

sgd_t_m  = get_model("SGD (tuned)")
sgd_wrap = SGDWrapper(sgd_t_m, X_tr_combined, X_te_combined)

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

ensemble_full = FullEnsemble([rf_t, lgbm_t, xgb_t, cat_t], lr_t, sgd_wrap,
                              X_tr_combined, X_te_combined)
fit_eval("Ensemble (All tuned)", ensemble_full, X_tr_sc, y_tr, X_te_sc, y_te)

# ── Stacking ────────────────────────────────────────────────────────
section("8c · STACKING CLASSIFIER  (LR meta-learner)")

meta_idx = np.random.RandomState(42).choice(len(X_tr_sc),
                                              size=int(0.2*len(X_tr_sc)),
                                              replace=False)
X_sc_meta   = X_tr_sc[meta_idx]
X_comb_meta = X_tr_combined[meta_idx]
y_meta      = y_tr[meta_idx]

meta_models_cfg = [
    ('LR (tuned)',       X_comb_meta,  X_te_combined),
    ('RF (tuned)',       X_sc_meta,    X_te_sc),
    ('LGBM (tuned)',     X_sc_meta,    X_te_sc),
    ('XGB (tuned)',      X_sc_meta,    X_te_sc),
    ('SGD (tuned)',      X_comb_meta,  X_te_combined),
    ('CatBoost (tuned)', X_sc_meta,    X_te_sc),
]

meta_tr = np.hstack([get_model(n).predict_proba(Xtr) for n, Xtr, _   in meta_models_cfg])
meta_te = np.hstack([get_model(n).predict_proba(Xte) for n, _,   Xte in meta_models_cfg])

fit_eval("Stacking (LR meta)",
         LogisticRegression(C=0.5, max_iter=500, solver='lbfgs',
                            class_weight={0:8,1:8,2:5,3:1},
                            n_jobs=-1, random_state=42),
         meta_tr, y_meta, meta_te, y_te)

# ════════════════════════════════════════════════════════════════════
#  8.  RESULT PLOTS
# ════════════════════════════════════════════════════════════════════
section("8 · RESULT PLOTS")

names   = [r['name']       for r in results]
accs    = [r['accuracy']   for r in results]
tr_accs = [r['train_acc']  for r in results]
f1s     = [r['f1']         for r in results]
comps   = [r['composite']  for r in results]
precs   = [r['precision']  for r in results]
recs    = [r['recall']     for r in results]
trtimes = [r['train_time'] for r in results]
tetimes = [r['test_time']  for r in results]
N       = len(results)

import matplotlib.cm as cm
cols_n = [cm.tab20(i / max(N-1,1)) for i in range(N)]

def annotated_bar(ax, vals, names, colors, ylabel, title, fmt):
    bars = ax.bar(names, vals, color=colors, edgecolor='white', linewidth=1.2, width=0.55)
    ax.set_ylim(0, max(vals)*1.22); ax.set_ylabel(ylabel); ax.set_title(title)
    for b,v in zip(bars,vals):
        ax.text(b.get_x()+b.get_width()/2, b.get_height()+max(vals)*0.01,
                f"{v:{fmt}}", ha='center', fontsize=10, fontweight='bold')
    ax.tick_params(axis='x', rotation=15)

fig, ax = plt.subplots(figsize=(11,5))
annotated_bar(ax, accs, names, cols_n, "Accuracy",
              "Classification Accuracy — Test Set", ".4f")
plt.tight_layout(); plt.show()

# Composite Score bar (new — shows penalised ranking)
fig, ax = plt.subplots(figsize=(11,5))
annotated_bar(ax, comps, names, cols_n, "Composite Score",
              "Composite Score = 0.5×F1mac + 0.5×Acc − Overfit Penalty", ".4f")
plt.tight_layout(); plt.show()

fig, ax = plt.subplots(figsize=(11,5))
annotated_bar(ax, trtimes, names, cols_n, "Seconds", "Total Training Time", ".1f")
plt.tight_layout(); plt.show()

fig, ax = plt.subplots(figsize=(11,5))
annotated_bar(ax, tetimes, names, cols_n, "Seconds", "Total Test / Inference Time", ".3f")
plt.tight_layout(); plt.show()

x = np.arange(N); w = 0.35
fig, ax = plt.subplots(figsize=(13,5))
b1 = ax.bar(x-w/2, tr_accs, w, label='Train Accuracy', color='#3498DB', edgecolor='white')
b2 = ax.bar(x+w/2, accs,    w, label='Test Accuracy',  color='#E74C3C', edgecolor='white')
ax.set_xticks(x); ax.set_xticklabels(names, rotation=15, ha='right')
ax.set_ylabel("Accuracy"); ax.set_ylim(0,1.15)
ax.set_title("Train vs Test Accuracy — Overfit / Underfit Check")
ax.legend()
for b,v in zip(b1,tr_accs):
    ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.01, f"{v:.3f}", ha='center', fontsize=8)
for b,v in zip(b2,accs):
    ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.01, f"{v:.3f}", ha='center', fontsize=8)
plt.tight_layout(); plt.show()

gaps       = [r['train_acc']-r['accuracy'] for r in results]
gap_colors = ['#E74C3C' if g>=0.08 else '#F39C12' if g>=0.03 else '#2ECC71' for g in gaps]
fig, ax = plt.subplots(figsize=(11,4))
bars = ax.bar(names, gaps, color=gap_colors, edgecolor='white', width=0.55)
ax.axhline(0.03, color='#F39C12', linestyle='--', linewidth=1.2, label='Slight overfit (0.03)')
ax.axhline(0.08, color='#E74C3C', linestyle='--', linewidth=1.2, label='Overfit (0.08)')
ax.set_ylabel("Train Acc − Test Acc")
ax.set_title("Overfit Gap  (green=good · orange=slight · red=overfit)")
ax.legend(fontsize=8); ax.tick_params(axis='x', rotation=15)
for b,v in zip(bars,gaps):
    ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.001, f"{v:.4f}", ha='center', fontsize=9)
plt.tight_layout(); plt.show()

x = np.arange(N); w = 0.25
fig, ax = plt.subplots(figsize=(13,5))
ax.bar(x-w, precs, w, label='Precision', color='#3498DB', edgecolor='white')
ax.bar(x,   recs,  w, label='Recall',    color='#2ECC71', edgecolor='white')
ax.bar(x+w, f1s,   w, label='F1',        color='#E74C3C', edgecolor='white')
ax.set_xticks(x); ax.set_xticklabels(names, rotation=15, ha='right')
ax.set_ylim(0,1.15); ax.set_ylabel("Score")
ax.set_title("Precision · Recall · F1  (weighted avg) — Test Set")
ax.legend(); plt.tight_layout(); plt.show()

fig, axes = plt.subplots(2, 3, figsize=(18,11))
fig.suptitle("Confusion Matrices — Test Set", fontsize=14)
for ax, r in zip(axes.flatten(), results):
    cm_mat = confusion_matrix(y_te, r['preds'], labels=list(range(len(le.classes_))))
    disp   = ConfusionMatrixDisplay(cm_mat, display_labels=le.classes_)
    disp.plot(ax=ax, colorbar=False, cmap='Blues')
    ax.set_title(f"{r['name']}\nAcc={r['accuracy']:.4f}  Score={r['composite']:.4f}", fontsize=9)
for ax in axes.flatten()[N:]: ax.set_visible(False)
plt.tight_layout(); plt.show()

x = np.arange(len(ORDER)); w = 0.13
fig, ax = plt.subplots(figsize=(13,5))
for i,r in enumerate(results):
    cm_mat = confusion_matrix(y_te, r['preds'], labels=list(range(len(le.classes_))))
    pc = [cm_mat[j,j]/cm_mat[j,:].sum() if cm_mat[j,:].sum()>0 else 0 for j in range(len(ORDER))]
    ax.bar(x+i*w, pc, w, label=r['name'], color=cols_n[i], edgecolor='white', linewidth=0.8)
ax.set_xticks(x+w*(N-1)/2); ax.set_xticklabels(ORDER)
ax.set_ylabel("Per-Class Accuracy")
ax.set_title("Per-Class Accuracy by Model")
ax.legend(bbox_to_anchor=(1,1), fontsize=8); ax.set_ylim(0,1.18)
plt.tight_layout(); plt.show()

# Optuna trials scatter plot — score vs trial number per model
model_prefixes = ['LR', 'RF', 'LGBM', 'XGB', 'SGD', 'CatBoost']
fig, axes = plt.subplots(2, 3, figsize=(16,8))
fig.suptitle("Optuna Trials — Composite Score per Trial", fontsize=13)
for ax, pref in zip(axes.flatten(), model_prefixes):
    sub = hp_df[hp_df['label'].str.startswith(pref + ' ')]
    if sub.empty: ax.set_visible(False); continue
    ax.scatter(range(len(sub)), sub['accuracy'].values,
               c=sub['accuracy'].values, cmap='RdYlGn', s=30, alpha=0.8)
    ax.axhline(sub['accuracy'].max(), color='#2ECC71', linestyle='--', linewidth=1)
    ax.set_title(f"{pref}  best={sub['accuracy'].max():.4f}", fontsize=10)
    ax.set_xlabel("Trial #"); ax.set_ylabel("Composite Score")
for ax in axes.flatten()[len(model_prefixes):]: ax.set_visible(False)
plt.tight_layout(); plt.show()

tick("All result plots shown")

# ════════════════════════════════════════════════════════════════════
#  9.  CLASSIFICATION REPORTS + FINAL TABLE
# ════════════════════════════════════════════════════════════════════
section("9 · CLASSIFICATION REPORTS")
for r in results:
    print(f"\n  ── {r['name']} ──")
    print(classification_report(y_te, r['preds'], target_names=le.classes_, digits=4))

section("FINAL SUMMARY TABLE")
summ = pd.DataFrame([{
    'Model':          r['name'],
    'Train Acc':      f"{r['train_acc']:.4f}",
    'Test Acc':       f"{r['accuracy']:.4f}",
    'Overfit Gap':    f"{r['train_acc']-r['accuracy']:+.4f}",
    'F1 mac':         f"{r['f1_macro']:.4f}",
    'F1 (w)':         f"{r['f1']:.4f}",
    'Comp Score':     f"{r['composite']:.4f}",
    'Train Time (s)': f"{r['train_time']:.2f}",
    'Test Time (s)':  f"{r['test_time']:.4f}",
} for r in results])
print(f"\n{summ.to_string(index=False)}\n")

print("  Overfit Diagnosis:")
for r in results:
    gap = r['train_acc']-r['accuracy']
    verdict = ("✅ Good fit"        if gap < 0.03
               else "⚠️ Slight overfit" if gap < 0.08
               else "❌ Overfit")
    print(f"    {r['name']:30s}  gap={gap:+.4f}  score={r['composite']:.4f}  → {verdict}")

# ════════════════════════════════════════════════════════════════════
# 10.  SAVE PIPELINE — top 3 ranked by COMPOSITE SCORE
# ════════════════════════════════════════════════════════════════════
section("10 · SAVING PIPELINE")

tuned_results = [r for r in results if '(tuned)' in r['name'] or 'Ensemble' in r['name']]
top3 = sorted(tuned_results, key=lambda x: x['composite'], reverse=True)[:3]
top3_models = {r['name'].lower().replace(' ','_'): r['model'] for r in top3}
best_model_name = top3[0]['name'].lower().replace(' ','_')

print(f"\n  Top 3 Models Selected for Pipeline  (ranked by composite score):")
for i, r in enumerate(top3):
    print(f"    {i+1}. {r['name']:30s}  Acc={r['accuracy']:.4f}  F1mac={r['f1_macro']:.4f}  "
          f"Gap={r['train_acc']-r['accuracy']:+.4f}  Score={r['composite']:.4f}")

print("\n  ── CLASSIFICATION REPORTS FOR TOP 3 MODELS ──")
for i, r in enumerate(top3):
    print(f"\n  [{i+1}] {r['name']} Report:")
    print(classification_report(y_te, r['preds'], target_names=le.classes_, digits=4))

pipeline = {
    'target_col':      TARGET_COL,
    'top_genres':      top_genres,
    'year_mode':       year_mode,
    'emo_grp_med':     emo_grp_med,
    'emo_glob_med':    emo_glob_med,
    'num_meds':        num_meds,
    'ohe_info':        ohe_info,
    'lang_freq':       lang_freq.to_dict(),
    'C_wr':            C_wr,
    'm_wr':            m_wr,
    'vat_med':         vat_med,
    'vct_med':         vct_med,
    'scaler':          scaler,
    'tfidf':           tfidf,
    'tfidf_tag':       tfidf_tag,
    'label_encoder':   le,
    'class_names':     list(le.classes_),
    'feature_columns': list(X_train.columns),
    'tfidf_cols':      tfidf_cols,
    'tfidf_tag_cols':  tfidf_tag_cols,
    'best_params':     best_params,
    'models':          top3_models,
    'best_model':      best_model_name,
    'quality_map':     QMAP,
    'major_studios':   MAJORS,
    'selection_criterion': 'composite_score = 0.5*F1mac + 0.5*Acc - max(0,gap-0.05)*2',
}

with open('MS2_pipeline.pkl', 'wb') as f:
    pickle.dump(pipeline, f)
tick("Pipeline saved → MS2_pipeline.pkl")

elapsed = time.time()-t0_total
print(f"\n{'═'*66}")
print(f"  Total execution time : {elapsed/60:.2f} min  ({elapsed:.0f} s)")
print(f"{'═'*66}")