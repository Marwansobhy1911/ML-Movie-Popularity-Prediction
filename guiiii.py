

import customtkinter as ctk
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import threading
import pickle
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.backends.backend_tkagg as tkagg
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import seaborn as sns
import warnings
import os
from sklearn.metrics import (mean_squared_error, r2_score, accuracy_score,
                             f1_score, precision_score, recall_score, classification_report)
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


# ── Theme ─────────────────────────────────────────────────────────────
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

C_BG = "#0D1117"
C_CARD = "#161B22"
C_BORDER = "#30363D"
C_ACCENT = "#58A6FF"
C_ACCENT2 = "#3FB950"
C_WARN = "#F78166"
C_TEXT = "#E6EDF3"
C_MUTED = "#8B949E"
C_GOLD = "#D29922"

# ── Matplotlib Dark Theme Settings ────────────────────────────────────
plt.rcParams.update({
    "text.color": C_TEXT,
    "axes.labelcolor": C_TEXT,
    "xtick.color": C_MUTED,
    "ytick.color": C_MUTED,
    "axes.edgecolor": C_BORDER,
    "figure.facecolor": C_BG,
    "axes.facecolor": C_CARD,
    "legend.facecolor": C_CARD,
    "legend.edgecolor": C_BORDER,
    "legend.labelcolor": C_TEXT
})

# ════════════════════════════════════════════════════════════════
#  PREPROCESSING HELPERS
# ════════════════════════════════════════════════════════════════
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

# ── MS1 PREPROCESSING ─────────────────────────────────────────────
def preprocess_for_phase1(df_raw, pipeline):
    df = df_raw.copy()
    for c in ['runtime','revenue','budget']:
        if c not in df.columns: df[c] = np.nan
    df['runtime'] = df['runtime'].clip(0, 600).replace(0, np.nan)
    df['revenue'] = df['revenue'].clip(0).replace(0, np.nan)
    df['budget']  = df['budget'].clip(0).replace(0, np.nan)
    df['budget_missing']  = df['budget'].isna().astype(int)
    df['revenue_missing'] = df['revenue'].isna().astype(int)
    df['runtime_missing'] = df['runtime'].isna().astype(int)

    for c in ['tagline','overview','backdrop_path','poster_path','homepage','title','original_title']:
        df[c] = df[c].fillna('').astype(str).str.strip() if c in df.columns else ''
    for c in ['id','imdb_id']:
        df[c] = df[c].fillna('UNKNOWN').astype(str) if c in df.columns else 'UNKNOWN'

    df['original_language'] = (df['original_language'].fillna('unknown').astype(str).str.lower().str.strip() if 'original_language' in df.columns else 'unknown')
    for c in ['genres','spoken_languages','production_companies','production_countries']:
        df[c] = df[c].fillna('') if c in df.columns else ''

    df['genres_list']    = df['genres'].apply(safe_split)
    df['languages_list'] = df['spoken_languages'].apply(safe_split)
    df['companies_list'] = df['production_companies'].apply(safe_split)
    df['countries_list'] = df['production_countries'].apply(safe_split)

    df['release_date'] = pd.to_datetime(df['release_date'], errors='coerce') if 'release_date' in df.columns else pd.NaT
    df['adult']      = (df['adult'].astype(str).str.lower().map({'true':1,'false':0}).fillna(0).astype(int) if 'adult' in df.columns else 0)
    df['theatrical'] = (df['theatrical'].fillna(False).astype(bool).astype(int) if 'theatrical' in df.columns else 0)
    df['status']  = df['status'].fillna('Unknown').astype(str).str.strip() if 'status' in df.columns else 'Unknown'
    df['quality'] = df['quality'].fillna('real_uncertain').astype(str).str.strip() if 'quality' in df.columns else 'real_uncertain'

    df['genre_count']      = df['genres_list'].apply(len)
    df['language_count']   = df['languages_list'].apply(len)
    df['is_english']       = df['languages_list'].apply(lambda x: 1 if 'English' in x else 0)
    df['is_international'] = (df['language_count'] > 1).astype(int)
    df['company_count']    = df['companies_list'].apply(len)
    df['country_count']    = df['countries_list'].apply(len)
    df['is_coproduction']  = (df['country_count'] > 1).astype(int)

    major_studios = pipeline.get('major_studios', ['Warner Bros','Universal','Walt Disney','Paramount','Sony','Columbia','20th Century','Netflix','Amazon'])
    df['is_major_studio'] = df['companies_list'].apply(lambda cs: 1 if any(s in c for s in major_studios for c in cs) else 0)

    df['release_year']  = df['release_date'].dt.year  if 'release_date' in df.columns else np.nan
    df['release_month'] = df['release_date'].dt.month if 'release_date' in df.columns else np.nan
    df['release_season'] = df['release_month'].apply(get_season)
    df['release_era'] = pd.cut(df['release_year'].fillna(0), bins=[0,1950,1970,1990,2000,2010,2020,2030], labels=['Pre-1950','1950s-60s','1970s-80s','1990s','2000s','2010s','2020s']).astype(str)

    df['log_budget']     = np.log1p(df['budget'].fillna(0))
    df['log_revenue']    = np.log1p(df['revenue'].fillna(0))
    df['log_vote_count'] = np.log1p(df['vote_count'].fillna(0)) if 'vote_count' in df.columns else 0

    df['budget_x_major_studio']  = df['log_budget']  * df['is_major_studio']
    df['revenue_x_major_studio'] = df['log_revenue'] * df['is_major_studio']
    df['budget_x_english']       = df['log_budget']  * df['is_english']


    quality_order = pipeline.get('quality_map',
                pipeline.get('quality_order',
                {'spam_uncertain':0,'stub_uncertain':1,'stub_legitimate':2,
                 'real_uncertain':3,'real_likely':4,'real_confident':5}))
    df['quality_encoded'] = df['quality'].map(quality_order).fillna(0).astype(int)

    df['overview_word_count'] = df['overview'].str.split().str.len().fillna(0)
    df['has_tagline']  = (df['tagline'].str.strip()     != '').astype(int)
    df['has_homepage'] = (df['homepage'].str.strip()    != '').astype(int)
    df['has_poster']   = (df['poster_path'].str.strip() != '').astype(int)

    overview_col = df['overview'].copy()
    lang_col     = df['original_language'].copy()
    va_col = df['vote_average'].copy() if 'vote_average' in df.columns else pd.Series([0]*len(df), index=df.index)
    vc_col = df['vote_count'].copy()   if 'vote_count'   in df.columns else pd.Series([0]*len(df), index=df.index)

    for g in pipeline['top_genres']:
        col = f"genre_{g.lower().replace(' ','_')}"
        df[col] = df['genres_list'].apply(lambda x, gg=g: 1 if gg in x else 0)
    df.drop(columns=['genres_list'], inplace=True)
    df['release_year'] = df['release_year'].fillna(pipeline['year_mode'])

    emo_grp = pipeline.get('emotion_group_medians', {})
    emo_glo = pipeline.get('emotion_global_medians', {})
    for col in [c for c in df.columns if c.startswith('movie_')]:
        if col in emo_grp: df[col] = df[col].fillna(df['quality_encoded'].map(emo_grp[col])).fillna(emo_glo.get(col, 0))

    train_meds = pipeline.get('train_medians', {})
    for col in df.select_dtypes(include=[np.number]).columns:
        df[col] = df[col].fillna(train_meds.get(col, df[col].median()))

    ohe_cats = pipeline.get('ohe_categories', {})
    for col in ['status','release_season','release_era']:
        if col not in df.columns: continue
        info = ohe_cats.get(col, {})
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

    lang_freq = pipeline.get('lang_freq_train', {})
    df['lang_freq'] = lang_col.map(lang_freq).fillna(0).values

    C, m = pipeline['C'], pipeline['m']
    va_f, vc_f = va_col.fillna(pipeline.get('vote_avg_train_median', 6.0)), vc_col.fillna(pipeline.get('vote_count_train_median', 10.0))
    df['weighted_rating'] = wr(vc_f.values, va_f.values, m, C)

    drop_cols = ['languages_list','companies_list','countries_list','id','imdb_id','title','original_title','backdrop_path','poster_path','homepage','tagline','overview','genres','spoken_languages','production_companies','production_countries','release_date','release_month','vote_average','budget','revenue','vote_count','quality','original_language','status','popularity','log_popularity']
    df.drop(columns=[c for c in drop_cols if c in df.columns], inplace=True)
    df.drop(columns=[c for c in pipeline.get('high_corr_cols', []) if c in df.columns], inplace=True)
    df = df.select_dtypes(include=[np.number])

    feature_cols = pipeline['feature_cols']
    for fc in feature_cols:
        if fc not in df.columns: df[fc] = 0
    df = df[feature_cols].fillna(0)

    tree_cols = feature_cols
    df_tree = df.copy()
    if list(df_tree.columns) != tree_cols:
        for tc in tree_cols:
            if tc not in df_tree.columns: df_tree[tc] = 0
        df_tree = df_tree[tree_cols]

    # ── Scaling لنموذج الـ Ridge فقط ──
    scaler = pipeline['scaler']
    X_sc   = scaler.transform(df).astype(np.float32)
    X_sc_sp = sp.csr_matrix(X_sc)

    tfidf   = pipeline['tfidf']
    X_tf    = tfidf.transform(overview_col.fillna('')).astype(np.float32)

    X_final = sp.hstack([X_sc_sp, X_tf], format='csr')

    return df_tree, X_final

# ── MS2 PREPROCESSING ─────────────────────────────────────────────
def preprocess_for_phase2(df_raw, pipeline):
    df = df_raw.copy()
    df['runtime'] = df['runtime'].clip(0,600).replace(0,np.nan) if 'runtime' in df.columns else np.nan
    df['revenue'] = df['revenue'].clip(0).replace(0,np.nan)     if 'revenue' in df.columns else np.nan
    df['budget']  = df['budget'].clip(0).replace(0,np.nan)      if 'budget'  in df.columns else np.nan
    df['budget_missing']  = df['budget'].isna().astype(int)  if 'budget'  in df.columns else 0
    df['revenue_missing'] = df['revenue'].isna().astype(int) if 'revenue' in df.columns else 0
    df['runtime_missing'] = df['runtime'].isna().astype(int) if 'runtime' in df.columns else 0

    for c in ['tagline','overview','backdrop_path','poster_path','homepage','title','original_title']:
        df[c] = df[c].fillna('').astype(str).str.strip() if c in df.columns else ''

    df['original_language'] = (df['original_language'].fillna('unknown').astype(str).str.lower().str.strip() if 'original_language' in df.columns else 'unknown')
    for c in ['genres','spoken_languages','production_companies','production_countries']:
        df[c] = df[c].fillna('') if c in df.columns else ''

    df['genres_list']    = df['genres'].str.split(',').apply(lambda x: [i.strip() for i in x if i.strip()])
    df['languages_list'] = df['spoken_languages'].str.split(',').apply(lambda x: [i.strip() for i in x if i.strip()])
    df['companies_list'] = df['production_companies'].str.split(',').apply(lambda x: [i.strip() for i in x if i.strip()])
    df['countries_list'] = df['production_countries'].str.split(',').apply(lambda x: [i.strip() for i in x if i.strip()])

    df['release_date'] = pd.to_datetime(df['release_date'], errors='coerce') if 'release_date' in df.columns else pd.NaT
    df['adult']      = (df['adult'].astype(str).str.lower().map({'true':1,'false':0}).fillna(0).astype(int) if 'adult' in df.columns else 0)
    df['theatrical'] = (df['theatrical'].fillna(False).astype(bool).astype(int) if 'theatrical' in df.columns else 0)
    df['status']  = df['status'].fillna('Unknown').astype(str).str.strip()  if 'status'  in df.columns else 'Unknown'
    df['quality'] = df['quality'].fillna('real_uncertain').astype(str).str.strip() if 'quality' in df.columns else 'real_uncertain'

    df['genre_count']      = df['genres_list'].apply(len)
    df['language_count']   = df['languages_list'].apply(len)
    df['company_count']    = df['companies_list'].apply(len)
    df['country_count']    = df['countries_list'].apply(len)
    df['is_international'] = (df['language_count'] > 1).astype(int)
    df['is_coproduction']  = (df['country_count']  > 1).astype(int)
    df['is_english']       = (df['spoken_languages'].str.contains('English', case=False, na=False).astype(int) if 'spoken_languages' in df.columns else 0)

    MAJORS = pipeline.get('major_studios', 'Warner Bros|Universal|Walt Disney|Paramount|Sony|Columbia|20th Century|Netflix|Amazon')
    if isinstance(MAJORS, list): MAJORS = '|'.join(MAJORS)
    df['is_major_studio'] = (df['production_companies'].str.contains(MAJORS, case=False, na=False).astype(int) if 'production_companies' in df.columns else 0)

    df['release_year']   = df['release_date'].dt.year  if 'release_date' in df.columns else np.nan
    df['release_month']  = df['release_date'].dt.month if 'release_date' in df.columns else np.nan
    df['release_season'] = df['release_month'].apply(get_season)
    df['release_era']    = pd.cut(df['release_year'].fillna(0), bins=[0,1950,1970,1990,2000,2010,2020,2030], labels=['Pre-1950','1950s-60s','1970s-80s','1990s','2000s','2010s','2020s']).astype(str)

    df['log_budget']     = np.log1p(df['budget'].fillna(0))
    df['log_revenue']    = np.log1p(df['revenue'].fillna(0))
    df['log_vote_count'] = np.log1p(df['vote_count'].fillna(0)) if 'vote_count' in df.columns else 0

    df['budget_x_major']  = df['log_budget']  * df['is_major_studio']
    df['revenue_x_major'] = df['log_revenue'] * df['is_major_studio']
    df['budget_x_eng']    = df['log_budget']  * df['is_english']
    df['vote_x_major']    = df['log_vote_count'] * df['is_major_studio']
    df['vote_x_english']  = df['log_vote_count'] * df['is_english']

    QMAP = pipeline.get('quality_map', {'spam_uncertain':0,'stub_uncertain':1,'stub_legitimate':2,'real_uncertain':3,'real_likely':4,'real_confident':5})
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
        if col in emo_grp: df[col] = df[col].fillna(df['quality_encoded'].map(emo_grp[col])).fillna(emo_glob.get(col, 0))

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

    df['lang_freq'] = lang_col.map(pipeline.get('lang_freq', {})).fillna(0).values

    C_wr, m_wr = pipeline['C_wr'], pipeline['m_wr']
    va_f, vc_f = va_col.fillna(pipeline.get('vat_med', 6.0)), vc_col.fillna(pipeline.get('vct_med', 10.0))
    df['weighted_rating'] = wr(vc_f.values, va_f.values, m_wr, C_wr)
    df['vote_average'], df['vote_count'], df['log_vote_count'] = va_f.values, vc_f.values, np.log1p(vc_f.values)

    drop_cols = ['languages_list','companies_list','countries_list','id','imdb_id','title','original_title','backdrop_path','poster_path','homepage','tagline','overview','genres','spoken_languages','production_companies','production_countries','release_date','release_month','quality','original_language','status','popularity','log_popularity','popularityLevel','budget','revenue']
    df.drop(columns=[c for c in drop_cols if c in df.columns], inplace=True)
    df = df.select_dtypes(include=[np.number])

    for fc in pipeline['feature_columns']:
        if fc not in df.columns: df[fc] = 0
    df = df[pipeline['feature_columns']].fillna(0)

    X_sc = pipeline['scaler'].transform(df).astype(np.float32)
    X_tf = pipeline['tfidf'].transform(overview_col.fillna('')).astype(np.float32)
    X_tf_tag = pipeline['tfidf_tag'].transform(tagline_col.fillna('')).astype(np.float32)
    X_combined = sp_hstack([csr_matrix(X_sc), X_tf, X_tf_tag]).astype(np.float32)

    return X_sc, X_combined


# ════════════════════════════════════════════════════════════════
#  MAIN APPLICATION
# ════════════════════════════════════════════════════════════════
class MoviePredictionApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("🎬 Movie Popularity Prediction System")
        self.geometry("1200x800")
        self.configure(fg_color=C_BG)
        self.resizable(True, True)
        self.pipeline1, self.pipeline2, self.task_type = None, None, None

        self._setup_treeview_style()
        self._show_welcome()

    def _setup_treeview_style(self):
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("Treeview", background="#1C2128", foreground=C_TEXT, rowheight=30, fieldbackground="#1C2128", bordercolor=C_BORDER, borderwidth=0, font=("Segoe UI", 11))
        style.map('Treeview', background=[('selected', C_ACCENT)])
        style.configure("Treeview.Heading", background="#21262D", foreground=C_ACCENT, relief="flat", font=("Segoe UI", 12, "bold"))
        style.map("Treeview.Heading", background=[('active', '#30363D')])

    def _clean_ax(self, ax):
        for spine in ax.spines.values(): spine.set_visible(False)
        ax.tick_params(left=False, bottom=False)

    def _get_clean_df(self):
        df = self.df_raw.copy()
        df = df[df.get('quality', pd.Series(['real_confident'] * len(df))) != 'spam_confident'] if 'quality' in df.columns else df
        df = df[df.get('status', pd.Series(['Released'] * len(df))) == 'Released'] if 'status' in df.columns else df
        return df

    def _get_clean_df_with_target(self, task_type):
        df = self._get_clean_df()
        if task_type == 'regression':
            if 'popularity' not in df.columns and getattr(self, 'pred_df', None) is not None:
                pred_cols = [c for c in self.pred_df.columns if c.endswith('_popularity')]
                if pred_cols: df['popularity'] = self.pred_df[pred_cols[0]].values
        else:
            if 'popularityLevel' not in df.columns and getattr(self, 'pred_df', None) is not None:
                for col in self.pred_df.columns:
                    if col not in ['title', 'Actual_Class'] and not col.endswith('_confidence'):
                        df['popularityLevel'] = self.pred_df[col].values
                        break
        return df

    def _show_welcome(self):
        self._clear()
        self.state('zoomed')
        frame = ctk.CTkFrame(self, fg_color="transparent")
        frame.place(relx=0.5, rely=0.5, anchor="center")
        ctk.CTkLabel(frame, text="🎬", font=("Segoe UI Emoji", 64)).pack(pady=(0, 10))
        ctk.CTkLabel(frame, text="Movie Popularity", font=ctk.CTkFont("Georgia", 46, "bold"), text_color=C_ACCENT).pack()
        ctk.CTkLabel(frame, text="Prediction System", font=ctk.CTkFont("Georgia", 46, "bold"), text_color=C_TEXT).pack()
        ctk.CTkLabel(frame, text="ML-powered predictions using Ridge · XGBoost · LightGBM · CatBoost", font=ctk.CTkFont("Segoe UI", 14), text_color=C_MUTED).pack(pady=(12, 40))
        ctk.CTkButton(frame, text="🚀  Get Started", font=ctk.CTkFont("Segoe UI", 16, "bold"), fg_color=C_ACCENT, hover_color="#1F6FEB", text_color="white", corner_radius=12, width=220, height=52, command=self._show_task_select).pack()

    def _show_task_select(self):
        self._clear()
        frame = ctk.CTkFrame(self, fg_color="transparent")
        frame.place(relx=0.5, rely=0.5, anchor="center")
        ctk.CTkLabel(frame, text="Choose a Task", font=ctk.CTkFont("Georgia", 36, "bold"), text_color=C_TEXT).pack(pady=(0, 8))
        ctk.CTkLabel(frame, text="What would you like to predict?", font=ctk.CTkFont("Segoe UI", 14), text_color=C_MUTED).pack(pady=(0, 40))
        cards = ctk.CTkFrame(frame, fg_color="transparent")
        cards.pack()

        reg = ctk.CTkFrame(cards, fg_color=C_CARD, border_color=C_BORDER, border_width=1, corner_radius=16, width=300, height=220)
        reg.pack(side="left", padx=16); reg.pack_propagate(False)
        ctk.CTkLabel(reg, text="📈", font=("Segoe UI Emoji", 40)).pack(pady=(30, 5))
        ctk.CTkLabel(reg, text="Regression", font=ctk.CTkFont("Segoe UI", 20, "bold"), text_color=C_ACCENT).pack()
        ctk.CTkLabel(reg, text="Predict exact\npopularity score", font=ctk.CTkFont("Segoe UI", 12), text_color=C_MUTED, justify="center").pack(pady=4)
        ctk.CTkButton(reg, text="Select →", fg_color=C_ACCENT, hover_color="#1F6FEB", corner_radius=8, command=lambda: self._on_task("regression")).pack(pady=12)

        cls = ctk.CTkFrame(cards, fg_color=C_CARD, border_color=C_BORDER, border_width=1, corner_radius=16, width=300, height=220)
        cls.pack(side="left", padx=16); cls.pack_propagate(False)
        ctk.CTkLabel(cls, text="🏷️", font=("Segoe UI Emoji", 40)).pack(pady=(30, 5))
        ctk.CTkLabel(cls, text="Classification", font=ctk.CTkFont("Segoe UI", 20, "bold"), text_color=C_ACCENT2).pack()
        ctk.CTkLabel(cls, text="Predict popularity\ncategory (Very Low → High)", font=ctk.CTkFont("Segoe UI", 12), text_color=C_MUTED, justify="center").pack(pady=4)
        ctk.CTkButton(cls, text="Select →", fg_color=C_ACCENT2, hover_color="#2EA043", corner_radius=8, command=lambda: self._on_task("classification")).pack(pady=12)

    def _on_task(self, task):
        self.task_type = task
        pkl_file = "ms1_pipeline.pkl" if task == "regression" else "MS2_pipeline.pkl"
        if os.path.exists(pkl_file):
            try:
                with open(pkl_file, 'rb') as f:
                    if task == "regression": self.pipeline1 = pickle.load(f)
                    else: self.pipeline2 = pickle.load(f)
                self._show_upload_csv()
                return
            except Exception as e: print(f"Auto-load failed: {e}")
        self._show_upload_pkl(pkl_file)

    def _show_upload_pkl(self, pkl_file):
        self._clear()
        frame = ctk.CTkFrame(self, fg_color="transparent")
        frame.place(relx=0.5, rely=0.5, anchor="center")
        icon, color = ("📈", C_ACCENT) if self.task_type == "regression" else ("🏷️", C_ACCENT2)
        label_text = "Regression Pipeline" if self.task_type == "regression" else "Classification Pipeline"

        ctk.CTkLabel(frame, text=f"{icon}  Load {label_text}", font=ctk.CTkFont("Georgia", 32, "bold"), text_color=C_TEXT).pack(pady=(0, 6))
        ctk.CTkLabel(frame, text=f"Expected file:  {pkl_file}", font=ctk.CTkFont("Segoe UI", 13), text_color=C_MUTED).pack(pady=(0, 30))
        self.pkl_status = ctk.CTkLabel(frame, text="", font=ctk.CTkFont("Segoe UI", 13)); self.pkl_status.pack(pady=4)

        box = ctk.CTkFrame(frame, fg_color=C_CARD, border_color=C_BORDER, border_width=1, corner_radius=14, width=460, height=130)
        box.pack(pady=10); box.pack_propagate(False)
        ctk.CTkLabel(box, text="📂  Click to select your .pkl file", font=ctk.CTkFont("Segoe UI", 14), text_color=C_MUTED).place(relx=0.5, rely=0.4, anchor="center")
        box.bind("<Button-1>", lambda e: self._browse_pkl())

        ctk.CTkButton(frame, text="Browse PKL file", font=ctk.CTkFont("Segoe UI", 14), fg_color=color, hover_color="#1F6FEB" if color == C_ACCENT else "#2EA043", corner_radius=10, width=200, height=44, command=self._browse_pkl).pack(pady=12)
        nav = ctk.CTkFrame(frame, fg_color="transparent"); nav.pack(pady=(20, 0))
        ctk.CTkButton(nav, text="← Back", fg_color="transparent", border_color=C_BORDER, border_width=1, text_color=C_MUTED, hover_color=C_CARD, corner_radius=8, width=100, command=self._show_task_select).pack(side="left", padx=8)

    def _browse_pkl(self):
        path = filedialog.askopenfilename(filetypes=[("Pickle files", "*.pkl"), ("All files", "*.*")])
        if not path: return
        self.pkl_status.configure(text="⏳ Loading pipeline…", text_color=C_GOLD); self.update()
        try:
            with open(path, 'rb') as f: pipe = pickle.load(f)
            if self.task_type == "regression": self.pipeline1 = pipe
            else: self.pipeline2 = pipe
            self.pkl_status.configure(text=f"✅  Loaded: {os.path.basename(path)}", text_color=C_ACCENT2)
            self.after(800, self._show_upload_csv)
        except Exception as e: self.pkl_status.configure(text=f"❌  Error: {e}", text_color=C_WARN)

    def _show_upload_csv(self):
        self._clear()
        frame = ctk.CTkFrame(self, fg_color="transparent")
        frame.place(relx=0.5, rely=0.5, anchor="center")

        ctk.CTkLabel(frame, text="📂  Upload Dataset (CSV)", font=ctk.CTkFont("Georgia", 32, "bold"), text_color=C_TEXT).pack(pady=(0, 6))
        ctk.CTkLabel(frame, text="Upload the CSV file containing movie data", font=ctk.CTkFont("Segoe UI", 13), text_color=C_MUTED).pack(pady=(0, 30))
        self.csv_status = ctk.CTkLabel(frame, text="", font=ctk.CTkFont("Segoe UI", 13)); self.csv_status.pack(pady=4)

        box = ctk.CTkFrame(frame, fg_color=C_CARD, border_color=C_BORDER, border_width=1, corner_radius=14, width=460, height=130)
        box.pack(pady=10); box.pack_propagate(False)
        ctk.CTkLabel(box, text="📋  Click to select your CSV file", font=ctk.CTkFont("Segoe UI", 14), text_color=C_MUTED).place(relx=0.5, rely=0.4, anchor="center")
        box.bind("<Button-1>", lambda e: self._browse_csv())

        ctk.CTkButton(frame, text="Browse CSV file", font=ctk.CTkFont("Segoe UI", 14), fg_color=C_ACCENT, hover_color="#1F6FEB", corner_radius=10, width=200, height=44, command=self._browse_csv).pack(pady=12)
        nav = ctk.CTkFrame(frame, fg_color="transparent"); nav.pack(pady=(20, 0))
        ctk.CTkButton(nav, text="← Back", fg_color="transparent", border_color=C_BORDER, border_width=1, text_color=C_MUTED, hover_color=C_CARD, corner_radius=8, width=100, command=self._show_task_select).pack(side="left", padx=8)

    def _browse_csv(self):
        path = filedialog.askopenfilename(filetypes=[("CSV files", "*.csv"), ("All files", "*.*")])
        if not path: return
        self.csv_status.configure(text="⏳ Loading CSV…", text_color=C_GOLD); self.update()
        try:
            try: df = pd.read_csv(path, low_memory=False, encoding='utf-8')
            except UnicodeDecodeError: df = pd.read_csv(path, low_memory=False, encoding='latin1')
            self.csv_status.configure(text=f"✅  {os.path.basename(path)}  —  {len(df):,} rows × {df.shape[1]} cols", text_color=C_ACCENT2)
            self.df_raw = df
            self.after(600, self._show_main)
        except Exception as e: self.csv_status.configure(text=f"❌  Error: {e}", text_color=C_WARN)

    def _reset_and_start(self):
        if messagebox.askyesno("Confirm Restart", "Are you sure you want to start a new session?"):
            self.pipeline1, self.pipeline2, self.df_raw, self.pred_df, self.task_type = None, None, None, None, None
            self._show_welcome()

    def _show_main(self):
        self._clear()
        sidebar = ctk.CTkFrame(self, fg_color=C_CARD, width=220, corner_radius=0)
        sidebar.pack(side="left", fill="y"); sidebar.pack_propagate(False)

        ctk.CTkLabel(sidebar, text="🎬 PopPredict", font=ctk.CTkFont("Georgia", 18, "bold"), text_color=C_ACCENT).pack(pady=(28, 4))
        ctk.CTkLabel(sidebar, text=f"Mode: {'Regression' if self.task_type == 'regression' else 'Classification'}", font=ctk.CTkFont("Segoe UI", 11), text_color=C_MUTED).pack(pady=(0, 24))

        self.nav_buttons = {}
        for icon, label, cmd in [("📊", "Results", self._show_results_tab), ("🔍", "EDA Plots", self._show_eda_tab), ("📈", "Model Plots", self._show_model_plots_tab), ("📂", "New File", self._show_new_file_tab)]:
            btn = ctk.CTkButton(sidebar, text=f"{icon}  {label}", font=ctk.CTkFont("Segoe UI", 13), fg_color="transparent", hover_color="#21262D", text_color=C_TEXT, anchor="w", corner_radius=8, height=42, command=cmd)
            btn.pack(fill="x", padx=10, pady=3); self.nav_buttons[label] = btn

        ctk.CTkButton(sidebar, text="⟵  New Session", font=ctk.CTkFont("Segoe UI", 12), fg_color="transparent", hover_color="#21262D", text_color=C_MUTED, corner_radius=8, height=38, command=self._reset_and_start).pack(side="bottom", fill="x", padx=10, pady=16)

        self.content = ctk.CTkFrame(self, fg_color=C_BG, corner_radius=0)
        self.content.pack(side="left", fill="both", expand=True)
        self._show_results_tab()

    def _clear_content(self):
        for w in self.content.winfo_children(): w.destroy()

    def _set_active_nav(self, label):
        for k, btn in self.nav_buttons.items():
            btn.configure(fg_color=C_ACCENT if k == label else "transparent", text_color="white" if k == label else C_TEXT)

    def _show_results_tab(self):
        self._clear_content()
        self._set_active_nav("Results")

        header = ctk.CTkFrame(self.content, fg_color="transparent")
        header.pack(fill="x", padx=24, pady=(20, 10))
        ctk.CTkLabel(header, text="📊  Prediction Results", font=ctk.CTkFont("Georgia", 26, "bold"), text_color=C_TEXT).pack(side="left")

        ctrl = ctk.CTkFrame(self.content, fg_color=C_CARD, border_color=C_BORDER, border_width=1, corner_radius=12)
        ctrl.pack(fill="x", padx=24, pady=(0, 14))
        ctk.CTkLabel(ctrl, text="Select Model:", font=ctk.CTkFont("Segoe UI", 13), text_color=C_MUTED).pack(side="left", padx=16, pady=12)

        if self.task_type == "regression":
            model_names = ["All Models", "xgboost", "lightgbm", "ridge", "ensemble"]
        else:
            if self.pipeline2 and 'models' in self.pipeline2: model_names = ["All Models"] + list(self.pipeline2['models'].keys())
            else: model_names = ["All Models", "catboost_(tuned)", "ensemble_(all_tuned)", "ensemble_(voting)"]

        self.model_var = ctk.StringVar(value="All Models")
        ctk.CTkOptionMenu(ctrl, variable=self.model_var, values=model_names, fg_color=C_CARD, button_color=C_ACCENT, dropdown_fg_color=C_CARD, font=ctk.CTkFont("Segoe UI", 13), width=180).pack(side="left", padx=8, pady=12)
        ctk.CTkButton(ctrl, text="▶  Run Predictions", font=ctk.CTkFont("Segoe UI", 13, "bold"), fg_color=C_ACCENT, hover_color="#1F6FEB", corner_radius=8, height=36, width=160, command=self._run_predictions).pack(side="left", padx=10, pady=12)
        ctk.CTkButton(ctrl, text="💾 Export CSV", font=ctk.CTkFont("Segoe UI", 12), fg_color="transparent", border_color=C_BORDER, border_width=1, text_color=C_MUTED, hover_color=C_CARD, corner_radius=8, height=36, width=120, command=self._export_results).pack(side="right", padx=16, pady=12)

        self.results_container = ctk.CTkFrame(self.content, fg_color=C_BG)
        self.results_container.pack(fill="both", expand=True, padx=24, pady=(0, 16))

        if getattr(self, 'pred_df', None) is not None:
            self._display_results(self.pred_df, getattr(self, 'metrics_text', None))
        else:
            self.results_label = ctk.CTkLabel(self.results_container, text="Press  ▶ Run Predictions  to start", font=ctk.CTkFont("Segoe UI", 14), text_color=C_MUTED)
            self.results_label.pack(pady=60)

    def _run_predictions(self):
        for w in self.results_container.winfo_children(): w.destroy()
        self.results_label = ctk.CTkLabel(self.results_container, text="⏳  Running predictions…", font=ctk.CTkFont("Segoe UI", 14), text_color=C_GOLD)
        self.results_label.pack(pady=60)
        self.update()

        def task():
            try:
                df = self.df_raw.copy()
                chosen = self.model_var.get()
                formatted_metrics = ""

                # ==========================================
                # REGRESSION (MS1)
                # ==========================================
                if self.task_type == "regression":
                    pipe = self.pipeline1
                    if pipe is None: return self.after(0, lambda: self.results_label.configure(text="❌ Pipeline not loaded!", text_color=C_WARN))

                    df = df[df['quality'] != 'spam_confident'] if 'quality' in df.columns else df
                    df = df[df['status'] == 'Released'] if 'status' in df.columns else df

                    has_target = 'popularity' in df.columns
                    if has_target:
                        df.dropna(subset=['popularity'], inplace=True); df = df[df['popularity'] > 0]
                        upper_cap = pipe.get('upper_cap', np.inf)
                        actual_y_log = np.log1p(df['popularity'].clip(upper=upper_cap).values)

                    df_tree, X_final = preprocess_for_phase1(df, pipe)
                    title_col = df['title'].values if 'title' in df.columns else [f"Movie {i}" for i in range(len(df))]
                    out = pd.DataFrame({'title': title_col})

                    if has_target:
                        out.insert(1, 'Actual_Popularity', np.expm1(actual_y_log).round(2))


                    models = {}
                    if 'ridge' in pipe: models['ridge'] = pipe['ridge']
                    if 'xgb_model' in pipe: models['xgboost'] = pipe['xgb_model']
                    if 'lgb_model' in pipe: models['lightgbm'] = pipe['lgb_model']
                    if 'xgb_model' in pipe and 'lgb_model' in pipe:
                        models['ensemble'] = {
                            'xgb_model': pipe['xgb_model'],
                            'lgb_model': pipe['lgb_model'],
                            'w_xgb': pipe.get('xgb_val_r2', 1.0)**2,
                            'w_lgb': pipe.get('lgb_val_r2', 1.0)**2
                        }

                    if not models: raise ValueError("No models found in the Pickle file!")
                    models_to_run = list(models.keys()) if chosen == "All Models" else [chosen]

                    for m_key in models_to_run:
                        if m_key not in models: continue
                        m_obj = models[m_key]
                        use_tree = m_key in ['xgboost', 'lightgbm'] or 'tree' in m_key.lower()
                        X_input = df_tree if use_tree else X_final

                        try:
                            if m_key == 'ensemble' and isinstance(m_obj, dict):
                                p = (m_obj['w_lgb'] * m_obj['lgb_model'].predict(df_tree) + m_obj['w_xgb'] * m_obj['xgb_model'].predict(df_tree)) / (m_obj['w_lgb'] + m_obj['w_xgb'])
                            else:
                                p = m_obj.predict(X_input)

                            out[f'{m_key}_log'] = p
                            out[f'{m_key}_popularity'] = np.expm1(p).round(2)
                        except Exception as e: print(f"Skipping {m_key}: {e}")

                    if has_target:
                        lines = [f"🔹 {c.replace('_log','').ljust(15)} → MSE: {mean_squared_error(actual_y_log, out[c]):.4f} | RMSE: {np.sqrt(mean_squared_error(actual_y_log, out[c])):.4f} | R²: {r2_score(actual_y_log, out[c]):.4f}" for c in out.columns if c.endswith('_log')]
                        formatted_metrics = "\n".join(lines)


                # ==========================================
                # CLASSIFICATION (MS2)
                # ==========================================
                else:
                    pipe = self.pipeline2
                    if pipe is None: return self.after(0, lambda: self.results_label.configure(text="❌ Pipeline not loaded!", text_color=C_WARN))

                    df = df[df['quality'] != 'spam_confident'] if 'quality' in df.columns else df
                    df = df[df['status'] == 'Released'] if 'status' in df.columns else df

                    has_target = 'popularityLevel' in df.columns
                    le = pipe['label_encoder']

                    if has_target:
                        VALID = {'Very Low','Low','Medium','High'}
                        y_str = df['popularityLevel'].astype(str).str.strip()
                        valid_mask = y_str.isin(VALID)
                        df, y_str = df[valid_mask].copy(), y_str[valid_mask]
                        actual_y = le.transform(y_str)

                    X_sc, X_combined = preprocess_for_phase2(df, pipe)
                    out = pd.DataFrame({'title': df['title'].values if 'title' in df.columns else [f"Movie {i}" for i in range(len(df))]})
                    if has_target: out.insert(1, 'Actual_Class', le.inverse_transform(actual_y))

                    models = pipe['models'] if 'models' in pipe else {k: pipe[k] for k in pipe.keys() if 'model' in k.lower() or 'boost' in k.lower() or 'ensemble' in k.lower()}
                    if not models: raise ValueError("No models found in the Pickle file!")
                    models_to_run = list(models.keys()) if chosen == "All Models" else [chosen]

                    for m_key in models_to_run:
                        if m_key not in models: continue
                        m_obj = models[m_key]
                        try:
                            if m_key == 'ensemble_(voting)':
                                proba = sum(w * m.predict_proba(X_sc) for m, w in zip(m_obj.models, m_obj.weights))
                                out[m_key] = le.inverse_transform(np.argmax(proba, axis=1))
                                out[f'{m_key}_confidence'] = ((proba.max(axis=1) / sum(m_obj.weights)) * 100).round(1).astype(str) + '%'
                            elif m_key == 'ensemble_(all_tuned)':
                                total_proba = sum(m.predict_proba(X_sc) for m in m_obj.trees) + m_obj.lr.predict_proba(X_combined) + (m_obj.sgd.m if hasattr(m_obj.sgd, 'm') else m_obj.sgd).predict_proba(X_combined)
                                out[m_key] = le.inverse_transform(np.argmax(total_proba, axis=1))
                                out[f'{m_key}_confidence'] = ((total_proba.max(axis=1) / (len(m_obj.trees) + 2)) * 100).round(1).astype(str) + '%'

                            else:
                                X_input = X_combined if any(s in m_key.lower() for s in ['lr', 'sgd', 'logistic_regression', 'stacking']) else X_sc
                                p = m_obj.predict(X_input)
                                out[m_key] = le.inverse_transform(p.flatten() if hasattr(p, 'flatten') else p.astype(int))
                                if hasattr(m_obj, 'predict_proba'): out[f'{m_key}_confidence'] = (m_obj.predict_proba(X_input).max(axis=1)*100).round(1).astype(str) + '%'
                        except Exception as inner_e: print(f"Skipping {m_key}: {inner_e}")

                    if has_target:
                        lines = [f"🔹 {m.ljust(18)} → Acc: {accuracy_score(actual_y, le.transform(out[m].values)):.4f} | F1(Mac): {f1_score(actual_y, le.transform(out[m].values), average='macro'):.4f} | Prec: {precision_score(actual_y, le.transform(out[m].values), average='weighted', zero_division=0):.4f} | Rec: {recall_score(actual_y, le.transform(out[m].values), average='weighted'):.4f}" for m in models_to_run if m in out.columns]
                        formatted_metrics = "\n".join(lines)

                self.pred_df, self.metrics_text = out, formatted_metrics
                self.after(0, lambda: self._display_results(out, formatted_metrics))

            except Exception as e:
                import traceback; print(traceback.format_exc())
                error_msg = str(e)[:120]
                self.after(0, lambda msg=error_msg: self.results_label.configure(text=f"❌  Error: {msg}", text_color=C_WARN))

        threading.Thread(target=task, daemon=True).start()

    def _display_results(self, df, metrics_text=None):
        for w in self.results_container.winfo_children(): w.destroy()

        stats = ctk.CTkFrame(self.results_container, fg_color=C_CARD, border_color=C_BORDER, border_width=1, corner_radius=10)
        stats.pack(fill="x", pady=(0, 14))

        hdr_frame = ctk.CTkFrame(stats, fg_color="transparent")
        hdr_frame.pack(fill="x", padx=16, pady=10)
        ctk.CTkLabel(hdr_frame, text=f"✅  {len(df):,} predictions completed", font=ctk.CTkFont("Segoe UI", 14, "bold"), text_color=C_ACCENT2).pack(side="left")

        if metrics_text:
            met_frame = ctk.CTkFrame(stats, fg_color="#1C2128", corner_radius=6)
            met_frame.pack(fill="x", padx=16, pady=(0, 16))
            ctk.CTkLabel(met_frame, text="🎯 Evaluation Metrics (Compared to Actual Target):", font=ctk.CTkFont("Segoe UI", 12, "bold"), text_color=C_GOLD).pack(anchor="w", padx=10, pady=(8,2))
            ctk.CTkLabel(met_frame, text=metrics_text, font=ctk.CTkFont("Consolas", 12), text_color=C_TEXT, justify="left").pack(anchor="w", padx=10, pady=(0,8))
        else:
            ctk.CTkLabel(stats, text="(No Target Column found for Evaluation - Predictions Only)", font=ctk.CTkFont("Segoe UI", 11), text_color=C_MUTED).pack(anchor="w", padx=16, pady=(0, 10))

        table_frame = ctk.CTkFrame(self.results_container, fg_color="transparent")
        table_frame.pack(fill="both", expand=True)

        scroll_y = ctk.CTkScrollbar(table_frame, orientation="vertical")
        scroll_y.pack(side="right", fill="y")
        scroll_x = ctk.CTkScrollbar(table_frame, orientation="horizontal")
        scroll_x.pack(side="bottom", fill="x")

        tree = ttk.Treeview(table_frame, selectmode="extended", yscrollcommand=scroll_y.set, xscrollcommand=scroll_x.set)
        tree.pack(side="left", fill="both", expand=True)

        scroll_y.configure(command=tree.yview)
        scroll_x.configure(command=tree.xview)

        cols = df.columns.tolist()
        tree['columns'] = cols
        tree.column("#0", width=0, stretch=tk.NO)
        tree.heading("#0", text="", anchor=tk.W)

        for col in cols:
            w = 250 if col == 'title' else 140
            tree.column(col, anchor=tk.CENTER, width=w, minwidth=w, stretch=False)
            tree.heading(col, text=col, anchor=tk.CENTER)

        for row in df.values.tolist(): tree.insert("", tk.END, values=row)

    def _export_results(self):
        if getattr(self, 'pred_df', None) is None: return messagebox.showinfo("No Results", "Run predictions first to export!")
        path = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV", "*.csv")])
        if path:
            self.pred_df.to_csv(path, index=False)
            messagebox.showinfo("Exported", f"Saved to {path}")

    def _show_eda_tab(self):
        self._clear_content()
        self._set_active_nav("EDA Plots")
        ctk.CTkLabel(self.content, text="🔍  EDA Plots", font=ctk.CTkFont("Georgia", 26, "bold"), text_color=C_TEXT).pack(anchor="w", padx=24, pady=(20, 4))
        scroll = ctk.CTkScrollableFrame(self.content, fg_color=C_BG)
        scroll.pack(fill="both", expand=True, padx=24, pady=(0, 16))

        plots = [("Raw vs Log Popularity", self._eda_p1_popularity_dist),("Top 20 Features", self._eda_p1_corr_bar),("Inter-Correlation", self._eda_p1_heatmap),("Features vs Target", self._eda_p1_scatter)] if self.task_type == "regression" else [("Class Distribution", self._eda_p2_class_dist),("Key Features per Class", self._eda_p2_boxplots),("Release Era", self._eda_p2_era),("Feature Correlation", self._eda_p2_heatmap),("Top Genres per Class", self._eda_p2_genres)]
        for title, fn in plots:
            card = ctk.CTkFrame(scroll, fg_color=C_CARD, border_color=C_BORDER, border_width=1, corner_radius=12)
            card.pack(fill="x", pady=6)
            hdr = ctk.CTkFrame(card, fg_color="transparent"); hdr.pack(fill="x", padx=14, pady=10)
            ctk.CTkLabel(hdr, text=title, font=ctk.CTkFont("Segoe UI", 13, "bold"), text_color=C_TEXT).pack(side="left")
            ctk.CTkButton(hdr, text="Show Plot 📊", fg_color=C_ACCENT, hover_color="#1F6FEB", corner_radius=8, height=32, width=120, command=fn).pack(side="right")

    def _plot_in_window(self, fig, title):
        win = ctk.CTkToplevel(self)
        win.title(title); win.geometry("900x620"); win.configure(fg_color=C_BG)
        win.attributes('-topmost', True); win.after(100, lambda: win.attributes('-topmost', False)); win.focus_force()
        canvas = FigureCanvasTkAgg(fig, master=win); canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)
        ctk.CTkButton(win, text="💾 Save PNG", fg_color=C_ACCENT, command=lambda: self._save_fig(fig)).pack(pady=8)

    def _save_fig(self, fig):
        path = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG", "*.png"), ("PDF", "*.pdf")])
        if path: fig.savefig(path, dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor()); messagebox.showinfo("Saved", f"Plot saved to {path}")

    def _eda_p1_popularity_dist(self):
        df = self._get_clean_df_with_target('regression')
        if 'popularity' not in df.columns: return messagebox.showinfo("Missing", "Run predictions first.")
        df = df[df['popularity'] > 0].dropna(subset=['popularity'])
        fig, axes = plt.subplots(1, 2, figsize=(13, 4), facecolor='#0D1117')
        for ax in axes: ax.set_facecolor('#161B22'); self._clean_ax(ax)
        axes[0].hist(df['popularity'].clip(upper=df['popularity'].quantile(0.99)), bins=80, color=C_ACCENT, alpha=0.85, edgecolor='none')
        axes[0].set_title("Popularity"); axes[1].hist(np.log1p(df['popularity']), bins=80, color=C_ACCENT2, alpha=0.85, edgecolor='none')
        axes[1].set_title("log1p(Popularity)"); fig.suptitle("Target Distribution", fontsize=13)
        plt.tight_layout(); self._plot_in_window(fig, "Distribution")

    def _eda_p1_corr_bar(self):
        df = self._get_clean_df_with_target('regression')
        if 'popularity' not in df.columns: return messagebox.showinfo("Missing", "Run predictions first.")
        df['log_popularity'] = np.log1p(df['popularity'].clip(lower=0))
        corr = df.select_dtypes(include=[np.number]).corr()['log_popularity'].drop('log_popularity').abs().sort_values(ascending=False).head(20)
        fig, ax = plt.subplots(figsize=(10, 6), facecolor='#0D1117')
        ax.set_facecolor('#161B22'); self._clean_ax(ax); corr[::-1].plot(kind='barh', ax=ax, color=C_ACCENT, edgecolor='none')
        ax.set_title("Top 20 Correlated Features"); plt.tight_layout(); self._plot_in_window(fig, "Correlation")

    def _eda_p1_heatmap(self):
        df = self._get_clean_df_with_target('regression')
        if 'popularity' not in df.columns: return messagebox.showinfo("Missing", "Run predictions first.")
        df['log_popularity'] = np.log1p(df['popularity'].clip(lower=0))
        num = df.select_dtypes(include=[np.number])
        top = num.corr()['log_popularity'].drop('log_popularity').abs().sort_values(ascending=False).head(12).index.tolist() + ['log_popularity']
        fig, ax = plt.subplots(figsize=(12, 9), facecolor='#0D1117')
        ax.set_facecolor('#161B22'); self._clean_ax(ax)
        sns.heatmap(num[[c for c in top if c in num.columns]].corr(), annot=True, fmt='.2f', cmap='coolwarm', center=0, ax=ax, linewidths=0.5)
        plt.tight_layout(); self._plot_in_window(fig, "Heatmap")

    def _eda_p1_scatter(self):
        df = self._get_clean_df_with_target('regression')
        if 'popularity' not in df.columns: return messagebox.showinfo("Missing", "Run predictions first.")
        df['log_popularity'] = np.log1p(df['popularity'].clip(lower=0))
        feats = [c for c in ['vote_average', 'vote_count', 'runtime', 'budget', 'revenue'] if c in df.columns]
        fig, axes = plt.subplots(1, len(feats), figsize=(5 * len(feats), 4), facecolor='#0D1117')
        if len(feats) == 1: axes = [axes]
        for ax, feat in zip(axes, feats):
            ax.set_facecolor('#161B22'); self._clean_ax(ax)
            ax.scatter(df[feat].clip(upper=df[feat].quantile(0.99)), df['log_popularity'], alpha=0.5, s=15, color=C_ACCENT, edgecolor='none')
            ax.set_title(f"{feat} vs target")
        plt.tight_layout(); self._plot_in_window(fig, "Scatters")

    def _eda_p2_class_dist(self):
        df = self._get_clean_df_with_target('classification')
        # if 'popularityLevel' not in df.columns: return messagebox.showinfo("Missing", "Run predictions first.")
        if 'popularityLevel' not in df.columns:
           messagebox.showinfo("Target Missing",
        "popularityLevel not found.\nRun predictions first so the column is available.")
           return
        ORDER, PALETTE = ['Very Low', 'Low', 'Medium', 'High'], ['#E74C3C', '#2ECC71', '#3498DB', '#F39C12']
        counts = df['popularityLevel'].value_counts().reindex(ORDER, fill_value=0)
        fig, axes = plt.subplots(1, 2, figsize=(13, 5), facecolor='#0D1117')
        for ax in axes: ax.set_facecolor('#161B22'); self._clean_ax(ax)
        axes[0].bar(counts.index, counts.values, color=PALETTE, edgecolor='none'); axes[0].set_title("Class Frequency")
        axes[1].pie(counts.values, labels=counts.index, colors=PALETTE, autopct='%1.1f%%', startangle=90, wedgeprops={'edgecolor': 'none'}, textprops={'color': C_TEXT})
        axes[1].set_title("Class Share"); plt.tight_layout(); self._plot_in_window(fig, "Distribution")

    def _eda_p2_boxplots(self):
        df = self._get_clean_df_with_target('classification')

        if 'popularityLevel' not in df.columns:
         messagebox.showinfo("Target Missing",
        "popularityLevel not found.\nRun predictions first so the column is available.")
         return
        ORDER, PALETTE = ['Very Low', 'Low', 'Medium', 'High'], ['#E74C3C', '#2ECC71', '#3498DB', '#F39C12']
        for c in ['vote_count', 'budget', 'revenue']:
            if c in df.columns: df[f'log_{c}'] = np.log1p(df[c].fillna(0).clip(lower=0))
        feats = [c for c in ['log_vote_count', 'log_budget', 'log_revenue'] if c in df.columns]
        fig, axes = plt.subplots(1, len(feats), figsize=(5 * len(feats), 5), facecolor='#0D1117')
        if len(feats) == 1: axes = [axes]
        for ax, feat in zip(axes, feats):
            ax.set_facecolor('#161B22'); self._clean_ax(ax)
            sns.boxplot(data=df, x='popularityLevel', y=feat, order=ORDER, palette=PALETTE, ax=ax, linewidth=1.2, fliersize=3)
            ax.set_title(feat)
        plt.tight_layout(); self._plot_in_window(fig, "Class Distributions")

    def _eda_p2_era(self):
        df = self._get_clean_df_with_target('classification')
        if 'popularityLevel' not in df.columns or 'release_date' not in df.columns: return
        df['release_year'] = pd.to_datetime(df['release_date'], errors='coerce').dt.year
        ORDER, PALETTE = ['Very Low', 'Low', 'Medium', 'High'], ['#E74C3C', '#2ECC71', '#3498DB', '#F39C12']
        era_order = ['Pre-1950', '1950s-60s', '1970s-80s', '1990s', '2000s', '2010s', '2020s']
        df['release_era'] = pd.cut(df['release_year'].fillna(0), bins=[0, 1950, 1970, 1990, 2000, 2010, 2020, 2030], labels=era_order).astype(str)
        ct = df.groupby(['release_era', 'popularityLevel']).size().unstack(fill_value=0).reindex(index=era_order, columns=ORDER, fill_value=0)
        fig, axes = plt.subplots(1, 2, figsize=(16, 5), facecolor='#0D1117')
        for ax in axes: ax.set_facecolor('#161B22'); self._clean_ax(ax)
        ct.plot(kind='bar', ax=axes[0], color=PALETTE, edgecolor='none'); axes[0].set_title("Count by Era"); axes[0].tick_params(axis='x', rotation=35)
        ct.div(ct.sum(axis=1), axis=0).mul(100).plot(kind='bar', stacked=True, ax=axes[1], color=PALETTE, edgecolor='none'); axes[1].set_title("Share by Era"); axes[1].tick_params(axis='x', rotation=35)
        plt.tight_layout(); self._plot_in_window(fig, "Era")

    def _eda_p2_heatmap(self):
        df = self._get_clean_df_with_target('classification')
        for c in ['vote_count', 'budget', 'revenue']:
            if c in df.columns: df[f'log_{c}'] = np.log1p(df[c].fillna(0).clip(lower=0))
        num_cols = [c for c in ['log_vote_count', 'log_budget', 'log_revenue', 'genre_count', 'company_count', 'is_major_studio', 'overview_word_count', 'is_english', 'runtime'] if c in df.columns]
        if len(num_cols) < 2: return
        fig, ax = plt.subplots(figsize=(11, 9), facecolor='#0D1117')
        ax.set_facecolor('#161B22'); self._clean_ax(ax)
        sns.heatmap(df[num_cols].corr(), annot=True, fmt='.2f', cmap='coolwarm', center=0, ax=ax, linewidths=0.5, annot_kws={"size": 9})
        ax.set_title("Correlation Heatmap"); plt.tight_layout(); self._plot_in_window(fig, "Heatmap")

    def _eda_p2_genres(self):
        df = self._get_clean_df_with_target('classification')
        if 'popularityLevel' not in df.columns or 'genres' not in df.columns: return
        ORDER, PALETTE = ['Very Low', 'Low', 'Medium', 'High'], ['#E74C3C', '#2ECC71', '#3498DB', '#F39C12']
        df['genres_list'] = df['genres'].fillna('').str.split(',').apply(lambda x: [i.strip() for i in x if i.strip()])
        df2 = df[['popularityLevel', 'genres_list']].explode('genres_list')
        top10 = df2[df2['genres_list'] != '']['genres_list'].value_counts().head(10).index
        g_ct = df2[df2['genres_list'].isin(top10)].groupby(['genres_list', 'popularityLevel']).size().unstack(fill_value=0).reindex(columns=ORDER, fill_value=0)
        fig, ax = plt.subplots(figsize=(13, 6), facecolor='#0D1117')
        ax.set_facecolor('#161B22'); self._clean_ax(ax)
        g_ct.plot(kind='bar', ax=ax, color=PALETTE, edgecolor='none'); ax.set_title("Top 10 Genres"); ax.tick_params(axis='x', rotation=35); ax.legend(title='Class')
        plt.tight_layout(); self._plot_in_window(fig, "Genres")

    def _show_model_plots_tab(self):
        self._clear_content()
        self._set_active_nav("Model Plots")
        ctk.CTkLabel(self.content, text="📈  Model Performance Plots", font=ctk.CTkFont("Georgia", 26, "bold"), text_color=C_TEXT).pack(anchor="w", padx=24, pady=(20, 4))
        scroll = ctk.CTkScrollableFrame(self.content, fg_color=C_BG)
        scroll.pack(fill="both", expand=True, padx=24, pady=(0, 16))

        plots = [("Evaluation Metrics", self._mp1_metrics_plot),("Distributions", self._mp1_pred_actual),("Residuals", self._mp1_residuals)] if self.task_type == "regression" else [("Evaluation Metrics", self._mp2_metrics_plot),("Distribution", self._mp2_accuracy)]
        for title, fn in plots:
            card = ctk.CTkFrame(scroll, fg_color=C_CARD, border_color=C_BORDER, border_width=1, corner_radius=12)
            card.pack(fill="x", pady=6)
            hdr = ctk.CTkFrame(card, fg_color="transparent"); hdr.pack(fill="x", padx=14, pady=10)
            ctk.CTkLabel(hdr, text=title, font=ctk.CTkFont("Segoe UI", 13, "bold"), text_color=C_TEXT).pack(side="left")
            ctk.CTkButton(hdr, text="Show Plot 📊", fg_color=C_ACCENT2, hover_color="#2EA043", corner_radius=8, height=32, width=120, command=fn).pack(side="right")

    def _mp1_metrics_plot(self):
        if getattr(self, 'pred_df', None) is None or 'Actual_Popularity' not in self.pred_df.columns: return messagebox.showinfo("Missing", "Run with Target.")
        models = [c.replace('_popularity', '') for c in self.pred_df.columns if c.endswith('_popularity')]
        actual = self.pred_df['Actual_Popularity'].values
        r2s, mses, rmses = [], [], []
        for m in models:
            pred = self.pred_df[f'{m}_popularity'].values
            mse = mean_squared_error(actual, pred); mses.append(mse); rmses.append(np.sqrt(mse)); r2s.append(max(0, r2_score(actual, pred)))
        fig, axes = plt.subplots(1, 3, figsize=(15, 5), facecolor='#0D1117')
        for ax in axes: ax.set_facecolor('#161B22'); self._clean_ax(ax)
        sns.barplot(x=models, y=r2s, ax=axes[0], palette="viridis"); axes[0].set_title("R² Score")
        sns.barplot(x=models, y=mses, ax=axes[1], palette="mako"); axes[1].set_title("MSE")
        sns.barplot(x=models, y=rmses, ax=axes[2], palette="magma"); axes[2].set_title("RMSE")
        plt.tight_layout(); self._plot_in_window(fig, "Metrics")

    def _mp2_metrics_plot(self):
        if getattr(self, 'pred_df', None) is None or 'Actual_Class' not in self.pred_df.columns: return messagebox.showinfo("Missing", "Run with Target.")
        models = [c for c in self.pred_df.columns if c not in ['title', 'Actual_Class'] and not c.endswith('_confidence')]
        actual = self.pred_df['Actual_Class'].values
        accs, f1s = [], []
        for m in models:
            pred = self.pred_df[m].values
            accs.append(accuracy_score(actual, pred)); f1s.append(f1_score(actual, pred, average='macro'))
        fig, axes = plt.subplots(1, 2, figsize=(12, 5), facecolor='#0D1117')
        for ax in axes: ax.set_facecolor('#161B22'); self._clean_ax(ax)
        sns.barplot(x=models, y=accs, ax=axes[0], palette="viridis"); axes[0].set_title("Accuracy"); axes[0].set_ylim(0, 1)
        sns.barplot(x=models, y=f1s, ax=axes[1], palette="mako"); axes[1].set_title("F1 Score (Macro)"); axes[1].set_ylim(0, 1)
        plt.tight_layout(); self._plot_in_window(fig, "Metrics")

    def _mp1_pred_actual(self):
        if self.pred_df is None: return
        models = [(c.replace('_log', ''), c) for c in self.pred_df.columns if c.endswith('_log')]
        fig, axes = plt.subplots(1, len(models), figsize=(6 * len(models), 5), facecolor='#0D1117')
        if len(models) == 1: axes = [axes]
        for ax, (name, col) in zip(axes, models):
            ax.set_facecolor('#161B22'); self._clean_ax(ax)
            sns.kdeplot(self.pred_df[col].values, fill=True, color=C_ACCENT, ax=ax); ax.set_title(name)
        plt.tight_layout(); self._plot_in_window(fig, "Distributions")

    def _mp1_residuals(self):
        if self.pred_df is None: return
        log_cols = [c for c in self.pred_df.columns if c.endswith('_log')]
        fig, axes = plt.subplots(1, len(log_cols), figsize=(6 * len(log_cols), 4), facecolor='#0D1117')
        if len(log_cols) == 1: axes = [axes]
        for ax, col in zip(axes, log_cols):
            ax.set_facecolor('#161B22'); self._clean_ax(ax)
            vals = self.pred_df[col].values
            ax.hist(vals - vals.mean(), bins=60, color=C_ACCENT, alpha=0.8); ax.set_title(col.replace('_log', ''))
        plt.tight_layout(); self._plot_in_window(fig, "Variations")

    def _mp2_accuracy(self):
        if getattr(self, 'pred_df', None) is None: return
        class_cols = [c for c in self.pred_df.columns if c not in ['title', 'Actual_Class'] and not c.endswith('_confidence')]
        ORDER, PALETTE = ['Very Low', 'Low', 'Medium', 'High'], ['#E74C3C', '#2ECC71', '#3498DB', '#F39C12', '#9B59B6', '#1ABC9C']
        fig, ax = plt.subplots(figsize=(10, 6), facecolor='#0D1117')
        ax.set_facecolor('#161B22'); self._clean_ax(ax)
        width = 0.8 / len(class_cols)
        for i, col in enumerate(class_cols):
            counts = self.pred_df[col].value_counts().reindex(ORDER, fill_value=0)
            ax.bar(np.arange(len(ORDER)) + i * width, counts.values / counts.sum(), width=width*0.9, label=col, color=PALETTE[i % len(PALETTE)])
        ax.set_xticks(np.arange(len(ORDER)) + width * len(class_cols) / 2 - width/2); ax.set_xticklabels(ORDER)
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left'); plt.tight_layout(); self._plot_in_window(fig, "Distribution")

    def _show_new_file_tab(self):
        self._clear_content()
        self._set_active_nav("New File")
        ctk.CTkLabel(self.content, text="📂  Upload New File", font=ctk.CTkFont("Georgia", 26, "bold"), text_color=C_TEXT).pack(anchor="w", padx=24, pady=(20, 4))
        ctk.CTkLabel(self.content, text="Upload a new CSV to run predictions on fresh data", font=ctk.CTkFont("Segoe UI", 12), text_color=C_MUTED).pack(anchor="w", padx=24, pady=(0, 30))
        center = ctk.CTkFrame(self.content, fg_color="transparent")
        center.pack(expand=True)
        box = ctk.CTkFrame(center, fg_color=C_CARD, border_color=C_BORDER, border_width=2, corner_radius=16, width=500, height=200)
        box.pack(pady=16); box.pack_propagate(False)
        ctk.CTkLabel(box, text="📋", font=("Segoe UI Emoji", 40)).place(relx=0.5, rely=0.35, anchor="center")
        ctk.CTkLabel(box, text="Drop or click to select new CSV", font=ctk.CTkFont("Segoe UI", 14), text_color=C_MUTED).place(relx=0.5, rely=0.62, anchor="center")
        box.bind("<Button-1>", lambda e: self._load_new_csv())
        self.new_csv_status = ctk.CTkLabel(center, text="", font=ctk.CTkFont("Segoe UI", 13)); self.new_csv_status.pack(pady=6)
        ctk.CTkButton(center, text="Browse CSV file", font=ctk.CTkFont("Segoe UI", 14), fg_color=C_ACCENT, hover_color="#1F6FEB", corner_radius=10, width=200, height=44, command=self._load_new_csv).pack(pady=10)

    def _load_new_csv(self):
        path = filedialog.askopenfilename(filetypes=[("CSV files", "*.csv"), ("All files", "*.*")])
        if not path: return
        self.new_csv_status.configure(text="⏳ Loading…", text_color=C_GOLD); self.update()
        try:
            try: df = pd.read_csv(path, low_memory=False, encoding='utf-8')
            except UnicodeDecodeError: df = pd.read_csv(path, low_memory=False, encoding='latin1')
            self.new_csv_status.configure(text=f"✅  {os.path.basename(path)}  —  {len(df):,} rows", text_color=C_ACCENT2)
            self.df_raw, self.pred_df, self.metrics_text = df, None, None
            self.after(600, self._show_results_tab)
        except Exception as e: self.new_csv_status.configure(text=f"❌ {e}", text_color=C_WARN)

    def _clear(self):
        for w in self.winfo_children(): w.destroy()


if __name__ == "__main__":
    app = MoviePredictionApp()
    app.mainloop()