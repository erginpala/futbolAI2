import hashlib
import json
import os
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import StratifiedKFold, TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from xgboost import XGBClassifier, XGBRegressor

try:
    from lightgbm import LGBMClassifier, LGBMRegressor
    HAS_LGBM = True
except ImportError:
    HAS_LGBM = False

try:
    from catboost import CatBoostClassifier, CatBoostRegressor
    HAS_CATBOOST = True
except ImportError:
    HAS_CATBOOST = False

from models import FootballModels


def _build_temporal_cv(y, n_splits=3):
    """
    Zaman serisi sızıntısını önlemek için ilk eğitim diliminde tüm sınıflar
    mevcutsa TimeSeriesSplit, küçük sentetik veri setlerinde StratifiedKFold döndürür.
    """
    y_arr = np.asarray(y)
    n_classes = len(np.unique(y_arr))
    if len(y_arr) >= 180:
        tss = TimeSeriesSplit(n_splits=n_splits)
        valid_tss = True
        for train_idx, val_idx in tss.split(y_arr):
            if len(np.unique(y_arr[train_idx])) < n_classes or len(np.unique(y_arr[val_idx])) < 2:
                valid_tss = False
                break
        if valid_tss:
            return tss
    return StratifiedKFold(n_splits=n_splits, shuffle=False)


class EnsembleSoftVotingClassifier:
    """
    XGBoost, LightGBM ve CatBoost modellerinden oluşan,
    kronolojik TimeSeriesSplit Platt Scaling (Sigmoid) kalibrasyonlu
    Soft-Voting Ensemble sınıflandırıcı.
    """

    def __init__(self, random_state=42, n_jobs=4):
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.fitted_models = []
        self.classes_ = None

    def fit(self, X, y):
        self.fitted_models = []
        cv_splitter = _build_temporal_cv(y, n_splits=3)

        xgb = XGBClassifier(
            n_estimators=130,
            learning_rate=0.045,
            max_depth=3,
            min_child_weight=5,
            subsample=0.85,
            colsample_bytree=0.80,
            reg_alpha=0.5,
            reg_lambda=2.5,
            objective='multi:softprob',
            eval_metric='mlogloss',
            tree_method='hist',
            random_state=self.random_state,
            n_jobs=self.n_jobs,
        )
        cal_xgb = CalibratedClassifierCV(estimator=xgb, method='sigmoid', cv=cv_splitter)
        cal_xgb.fit(X, y)
        self.fitted_models.append(('xgb', cal_xgb))

        if HAS_LGBM:
            lgb = LGBMClassifier(
                n_estimators=130,
                learning_rate=0.045,
                max_depth=3,
                num_leaves=12,
                min_child_samples=25,
                subsample=0.85,
                colsample_bytree=0.80,
                reg_alpha=0.5,
                reg_lambda=2.5,
                objective='multiclass',
                random_state=self.random_state,
                verbose=-1,
                n_jobs=self.n_jobs,
            )
            cal_lgb = CalibratedClassifierCV(estimator=lgb, method='sigmoid', cv=_build_temporal_cv(y, 3))
            cal_lgb.fit(X, y)
            self.fitted_models.append(('lightgbm', cal_lgb))

        if HAS_CATBOOST:
            cb = CatBoostClassifier(
                iterations=140,
                learning_rate=0.05,
                depth=4,
                l2_leaf_reg=4.0,
                loss_function='MultiClass',
                random_seed=self.random_state,
                verbose=0,
                thread_count=self.n_jobs,
            )
            cal_cb = CalibratedClassifierCV(estimator=cb, method='sigmoid', cv=_build_temporal_cv(y, 3))
            cal_cb.fit(X, y)
            self.fitted_models.append(('catboost', cal_cb))

        self.classes_ = self.fitted_models[0][1].classes_
        return self

    def predict_proba(self, X):
        prob_sum = None
        for _, model in self.fitted_models:
            p = model.predict_proba(X)
            prob_sum = p.copy() if prob_sum is None else (prob_sum + p)
        avg_probs = prob_sum / len(self.fitted_models)
        totals = avg_probs.sum(axis=1, keepdims=True)
        totals[totals <= 0] = 1.0
        return avg_probs / totals

    def predict(self, X):
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]


class EnsemblePoissonRegressor:
    """
    XGBoost, LightGBM ve CatBoost Poisson regresyon modellerinden oluşan
    gol beklentisi (xG / λ) topluluğu.
    """

    def __init__(self, random_state=42, n_jobs=4):
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.fitted_models = []

    def fit(self, X, y):
        self.fitted_models = []

        xgb = XGBRegressor(
            n_estimators=160,
            learning_rate=0.04,
            max_depth=3,
            min_child_weight=6,
            subsample=0.85,
            colsample_bytree=0.80,
            reg_lambda=3.5,
            objective='count:poisson',
            eval_metric='poisson-nloglik',
            tree_method='hist',
            random_state=self.random_state,
            n_jobs=self.n_jobs,
        )
        xgb.fit(X, y)
        self.fitted_models.append(('xgb', xgb))

        if HAS_LGBM:
            lgb = LGBMRegressor(
                n_estimators=160,
                learning_rate=0.04,
                max_depth=3,
                num_leaves=12,
                min_child_samples=25,
                subsample=0.85,
                colsample_bytree=0.80,
                reg_lambda=3.5,
                objective='poisson',
                random_state=self.random_state,
                verbose=-1,
                n_jobs=self.n_jobs,
            )
            lgb.fit(X, y)
            self.fitted_models.append(('lightgbm', lgb))

        if HAS_CATBOOST:
            cb = CatBoostRegressor(
                iterations=160,
                learning_rate=0.04,
                depth=4,
                l2_leaf_reg=4.0,
                loss_function='Poisson',
                random_seed=self.random_state,
                verbose=0,
                thread_count=self.n_jobs,
            )
            cb.fit(X, y)
            self.fitted_models.append(('catboost', cb))

        return self

    def predict(self, X):
        pred_sum = None
        for _, model in self.fitted_models:
            p = model.predict(X)
            pred_sum = p.copy() if pred_sum is None else (pred_sum + p)
        return pred_sum / len(self.fitted_models)


class EnsembleScoreClassifier:
    """
    Doğru maç skoru sınıflandırması (0-0 .. 3-3 + Other) için soft-voting topluluğu.
    """

    SCORE_CLASSES = (
        '0-0', '1-0', '0-1', '1-1',
        '2-0', '0-2', '2-1', '1-2', '2-2',
        '3-0', '0-3', '3-1', '1-3', '3-2', '2-3', '3-3',
        'Other',
    )

    def __init__(self, random_state=42, n_jobs=4):
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.fitted_models = []
        self.classes_ = None

    def fit(self, X, y):
        self.fitted_models = []
        self.classes_ = np.sort(np.unique(y))

        # Doğrudan çok-sınıflı log-loss (softprob) optimize edildiği için
        # 17 sınıfta 3-katlı iç CV kalibrasyonu gereksiz 3x eğitim süresi ve 19MB model şişmesi yaratmaz
        xgb = XGBClassifier(
            n_estimators=110,
            learning_rate=0.045,
            max_depth=3,
            min_child_weight=6,
            subsample=0.85,
            colsample_bytree=0.80,
            reg_lambda=3.0,
            objective='multi:softprob',
            eval_metric='mlogloss',
            tree_method='hist',
            random_state=self.random_state,
            n_jobs=self.n_jobs,
        )
        xgb.fit(X, y)
        self.fitted_models.append(('xgb', xgb))

        if HAS_LGBM:
            lgb = LGBMClassifier(
                n_estimators=110,
                learning_rate=0.045,
                max_depth=3,
                num_leaves=15,
                min_child_samples=25,
                subsample=0.85,
                colsample_bytree=0.80,
                reg_lambda=3.0,
                objective='multiclass',
                random_state=self.random_state,
                verbose=-1,
                n_jobs=self.n_jobs,
            )
            lgb.fit(X, y)
            self.fitted_models.append(('lightgbm', lgb))

        if HAS_CATBOOST:
            cb = CatBoostClassifier(
                iterations=110,
                learning_rate=0.05,
                depth=4,
                l2_leaf_reg=3.5,
                loss_function='MultiClass',
                random_seed=self.random_state,
                verbose=0,
                thread_count=self.n_jobs,
            )
            cb.fit(X, y)
            self.fitted_models.append(('catboost', cb))

        return self

    def predict_proba(self, X):
        prob_sum = np.zeros((X.shape[0], len(self.classes_)), dtype=float)
        for _, model in self.fitted_models:
            p = model.predict_proba(X)
            m_classes = getattr(model, 'classes_', self.classes_)
            if len(m_classes) == len(self.classes_) and np.array_equal(m_classes, self.classes_):
                prob_sum += p
            else:
                aligned_p = np.zeros((X.shape[0], len(self.classes_)), dtype=float)
                for idx, c in enumerate(m_classes):
                    c_loc = np.where(self.classes_ == c)[0]
                    if len(c_loc) > 0:
                        aligned_p[:, c_loc[0]] = p[:, idx]
                prob_sum += aligned_p

        avg_probs = prob_sum / max(len(self.fitted_models), 1)
        totals = avg_probs.sum(axis=1, keepdims=True)
        totals[totals <= 0] = 1.0
        return avg_probs / totals

    def predict(self, X):
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]


class EnsembleBinaryClassifier:
    """
    İkili sonuçlar (2.5 Üst / Alt) için odaklı gol-temposu özellik alt kümesi üzerinde
    L2 Lojistik Regresyon + Sığ Kalibreli GBDT (XGBoost + LightGBM) topluluğu.
    """

    GOAL_KEYWORDS = (
        'xg', 'goal', 'conceded', 'over25', 'btts', 'sot',
        'shot', 'corner', 'clean_sheet', 'adj_attack', 'adj_defense', 'rest_days',
    )

    def __init__(self, random_state=42, n_jobs=4):
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.fitted_models = []
        self.selected_cols_ = None
        self.classes_ = np.array([0, 1])

    def _subset_X(self, X, fit_mode=False):
        if isinstance(X, pd.DataFrame):
            if fit_mode:
                matched = [c for c in X.columns if any(k in str(c).lower() for k in self.GOAL_KEYWORDS)]
                self.selected_cols_ = matched if len(matched) >= 6 else list(X.columns)
            if self.selected_cols_:
                return X[self.selected_cols_]
        return X

    def fit(self, X, y):
        self.fitted_models = []
        y_arr = np.asarray(y, dtype=int)
        X_sub = self._subset_X(X, fit_mode=True)
        cv_splitter = _build_temporal_cv(y_arr, n_splits=3)

        lr_pipe = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=0.08, max_iter=500, random_state=self.random_state),
        )
        lr_pipe.fit(X_sub, y_arr)
        self.fitted_models.append(('logreg', lr_pipe, 0.50))

        xgb = XGBClassifier(
            n_estimators=90,
            learning_rate=0.04,
            max_depth=2,
            min_child_weight=14,
            subsample=0.85,
            colsample_bytree=0.80,
            reg_alpha=0.8,
            reg_lambda=3.5,
            objective='binary:logistic',
            eval_metric='logloss',
            tree_method='hist',
            random_state=self.random_state,
            n_jobs=self.n_jobs,
        )
        cal_xgb = CalibratedClassifierCV(estimator=xgb, method='sigmoid', cv=cv_splitter)
        cal_xgb.fit(X_sub, y_arr)
        self.fitted_models.append(('xgb', cal_xgb, 0.25))

        if HAS_LGBM:
            lgb = LGBMClassifier(
                n_estimators=90,
                learning_rate=0.04,
                max_depth=2,
                num_leaves=6,
                min_child_samples=35,
                subsample=0.85,
                colsample_bytree=0.80,
                reg_alpha=0.8,
                reg_lambda=3.5,
                objective='binary',
                random_state=self.random_state,
                verbose=-1,
                n_jobs=self.n_jobs,
            )
            cal_lgb = CalibratedClassifierCV(estimator=lgb, method='sigmoid', cv=_build_temporal_cv(y_arr, 3))
            cal_lgb.fit(X_sub, y_arr)
            self.fitted_models.append(('lightgbm', cal_lgb, 0.25))

        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        X_sub = self._subset_X(X, fit_mode=False)
        prob_sum = None
        w_sum = 0.0
        for _, model, w in self.fitted_models:
            p = model.predict_proba(X_sub)
            prob_sum = (w * p) if prob_sum is None else (prob_sum + w * p)
            w_sum += w
        avg_probs = prob_sum / max(w_sum, 1e-9)
        totals = avg_probs.sum(axis=1, keepdims=True)
        totals[totals <= 0] = 1.0
        return avg_probs / totals


class HybridEnsembleModel:
    """
    Zaman ağırlıklı Dixon–Coles MLE tabanı üzerine kurulu, %100 saf futbol ML
    topluluğu (1X2 + 2.5 Alt/Üst + Gol λ + Skor) ve Betfair/Shin marj-arındırmalı
    harmanlama katmanı.
    """

    SCHEMA_VERSION = 11
    PREDICTABLE_PREFIXES = ('home_', 'away_', 'elo_', 'h2h_', 'diff_')
    RESULT_KEYS = ('HomeWin', 'Draw', 'AwayWin')
    MAX_MARKET_ALPHA = 0.35
    MAX_OVER25_MARKET_ALPHA = 0.55

    def __init__(self, model_dir="models_cache"):
        self.model_dir = model_dir
        if model_dir:
            os.makedirs(model_dir, exist_ok=True)
        self.models = {}
        self.over25_models = {}
        self.home_goal_models = {}
        self.away_goal_models = {}
        self.score_models = {}
        self.score_label_encoders = {}
        self.score_metadata = {}
        self.label_encoders = {}
        self.metadata = {}

    @staticmethod
    def _sanitize_column(name):
        return (
            str(name)
            .lower()
            .replace('[', '')
            .replace(']', '')
            .replace('<', 'lt_')
            .replace('>', 'gt_')
        )

    def prepare_data(self, df):
        """Yalnızca maçtan önce bilinebilen %100 saf futbol sayısal özelliklerini hazırlar."""
        work = df.copy()
        if 'FTR' not in work.columns:
            work['FTR'] = np.where(
                work['FTHG'] > work['FTAG'],
                'H',
                np.where(work['FTHG'] == work['FTAG'], 'D', 'A'),
            )

        feature_cols = [
            column
            for column in work.columns
            if str(column).lower().startswith(self.PREDICTABLE_PREFIXES)
        ]
        if not feature_cols:
            raise ValueError(
                "Öngörülebilir özellik bulunamadı. Önce "
                "UltimateFeatureEngineering.create_features çalıştırılmalı."
            )

        X = work[feature_cols].select_dtypes(include=[np.number]).copy()
        if X.empty:
            raise ValueError("ML eğitimi için sayısal özellik bulunamadı.")

        X.columns = [self._sanitize_column(column) for column in X.columns]
        if X.columns.duplicated().any():
            duplicates = sorted(set(X.columns[X.columns.duplicated()]))
            raise ValueError(f"Tekrarlanan özellik adları: {duplicates}")

        X = X.replace([np.inf, -np.inf], np.nan)
        y = work.loc[X.index, 'FTR'].astype(str)
        return X, y

    @staticmethod
    def _new_model():
        return EnsembleSoftVotingClassifier(random_state=42, n_jobs=4)

    @staticmethod
    def _new_goal_model():
        return EnsemblePoissonRegressor(random_state=42, n_jobs=4)

    @staticmethod
    def _new_over25_model():
        return EnsembleBinaryClassifier(random_state=42, n_jobs=4)

    def _data_fingerprint(self, df, feature_names):
        digest = hashlib.sha256()
        digest.update(f"schema:{self.SCHEMA_VERSION}".encode())
        digest.update("|".join(feature_names).encode())

        columns = [
            column
            for column in ('Season', 'Date', 'HomeTeam', 'AwayTeam', 'FTHG', 'FTAG')
            if column in df.columns
        ]
        stable = df[columns].copy()
        if 'Date' in stable:
            stable['Date'] = pd.to_datetime(stable['Date'], errors='coerce').astype(str)
        row_hashes = pd.util.hash_pandas_object(stable, index=False).values
        digest.update(row_hashes.tobytes())
        return digest.hexdigest()

    @staticmethod
    def _validation_mask(df):
        """
        Gürültülü küçük örneklem (ör. sezon başı 45 maç) aşırı uyumunu önlemek için:
        En yeni sezonda >= 240 maç varsa o sezonu, aksi halde kronolojik son ~300 maçı
        (veya küçük test veri setlerinde son %20'yi) doğrulama seti olarak ayırır.
        """
        n_total = len(df)
        if 'Season' in df.columns:
            seasons = sorted(df['Season'].dropna().astype(str).unique())
            if len(seasons) >= 2:
                validation_season = seasons[-1]
                mask = (df['Season'].astype(str) == validation_season).to_numpy()
                if mask.sum() >= 240 and (~mask).sum() >= 300:
                    return mask, f"season:{validation_season}"

        if n_total >= 600:
            val_size = min(340, max(240, int(n_total * 0.18)))
            split = n_total - val_size
            mask = np.arange(n_total) >= split
            return mask, f"chronological_last_{val_size}"

        split = max(1, int(n_total * 0.8))
        mask = np.arange(n_total) >= split
        return mask, "chronological_tail_20pct"

    @staticmethod
    def _ordered_probs(raw_probs, classes):
        class_to_index = {label: idx for idx, label in enumerate(classes)}
        ordered = np.zeros((len(raw_probs), 3), dtype=float)
        for target_idx, label in enumerate(('H', 'D', 'A')):
            source_idx = class_to_index.get(label)
            if source_idx is not None:
                ordered[:, target_idx] = raw_probs[:, source_idx]
        totals = ordered.sum(axis=1, keepdims=True)
        totals[totals <= 0] = 1.0
        return ordered / totals

    @staticmethod
    def _extract_valid_odds(row, columns):
        if not all(col in row.index and pd.notna(row[col]) for col in columns):
            return None
        try:
            vals = tuple(float(row[col]) for col in columns)
        except (TypeError, ValueError):
            return None
        return vals if all(np.isfinite(v) and v > 1.0 for v in vals) else None

    @classmethod
    def sharp_1x2_details_from_row(cls, row):
        """
        Satırdaki en keskin 1X2 referansını (Betfair > Pinnacle > Piyasa Ort. > B365),
        borsa olasılığını ve oynanabilir büro oranını döndürür.
        """
        raw_bfe_odds = cls._extract_valid_odds(row, ('BFEH', 'BFED', 'BFEA'))
        # Düşük likiditeli ikincil liglerde Betfair makası açık olabileceği için yalnızca <= %4.5 marjlı likit borsayı kabul et
        bfe_odds = (
            raw_bfe_odds
            if (raw_bfe_odds and sum(1.0 / v for v in raw_bfe_odds) <= 1.045)
            else None
        )
        ps_odds = cls._extract_valid_odds(row, ('PSH', 'PSD', 'PSA'))
        avg_odds = cls._extract_valid_odds(row, ('AvgH', 'AvgD', 'AvgA'))
        b365_odds = cls._extract_valid_odds(row, ('B365H', 'B365D', 'B365A'))
        max_odds = cls._extract_valid_odds(row, ('MaxH', 'MaxD', 'MaxA'))

        sharp_odds = None
        sharp_source = None
        for cand_odds, src in (
            (bfe_odds, 'Betfair'),
            (ps_odds, 'Pinnacle'),
            (avg_odds, 'Avg'),
            (b365_odds, 'B365'),
        ):
            if cand_odds is not None:
                sharp_odds = cand_odds
                sharp_source = src
                break

        playable_odds = b365_odds or avg_odds or ps_odds or bfe_odds
        sharp_probs = FootballModels.shin_probabilities_from_odds(*sharp_odds) if sharp_odds else None
        bfe_probs = FootballModels.shin_probabilities_from_odds(*bfe_odds) if bfe_odds else None
        b365_probs = FootballModels.shin_probabilities_from_odds(*b365_odds) if b365_odds else None

        return {
            'sharp_odds': sharp_odds,
            'sharp_source': sharp_source,
            'playable_odds': playable_odds,
            'bfe_odds': bfe_odds,
            'b365_odds': b365_odds,
            'max_odds': max_odds,
            'sharp_probs': sharp_probs,
            'bfe_probs': bfe_probs,
            'b365_probs': b365_probs,
        }

    @classmethod
    def sharp_over25_details_from_row(cls, row):
        """
        Satırdaki en keskin 2.5 Üst/Alt referansını (Betfair > Pinnacle > Avg > B365)
        ve oynanabilir büro oranını döndürür.
        """
        raw_bfe_ou = cls._extract_valid_odds(row, ('BFE>2.5', 'BFE<2.5'))
        bfe_ou = (
            raw_bfe_ou
            if (raw_bfe_ou and sum(1.0 / v for v in raw_bfe_ou) <= 1.045)
            else None
        )
        ps_ou = cls._extract_valid_odds(row, ('P>2.5', 'P<2.5'))
        avg_ou = cls._extract_valid_odds(row, ('Avg>2.5', 'Avg<2.5'))
        b365_ou = cls._extract_valid_odds(row, ('B365>2.5', 'B365<2.5'))
        max_ou = cls._extract_valid_odds(row, ('Max>2.5', 'Max<2.5'))

        sharp_ou = None
        sharp_source = None
        for cand_ou, src in (
            (bfe_ou, 'Betfair'),
            (ps_ou, 'Pinnacle'),
            (avg_ou, 'Avg'),
            (b365_ou, 'B365'),
        ):
            if cand_ou is not None:
                sharp_ou = cand_ou
                sharp_source = src
                break

        playable_ou = b365_ou or avg_ou or ps_ou or bfe_ou
        sharp_two = FootballModels.shin_probabilities_two_way(*sharp_ou) if sharp_ou else None
        bfe_two = FootballModels.shin_probabilities_two_way(*bfe_ou) if bfe_ou else None
        b365_two = FootballModels.shin_probabilities_two_way(*b365_ou) if b365_ou else None

        return {
            'sharp_ou25_odds': sharp_ou,
            'sharp_ou25_source': sharp_source,
            'playable_ou25_odds': playable_ou,
            'bfe_ou25_odds': bfe_ou,
            'b365_ou25_odds': b365_ou,
            'max_ou25_odds': max_ou,
            'sharp_over25_prob': float(sharp_two[0]) if sharp_two is not None else None,
            'bfe_over25_prob': float(bfe_two[0]) if bfe_two is not None else None,
            'b365_over25_prob': float(b365_two[0]) if b365_two is not None else None,
        }

    @classmethod
    def _market_probabilities_from_row(cls, row):
        """Satırdaki en keskin bahis oranlarından (Betfair öncelikli) Shin olasılık vektörünü çıkarır."""
        return cls.sharp_1x2_details_from_row(row)['sharp_probs']

    @classmethod
    def _over25_market_probability_from_row(cls, row):
        """Satırdaki en keskin 2.5 Üst/Alt oranlarından (Betfair öncelikli) Shin P(Over 2.5) çıkarır."""
        return cls.sharp_over25_details_from_row(row)['sharp_over25_prob']

    @staticmethod
    def market_probabilities_from_odds(home_odds, draw_odds, away_odds):
        shin = FootballModels.shin_probabilities_from_odds(home_odds, draw_odds, away_odds)
        if shin is None:
            return None
        return dict(zip(HybridEnsembleModel.RESULT_KEYS, shin))

    @staticmethod
    def over25_market_probability_from_odds(over_odds, under_odds):
        shin = FootballModels.shin_probabilities_two_way(over_odds, under_odds)
        if shin is None:
            return None
        return float(shin[0])

    @staticmethod
    def _fit_base_football_model(raw_train):
        """Öncelikle zaman ağırlıklı Dixon–Coles MLE fit eder; mümkün değilse ağırlıklı Poisson'a düşer."""
        football = FootballModels()
        dc_params = None
        if 'Date' in raw_train.columns and len(raw_train) >= 60:
            try:
                dc_params = football.fit_dixon_coles_mle(raw_train, xi=0.003, fit_rho=True)
                if not dc_params.get('success', False):
                    dc_params = None
            except Exception:
                dc_params = None
        stats, home_avg, away_avg = football.get_attack_defense_rates(raw_train)
        return football, dc_params, stats, home_avg, away_avg

    @staticmethod
    def _predict_base_match(football, match, dc_params, stats, home_avg, away_avg):
        if dc_params is not None:
            probs = football.calculate_match_probabilities_dc(
                match['HomeTeam'], match['AwayTeam'], dc_params
            )
            if probs is not None:
                return probs
        return football.calculate_match_probabilities(
            match['HomeTeam'], match['AwayTeam'], stats, home_avg, away_avg, allow_unknown=True
        )

    def _validate_blend(self, df, X, y, validation_mask, le):
        train_mask = ~validation_mask
        X_train = X.iloc[np.flatnonzero(train_mask)].copy()
        X_validation = X.iloc[np.flatnonzero(validation_mask)].copy()
        y_train = y.iloc[np.flatnonzero(train_mask)]
        y_validation = y.iloc[np.flatnonzero(validation_mask)]

        fill_values = X_train.median(numeric_only=True).fillna(0.0)
        X_train = X_train.fillna(fill_values)
        X_validation = X_validation.fillna(fill_values)

        validation_model = self._new_model()
        validation_model.fit(X_train, le.transform(y_train))
        ml_probs = self._ordered_probs(
            validation_model.predict_proba(X_validation),
            le.classes_,
        )

        raw_train = df.iloc[np.flatnonzero(train_mask)]
        raw_validation = df.iloc[np.flatnonzero(validation_mask)]
        home_goal_model = self._new_goal_model()
        away_goal_model = self._new_goal_model()
        home_goal_model.fit(X_train, raw_train['FTHG'].astype(float).to_numpy())
        away_goal_model.fit(X_train, raw_train['FTAG'].astype(float).to_numpy())
        home_goal_predictions = np.clip(home_goal_model.predict(X_validation), 0.05, 6.0)
        away_goal_predictions = np.clip(away_goal_model.predict(X_validation), 0.05, 6.0)

        football, dc_params, stats, home_avg, away_avg = self._fit_base_football_model(raw_train)
        dc_rho = float(dc_params['rho']) if dc_params is not None else -0.08

        base_rows = []
        base_goal_rows = []
        valid_positions = []
        for position, (_, match) in enumerate(raw_validation.iterrows()):
            probabilities = self._predict_base_match(
                football, match, dc_params, stats, home_avg, away_avg
            )
            if probabilities is None:
                continue
            base_rows.append([probabilities[key] for key in self.RESULT_KEYS])
            base_goal_rows.append([probabilities['HomeXG'], probabilities['AwayXG']])
            valid_positions.append(position)

        if not valid_positions:
            raise ValueError("Doğrulama döneminde taban model tahmini üretilemedi.")

        base_probs = np.asarray(base_rows, dtype=float)
        base_goals = np.asarray(base_goal_rows, dtype=float)
        ml_probs = ml_probs[valid_positions]
        home_goal_predictions = home_goal_predictions[valid_positions]
        away_goal_predictions = away_goal_predictions[valid_positions]
        actual_labels = y_validation.iloc[valid_positions].map({'H': 0, 'D': 1, 'A': 2}).to_numpy()
        actual_home_goals = raw_validation.iloc[valid_positions]['FTHG'].astype(int).to_numpy()
        actual_away_goals = raw_validation.iloc[valid_positions]['FTAG'].astype(int).to_numpy()

        base_loss = log_loss(actual_labels, base_probs, labels=[0, 1, 2])
        ml_loss = log_loss(actual_labels, ml_probs, labels=[0, 1, 2])

        best_alpha = 0.0
        best_loss = base_loss
        best_probs = base_probs
        for alpha in np.linspace(0.05, 0.60, 12):
            blended = (1.0 - alpha) * base_probs + alpha * ml_probs
            candidate_loss = log_loss(actual_labels, blended, labels=[0, 1, 2])
            if candidate_loss < best_loss:
                best_alpha = float(alpha)
                best_loss = float(candidate_loss)
                best_probs = blended

        if base_loss - best_loss < 0.0008:
            best_alpha = 0.0
            best_loss = float(base_loss)
            best_probs = base_probs

        # Piyasa harmanlaması: Value Bet kenarını koruyacak şekilde MAX_MARKET_ALPHA (0.35) tavanlı!
        market_rows = [
            self._market_probabilities_from_row(raw_validation.iloc[position])
            for position in valid_positions
        ]
        market_mask = np.asarray([row is not None for row in market_rows], dtype=bool)
        market_alpha = 0.0
        final_loss = float(best_loss)
        final_probs = best_probs
        market_loss = None
        if market_mask.any():
            market_probs = np.zeros_like(best_probs)
            market_probs[market_mask] = np.asarray([row for row in market_rows if row is not None])
            market_loss = log_loss(
                actual_labels[market_mask],
                market_probs[market_mask],
                labels=[0, 1, 2],
            )
            for alpha in np.linspace(0.05, self.MAX_MARKET_ALPHA, 7):
                candidate = best_probs.copy()
                candidate[market_mask] = (
                    (1.0 - alpha) * best_probs[market_mask]
                    + alpha * market_probs[market_mask]
                )
                candidate_loss = log_loss(actual_labels, candidate, labels=[0, 1, 2])
                if candidate_loss < final_loss:
                    market_alpha = float(alpha)
                    final_loss = float(candidate_loss)
                    final_probs = candidate
            if best_loss - final_loss < 0.0008:
                market_alpha = 0.0
                final_loss = float(best_loss)
                final_probs = best_probs

        def score_metrics(goal_alpha):
            total = 0.0
            correct_top1 = 0
            for index in range(len(valid_positions)):
                home_rate = (1.0 - goal_alpha) * base_goals[index, 0] + goal_alpha * home_goal_predictions[index]
                away_rate = (1.0 - goal_alpha) * base_goals[index, 1] + goal_alpha * away_goal_predictions[index]
                matrix = football.probabilities_from_expected_goals(
                    home_rate, away_rate, rho=dc_rho, use_bivariate=False
                )['ProbMatrix']
                matrix = football.adjust_matrix_to_probs(
                    matrix, dict(zip(self.RESULT_KEYS, best_probs[index]))
                )
                hg = actual_home_goals[index]
                ag = actual_away_goals[index]
                prob = matrix[hg, ag] if hg < matrix.shape[0] and ag < matrix.shape[1] else 1e-12
                total -= np.log(max(float(prob), 1e-12))
                predicted = np.unravel_index(np.argmax(matrix), matrix.shape)
                correct_top1 += int(predicted == (int(hg), int(ag)))
            return total / len(valid_positions), correct_top1 / len(valid_positions)

        base_score_loss, base_score_accuracy = score_metrics(0.0)
        goal_alpha = 0.0
        goal_score_loss = base_score_loss
        goal_score_accuracy = base_score_accuracy
        for alpha in np.linspace(0.10, 0.50, 5):
            candidate_loss, candidate_accuracy = score_metrics(float(alpha))
            if candidate_loss < goal_score_loss:
                goal_alpha = float(alpha)
                goal_score_loss = float(candidate_loss)
                goal_score_accuracy = float(candidate_accuracy)
        if base_score_loss - goal_score_loss < 0.003:
            goal_alpha = 0.0
            goal_score_loss = float(base_score_loss)
            goal_score_accuracy = float(base_score_accuracy)

        # ── 2.5 ALT/ÜST İKİLİ (BINARY) ML VE BORSA KALİBRASYONU ──────────────
        y_o25_train = ((raw_train['FTHG'].astype(int) + raw_train['FTAG'].astype(int)) >= 3).astype(int).to_numpy()
        actual_over25 = ((actual_home_goals + actual_away_goals) >= 3).astype(int)

        base_over25 = np.zeros(len(valid_positions), dtype=float)
        for index in range(len(valid_positions)):
            home_rate = (1.0 - goal_alpha) * base_goals[index, 0] + goal_alpha * home_goal_predictions[index]
            away_rate = (1.0 - goal_alpha) * base_goals[index, 1] + goal_alpha * away_goal_predictions[index]
            matrix = football.probabilities_from_expected_goals(
                home_rate, away_rate, rho=dc_rho, use_bivariate=False
            )['ProbMatrix']
            matrix = football.adjust_matrix_to_probs(
                matrix, dict(zip(self.RESULT_KEYS, best_probs[index]))
            )
            grid = np.indices(matrix.shape)
            base_over25[index] = float(matrix[(grid[0] + grid[1]) >= 3].sum())

        base_over25 = np.clip(base_over25, 1e-6, 1.0 - 1e-6)
        has_two_o25_classes = len(np.unique(y_o25_train)) >= 2 and len(np.unique(actual_over25)) >= 2

        over25_blend_alpha = 0.0
        over25_market_alpha = 0.0
        best_over25 = base_over25.copy()
        final_over25 = base_over25.copy()
        base_o25_loss = float(log_loss(actual_over25, base_over25, labels=[0, 1]))
        ml_o25_loss = None
        pure_o25_loss = base_o25_loss
        final_o25_loss = base_o25_loss

        if has_two_o25_classes:
            val_o25_model = self._new_over25_model()
            val_o25_model.fit(X_train, y_o25_train)
            o25_raw = val_o25_model.predict_proba(X_validation)
            idx_pos1 = int(np.where(val_o25_model.classes_ == 1)[0][0])
            ml_over25 = np.clip(o25_raw[valid_positions, idx_pos1], 1e-6, 1.0 - 1e-6)
            ml_o25_loss = float(log_loss(actual_over25, ml_over25, labels=[0, 1]))

            for alpha in np.linspace(0.05, 0.65, 13):
                cand = np.clip((1.0 - alpha) * base_over25 + alpha * ml_over25, 1e-6, 1.0 - 1e-6)
                cand_loss = float(log_loss(actual_over25, cand, labels=[0, 1]))
                if cand_loss < pure_o25_loss:
                    over25_blend_alpha = float(alpha)
                    pure_o25_loss = cand_loss
                    best_over25 = cand
            if base_o25_loss - pure_o25_loss < 0.0006:
                over25_blend_alpha = 0.0
                pure_o25_loss = base_o25_loss
                best_over25 = base_over25.copy()

            final_over25 = best_over25.copy()
            final_o25_loss = pure_o25_loss
            o25_mkt_rows = [
                self._over25_market_probability_from_row(raw_validation.iloc[position])
                for position in valid_positions
            ]
            o25_mkt_mask = np.asarray([v is not None for v in o25_mkt_rows], dtype=bool)
            if o25_mkt_mask.any():
                o25_mkt_vec = np.zeros_like(best_over25)
                o25_mkt_vec[o25_mkt_mask] = np.clip(
                    np.asarray([v for v in o25_mkt_rows if v is not None], dtype=float),
                    1e-6,
                    1.0 - 1e-6,
                )
                for alpha in np.linspace(0.05, self.MAX_OVER25_MARKET_ALPHA, 8):
                    cand = best_over25.copy()
                    cand[o25_mkt_mask] = (
                        (1.0 - alpha) * best_over25[o25_mkt_mask]
                        + alpha * o25_mkt_vec[o25_mkt_mask]
                    )
                    cand_loss = float(log_loss(actual_over25, cand, labels=[0, 1]))
                    if cand_loss < final_o25_loss:
                        over25_market_alpha = float(alpha)
                        final_o25_loss = cand_loss
                        final_over25 = cand
                if pure_o25_loss - final_o25_loss < 0.0006:
                    over25_market_alpha = 0.0
                    final_o25_loss = pure_o25_loss
                    final_over25 = best_over25.copy()

        return {
            'n_train': int(train_mask.sum()),
            'n_validation': int(validation_mask.sum()),
            'n_poisson_covered': int(len(valid_positions)),
            'base_model': 'DixonColes_MLE' if dc_params is not None else 'Weighted_Poisson',
            'poisson_log_loss': float(base_loss),
            'ml_log_loss': float(ml_loss),
            'pure_ensemble_log_loss': float(best_loss),
            'pure_ensemble_accuracy': float(accuracy_score(actual_labels, np.argmax(best_probs, axis=1))),
            'ensemble_log_loss': float(final_loss),
            'ensemble_accuracy': float(accuracy_score(actual_labels, np.argmax(final_probs, axis=1))),
            'blend_alpha': float(best_alpha),
            'market_coverage': int(market_mask.sum()),
            'market_log_loss': float(market_loss) if market_loss is not None else None,
            'market_alpha': float(market_alpha),
            'poisson_score_log_loss': float(base_score_loss),
            'poisson_score_accuracy': float(base_score_accuracy),
            'goal_score_log_loss': float(goal_score_loss),
            'goal_score_accuracy': float(goal_score_accuracy),
            'goal_blend_alpha': float(goal_alpha),
            'base_over25_log_loss': float(base_o25_loss),
            'ml_over25_log_loss': float(ml_o25_loss) if ml_o25_loss is not None else None,
            'pure_over25_log_loss': float(pure_o25_loss),
            'final_over25_log_loss': float(final_o25_loss),
            'final_over25_accuracy': float(accuracy_score(actual_over25, (final_over25 >= 0.5).astype(int))),
            'over25_blend_alpha': float(over25_blend_alpha),
            'over25_market_alpha': float(over25_market_alpha),
        }

    def train(self, df, league_code, persist=True, validate=True):
        """Modeli kronolojik doğrulama ile kalibre eder, sonra tüm veriye fit eder."""
        X, y = self.prepare_data(df)
        le = LabelEncoder()
        le.fit(y)
        if set(le.classes_) != {'A', 'D', 'H'}:
            raise ValueError(f"Eğitim hedefinde üç sonuç sınıfı bulunmalı: {le.classes_}")

        validation_metrics = {
            'blend_alpha': 0.0,
            'market_alpha': 0.0,
            'goal_blend_alpha': 0.0,
            'over25_blend_alpha': 0.0,
            'over25_market_alpha': 0.0,
        }
        validation_method = "disabled"
        if validate:
            validation_mask, validation_method = self._validation_mask(df)
            validation_metrics = self._validate_blend(df, X, y, validation_mask, le)

        fill_values = X.median(numeric_only=True).fillna(0.0)
        X_filled = X.fillna(fill_values)
        model = self._new_model()
        model.fit(X_filled, le.transform(y))
        home_goal_model = self._new_goal_model()
        away_goal_model = self._new_goal_model()
        home_goal_model.fit(X_filled, df.loc[X.index, 'FTHG'].astype(float))
        away_goal_model.fit(X_filled, df.loc[X.index, 'FTAG'].astype(float))

        y_over25_all = (
            (df.loc[X.index, 'FTHG'].astype(int) + df.loc[X.index, 'FTAG'].astype(int)) >= 3
        ).astype(int)
        over25_model = None
        if len(np.unique(y_over25_all)) >= 2:
            over25_model = self._new_over25_model()
            over25_model.fit(X_filled, y_over25_all.to_numpy())

        metadata = {
            'schema_version': self.SCHEMA_VERSION,
            'trained_at_epoch': time.time(),
            'feature_names': list(X.columns),
            'fill_values': {key: float(value) for key, value in fill_values.items()},
            'data_fingerprint': self._data_fingerprint(df, list(X.columns)),
            'validation_method': validation_method,
            'validation': validation_metrics,
            'blend_alpha': float(validation_metrics.get('blend_alpha', 0.0)),
            'market_alpha': float(validation_metrics.get('market_alpha', 0.0)),
            'goal_blend_alpha': float(validation_metrics.get('goal_blend_alpha', 0.0)),
            'over25_blend_alpha': float(validation_metrics.get('over25_blend_alpha', 0.0)),
            'over25_market_alpha': float(validation_metrics.get('over25_market_alpha', 0.0)),
        }

        self.models[league_code] = model
        if over25_model is not None:
            self.over25_models[league_code] = over25_model
        self.home_goal_models[league_code] = home_goal_model
        self.away_goal_models[league_code] = away_goal_model
        self.label_encoders[league_code] = le
        self.metadata[league_code] = metadata

        if persist:
            if not self.model_dir:
                raise ValueError("Modeli kaydetmek için model_dir gerekli.")
            joblib.dump(model, os.path.join(self.model_dir, f"{league_code}_xgb.pkl"))
            joblib.dump(le, os.path.join(self.model_dir, f"{league_code}_le.pkl"))
            joblib.dump(home_goal_model, os.path.join(self.model_dir, f"{league_code}_home_goals_xgb.pkl"))
            joblib.dump(away_goal_model, os.path.join(self.model_dir, f"{league_code}_away_goals_xgb.pkl"))
            if over25_model is not None:
                joblib.dump(over25_model, os.path.join(self.model_dir, f"{league_code}_over25_xgb.pkl"))
            with open(os.path.join(self.model_dir, f"{league_code}_meta.json"), "w", encoding="utf-8") as handle:
                json.dump(metadata, handle, ensure_ascii=False, indent=2)

        try:
            self.train_score_model(df, league_code, persist=persist, validate=validate)
        except Exception as e:
            print(f"  [ML] Skor modeli eğitilemedi ({league_code}): {e}")

        return model

    def load(self, league_code):
        if not self.model_dir:
            return False

        model_path = os.path.join(self.model_dir, f"{league_code}_xgb.pkl")
        home_goal_path = os.path.join(self.model_dir, f"{league_code}_home_goals_xgb.pkl")
        away_goal_path = os.path.join(self.model_dir, f"{league_code}_away_goals_xgb.pkl")
        over25_path = os.path.join(self.model_dir, f"{league_code}_over25_xgb.pkl")
        le_path = os.path.join(self.model_dir, f"{league_code}_le.pkl")
        meta_path = os.path.join(self.model_dir, f"{league_code}_meta.json")
        if not all(os.path.exists(p) for p in (model_path, home_goal_path, away_goal_path, over25_path, le_path, meta_path)):
            return False

        try:
            with open(meta_path, encoding="utf-8") as handle:
                metadata = json.load(handle)
            if metadata.get('schema_version') != self.SCHEMA_VERSION:
                return False
            self.models[league_code] = joblib.load(model_path)
            self.home_goal_models[league_code] = joblib.load(home_goal_path)
            self.away_goal_models[league_code] = joblib.load(away_goal_path)
            self.over25_models[league_code] = joblib.load(over25_path)
            self.label_encoders[league_code] = joblib.load(le_path)
            self.metadata[league_code] = metadata
            return True
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            return False

    def _cache_is_stale(self, df, league_code, max_age_days=7):
        if not self.load(league_code):
            return True

        metadata = self.metadata[league_code]
        trained_at = float(metadata.get('trained_at_epoch', 0))
        if (time.time() - trained_at) / 86400 > max_age_days:
            return True

        X, _ = self.prepare_data(df)
        expected = self._data_fingerprint(df, list(X.columns))
        return metadata.get('data_fingerprint') != expected

    def train_or_load(self, df, league_code, max_age_days=7, verbose=True):
        if not self._cache_is_stale(df, league_code, max_age_days):
            if verbose:
                print(f"  [ML] {league_code} modeli doğrulanmış cache'den yüklendi.")
            self.load_score_model(league_code)
            return self.models[league_code]

        if verbose:
            print(f"  [ML] {league_code} saf futbol ensemble modeli kronolojik doğrulama ile eğitiliyor...")
        model = self.train(df, league_code, persist=True, validate=True)
        if verbose:
            validation = self.metadata[league_code]['validation']
            print(
                "  [ML] doğrulama: "
                f"saf-LL={validation.get('pure_ensemble_log_loss', float('nan')):.3f}, "
                f"1X2-ML=%{self.get_blend_alpha(league_code) * 100:.0f}, "
                f"2.5Üst-ML=%{self.get_over25_blend_alpha(league_code) * 100:.0f}, "
                f"gol-ML=%{self.get_goal_blend_alpha(league_code) * 100:.0f}, "
                f"borsa-tavan=%{self.get_market_alpha(league_code) * 100:.0f}/%{self.get_over25_market_alpha(league_code) * 100:.0f}"
            )
        return model

    def _prepare_prediction_frame(self, feature_rows, league_code):
        if league_code not in self.models:
            raise ValueError(f"Model yüklü değil: {league_code}")

        metadata = self.metadata.get(league_code, {})
        feature_names = metadata.get('feature_names', [])

        X_input = pd.DataFrame(feature_rows)
        X_input.columns = [self._sanitize_column(column) for column in X_input.columns]
        X_input = X_input.select_dtypes(include=[np.number])

        missing = [name for name in feature_names if name not in X_input.columns]
        if missing:
            preview = ", ".join(missing[:8])
            raise ValueError(f"Tahmin özellik şeması eksik ({len(missing)}): {preview}")

        X_input = X_input.reindex(columns=feature_names)
        X_input = X_input.replace([np.inf, -np.inf], np.nan)
        fill_values = pd.Series(metadata.get('fill_values', {}), dtype=float)
        X_input = X_input.fillna(fill_values).fillna(0.0)
        return X_input

    def predict_probs_batch(self, feature_rows, league_code):
        if league_code not in self.models:
            return []
        model = self.models[league_code]
        le = self.label_encoders[league_code]
        X_input = self._prepare_prediction_frame(feature_rows, league_code)
        ordered = self._ordered_probs(model.predict_proba(X_input), le.classes_)
        return [dict(zip(self.RESULT_KEYS, row)) for row in ordered]

    def predict_probs(self, features_dict, league_code):
        if league_code not in self.models:
            return None
        return self.predict_probs_batch([features_dict], league_code)[0]

    def predict_goal_expectations_batch(self, feature_rows, league_code):
        if league_code not in self.home_goal_models or league_code not in self.away_goal_models:
            return []
        X_input = self._prepare_prediction_frame(feature_rows, league_code)
        home = np.clip(self.home_goal_models[league_code].predict(X_input), 0.05, 6.0)
        away = np.clip(self.away_goal_models[league_code].predict(X_input), 0.05, 6.0)
        return [
            {'HomeXG': float(home_rate), 'AwayXG': float(away_rate)}
            for home_rate, away_rate in zip(home, away)
        ]

    def predict_goal_expectations(self, features_dict, league_code):
        rows = self.predict_goal_expectations_batch([features_dict], league_code)
        return rows[0] if rows else None

    def predict_over25_probs_batch(self, feature_rows, league_code):
        if league_code not in self.over25_models:
            return []
        model = self.over25_models[league_code]
        X_input = self._prepare_prediction_frame(feature_rows, league_code)
        raw = model.predict_proba(X_input)
        idx_pos1 = int(np.where(model.classes_ == 1)[0][0])
        return [float(val) for val in np.clip(raw[:, idx_pos1], 1e-6, 1.0 - 1e-6)]

    def predict_over25_prob(self, features_dict, league_code):
        rows = self.predict_over25_probs_batch([features_dict], league_code)
        return rows[0] if rows else None

    def get_blend_alpha(self, league_code):
        return float(self.metadata.get(league_code, {}).get('blend_alpha', 0.0))

    def get_market_alpha(self, league_code):
        return float(
            min(
                self.MAX_MARKET_ALPHA,
                self.metadata.get(league_code, {}).get('market_alpha', 0.0),
            )
        )

    def get_goal_blend_alpha(self, league_code):
        return float(self.metadata.get(league_code, {}).get('goal_blend_alpha', 0.0))

    def get_over25_blend_alpha(self, league_code):
        return float(self.metadata.get(league_code, {}).get('over25_blend_alpha', 0.0))

    def get_over25_market_alpha(self, league_code):
        return float(
            min(
                self.MAX_OVER25_MARKET_ALPHA,
                self.metadata.get(league_code, {}).get('over25_market_alpha', 0.0),
            )
        )

    @staticmethod
    def combine_over25_predictions(base_over25, ml_over25, alpha=0.0):
        base_p = float(np.clip(base_over25, 1e-6, 1.0 - 1e-6))
        if ml_over25 is None or alpha <= 0:
            return base_p
        alpha = float(np.clip(alpha, 0.0, 1.0))
        return float(np.clip((1.0 - alpha) * base_p + alpha * float(ml_over25), 1e-6, 1.0 - 1e-6))

    def combine_over25_with_market(self, model_over25, market_over25, alpha=0.0):
        mod_p = float(np.clip(model_over25, 1e-6, 1.0 - 1e-6))
        if market_over25 is None or alpha <= 0:
            return mod_p
        alpha = float(np.clip(alpha, 0.0, self.MAX_OVER25_MARKET_ALPHA))
        return float(np.clip((1.0 - alpha) * mod_p + alpha * float(market_over25), 1e-6, 1.0 - 1e-6))

    @staticmethod
    def blend_goal_expectations(poisson_probs, goal_predictions, alpha=0.0):
        if goal_predictions is None or alpha <= 0:
            return float(poisson_probs['HomeXG']), float(poisson_probs['AwayXG'])
        alpha = float(np.clip(alpha, 0.0, 1.0))
        return (
            (1.0 - alpha) * float(poisson_probs['HomeXG']) + alpha * float(goal_predictions['HomeXG']),
            (1.0 - alpha) * float(poisson_probs['AwayXG']) + alpha * float(goal_predictions['AwayXG']),
        )

    # ── SIZINTISIZ DOĞRU SKOR MODELİ ─────────────────────────────────────

    @staticmethod
    def _score_class(home_goals, away_goals):
        key = f"{int(home_goals)}-{int(away_goals)}"
        return key if key in EnsembleScoreClassifier.SCORE_CLASSES else 'Other'

    def prepare_score_data(self, df):
        X, _ = self.prepare_data(df)
        y = df.loc[X.index].apply(
            lambda r: self._score_class(r.get('FTHG', 0), r.get('FTAG', 0)),
            axis=1,
        )
        return X, y

    def _new_score_model(self):
        return EnsembleScoreClassifier(random_state=42, n_jobs=4)

    def train_score_model(self, df, league_code, persist=True, validate=True):
        X, y = self.prepare_score_data(df)
        le = LabelEncoder()
        le.fit(y)
        if len(le.classes_) < 2:
            raise ValueError(f"Skor sınıfı yetersiz: {le.classes_}")

        validation_metrics = {'score_alpha': 0.0}
        validation_method = "disabled"
        if validate:
            validation_mask, validation_method = self._validation_mask(df)
            train_idx = np.flatnonzero(~validation_mask)
            val_idx = np.flatnonzero(validation_mask)

            X_train = X.iloc[train_idx].copy()
            X_val = X.iloc[val_idx].copy()
            y_train = y.iloc[train_idx]

            # Yalnızca eğitim setinde bulunan sınıflarla güvenli doğrulama
            le_val = LabelEncoder()
            le_val.fit(y_train)

            fill_values_val = X_train.median(numeric_only=True).fillna(0.0)
            X_train = X_train.fillna(fill_values_val)
            X_val = X_val.fillna(fill_values_val)

            val_model = self._new_score_model()
            val_model.fit(X_train, le_val.transform(y_train))
            val_probs_arr = val_model.predict_proba(X_val)
            ml_score_dicts = [dict(zip(le_val.classes_, row)) for row in val_probs_arr]

            # Veri sızıntısı olmadan YALNIZCA raw_train üzerinde tek sefer taban model fit et
            raw_train = df.iloc[train_idx]
            raw_val = df.iloc[val_idx]
            football, dc_params, stats, home_avg, away_avg = self._fit_base_football_model(raw_train)

            base_matrices = []
            actual_scores = []
            valid_ml_dicts = []
            for pos, (_, match) in enumerate(raw_val.iterrows()):
                probs = self._predict_base_match(football, match, dc_params, stats, home_avg, away_avg)
                if probs is None:
                    continue
                base_matrices.append(probs['ProbMatrix'])
                actual_scores.append((int(match['FTHG']), int(match['FTAG'])))
                valid_ml_dicts.append(ml_score_dicts[pos])

            def eval_matrix_nll(alpha_val):
                losses = []
                for mat, (hg, ag), ml_d in zip(base_matrices, actual_scores, valid_ml_dicts):
                    b_mat = self.blend_score_matrix(mat, ml_d, alpha=alpha_val) if alpha_val > 0 else mat
                    p = b_mat[hg, ag] if hg < b_mat.shape[0] and ag < b_mat.shape[1] else 1e-12
                    losses.append(-np.log(max(float(p), 1e-12)))
                return float(np.mean(losses)) if losses else float('inf')

            base_matrix_loss = eval_matrix_nll(0.0)
            best_score_alpha = 0.0
            best_matrix_loss = base_matrix_loss
            for cand_alpha in (0.05, 0.10, 0.15, 0.20, 0.25):
                cand_loss = eval_matrix_nll(cand_alpha)
                if cand_loss < best_matrix_loss:
                    best_matrix_loss = cand_loss
                    best_score_alpha = cand_alpha

            # Ölçülebilir gerçek iyileşme yoksa skor ML harmanını açma
            if base_matrix_loss - best_matrix_loss < 0.002:
                best_score_alpha = 0.0
                best_matrix_loss = base_matrix_loss

            validation_metrics = {
                'score_alpha': float(best_score_alpha),
                'blended_matrix_loss': float(best_matrix_loss),
                'base_matrix_loss': float(base_matrix_loss),
            }

        fill_values = X.median(numeric_only=True).fillna(0.0)
        X_filled = X.fillna(fill_values)
        model = self._new_score_model()
        model.fit(X_filled, le.transform(y))

        metadata = {
            'schema_version': self.SCHEMA_VERSION,
            'trained_at_epoch': time.time(),
            'feature_names': list(X.columns),
            'fill_values': {key: float(value) for key, value in fill_values.items()},
            'data_fingerprint': self._data_fingerprint(df, list(X.columns)),
            'validation_method': validation_method,
            'validation': validation_metrics,
            'score_alpha': float(validation_metrics.get('score_alpha', 0.0)),
            'score_classes': list(le.classes_),
        }

        self.score_models[league_code] = model
        self.score_label_encoders[league_code] = le
        self.score_metadata[league_code] = metadata

        if persist:
            if not self.model_dir:
                raise ValueError("Modeli kaydetmek için model_dir gerekli.")
            joblib.dump(model, os.path.join(self.model_dir, f"{league_code}_score.pkl"))
            joblib.dump(le, os.path.join(self.model_dir, f"{league_code}_score_le.pkl"))
            with open(os.path.join(self.model_dir, f"{league_code}_score_meta.json"), "w", encoding="utf-8") as f:
                json.dump(metadata, f, ensure_ascii=False, indent=2)

        return model

    def load_score_model(self, league_code):
        if not self.model_dir:
            return False
        model_path = os.path.join(self.model_dir, f"{league_code}_score.pkl")
        le_path = os.path.join(self.model_dir, f"{league_code}_score_le.pkl")
        meta_path = os.path.join(self.model_dir, f"{league_code}_score_meta.json")
        if not all(os.path.exists(p) for p in (model_path, le_path, meta_path)):
            return False
        try:
            with open(meta_path, encoding="utf-8") as f:
                metadata = json.load(f)
            if metadata.get('schema_version') != self.SCHEMA_VERSION:
                return False
            self.score_models[league_code] = joblib.load(model_path)
            self.score_label_encoders[league_code] = joblib.load(le_path)
            self.score_metadata[league_code] = metadata
            return True
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            return False

    def predict_score_probs_batch(self, feature_rows, league_code):
        if league_code not in self.score_models:
            return []
        model = self.score_models[league_code]
        le = self.score_label_encoders[league_code]
        metadata = self.score_metadata.get(league_code, {})
        feature_names = metadata.get('feature_names', [])

        X_input = pd.DataFrame(feature_rows)
        X_input.columns = [self._sanitize_column(column) for column in X_input.columns]
        X_input = X_input.select_dtypes(include=[np.number])
        if any(name not in X_input.columns for name in feature_names):
            return []
        X_input = X_input.reindex(columns=feature_names)
        X_input = X_input.replace([np.inf, -np.inf], np.nan)
        fill_values = pd.Series(metadata.get('fill_values', {}), dtype=float)
        X_input = X_input.fillna(fill_values).fillna(0.0)

        probs = model.predict_proba(X_input)
        return [dict(zip(le.classes_, row)) for row in probs]

    def predict_score_probs(self, features_dict, league_code):
        rows = self.predict_score_probs_batch([features_dict], league_code)
        return rows[0] if rows else None

    def get_score_blend_alpha(self, league_code):
        return float(self.score_metadata.get(league_code, {}).get('score_alpha', 0.0))

    @staticmethod
    def blend_score_matrix(poisson_matrix, ml_score_probs, alpha=0.0):
        """
        Skor matrisini ML doğru-skor olasılıklarıyla harmanlar.
        'Other' sınıfı olasılığı YALNIZCA h >= 4 veya a >= 4 olan hücrelere
        Poisson oranlarını koruyarak dağıtılır; 0-0..3-3 hücrelerini kirletmez.
        """
        if ml_score_probs is None or alpha <= 0:
            return poisson_matrix
        alpha = float(np.clip(alpha, 0.0, 1.0))
        max_h, max_a = poisson_matrix.shape
        blended = poisson_matrix.copy().astype(float)

        covered_mask = np.zeros((max_h, max_a), dtype=bool)
        for h in range(min(4, max_h)):
            for a in range(min(4, max_a)):
                covered_mask[h, a] = True
                ml_p = float(ml_score_probs.get(f"{h}-{a}", 0.0))
                blended[h, a] = (1.0 - alpha) * poisson_matrix[h, a] + alpha * ml_p

        other_mask = ~covered_mask
        if np.any(other_mask):
            ml_other = float(ml_score_probs.get('Other', 0.0))
            base_other_sum = float(poisson_matrix[other_mask].sum())
            target_other_sum = (1.0 - alpha) * base_other_sum + alpha * ml_other
            if base_other_sum > 1e-12:
                blended[other_mask] = poisson_matrix[other_mask] * (target_other_sum / base_other_sum)
            else:
                blended[other_mask] = target_other_sum / float(other_mask.sum())

        total = float(blended.sum())
        if total > 0:
            blended /= total
        return blended

    def combine_predictions(self, poisson_probs, ml_probs, alpha=0.0):
        if ml_probs is None or alpha <= 0:
            return {key: float(poisson_probs[key]) for key in self.RESULT_KEYS}

        alpha = float(np.clip(alpha, 0.0, 1.0))
        combined = {
            key: (1.0 - alpha) * float(poisson_probs[key]) + alpha * float(ml_probs[key])
            for key in self.RESULT_KEYS
        }
        total = sum(combined.values())
        if not np.isfinite(total) or total <= 0:
            raise ValueError("Birleştirilmiş olasılıklar geçersiz.")
        return {key: value / total for key, value in combined.items()}

    def combine_with_market(self, model_probs, market_probs, alpha=0.0):
        if market_probs is None or alpha <= 0:
            return {key: float(model_probs[key]) for key in self.RESULT_KEYS}
        alpha = float(np.clip(alpha, 0.0, self.MAX_MARKET_ALPHA))
        combined = {
            key: (1.0 - alpha) * float(model_probs[key]) + alpha * float(market_probs[key])
            for key in self.RESULT_KEYS
        }
        total = sum(combined.values())
        return {key: value / total for key, value in combined.items()}

    @staticmethod
    def kelly_criterion(prob_win, odds_decimal, fraction=0.5):
        """Gerçek piyasa oranı için %5 üst tavanlı kesirli Kelly payını hesaplar."""
        if not 0 <= prob_win <= 1 or odds_decimal <= 1:
            return 0.0
        b = odds_decimal - 1.0
        q = 1.0 - prob_win
        kelly = (b * prob_win - q) / b
        return min(max(0.0, kelly * fraction), 0.05)
