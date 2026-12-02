"""
prediction_service.py - Futbol AI Tek Merkezli Tahmin, Kalibrasyon ve +EV Tarama Motoru
=======================================================================================
Tüm olasılık, Dixon-Coles MLE, Saf Futbol ML Ensemble, Shin marj arındırması,
DataMB taktik düzeltmesi, tutarlı skor/İY-MS matrisi, Kelly ve +EV fikstür taraması
bu modülde tek kaynak (Single Source of Truth) olarak yürütülür.
"""

import difflib
import os

import numpy as np
import pandas as pd

from data_loader import DataLoader
from datamb_loader import DataMBTacticalLoader
from feature_engineering import UltimateFeatureEngineering as FeatureEngineer
from ml_models import HybridEnsembleModel
from models import FootballModels
from risk_analysis import MonteCarloSimulation

LEAGUES = {
    "B1":  {"name": "Belgian Pro League",    "country": "Belçika"},
    "D1":  {"name": "Bundesliga",            "country": "Almanya"},
    "D2":  {"name": "2. Bundesliga",         "country": "Almanya"},
    "E0":  {"name": "Premier League",        "country": "İngiltere"},
    "E1":  {"name": "Championship",          "country": "İngiltere"},
    "E2":  {"name": "League One",            "country": "İngiltere"},
    "E3":  {"name": "League Two",            "country": "İngiltere"},
    "EC":  {"name": "National League",       "country": "İngiltere"},
    "F1":  {"name": "Ligue 1",               "country": "Fransa"},
    "F2":  {"name": "Ligue 2",               "country": "Fransa"},
    "G1":  {"name": "Super League Greece",   "country": "Yunanistan"},
    "I1":  {"name": "Serie A",               "country": "İtalya"},
    "I2":  {"name": "Serie B",               "country": "İtalya"},
    "N1":  {"name": "Eredivisie",            "country": "Hollanda"},
    "P1":  {"name": "Primeira Liga",         "country": "Portekiz"},
    "SC0": {"name": "Scottish Premiership",  "country": "İskoçya"},
    "SC1": {"name": "Scottish Championship", "country": "İskoçya"},
    "SC2": {"name": "Scottish League One",   "country": "İskoçya"},
    "SC3": {"name": "Scottish League Two",   "country": "İskoçya"},
    "SP1": {"name": "La Liga",               "country": "İspanya"},
    "SP2": {"name": "Segunda Division",      "country": "İspanya"},
    "T1":  {"name": "Süper Lig",             "country": "Türkiye"},
}


class PredictionService:
    """
    Lig verilerini, Dixon-Coles MLE parametrelerini, durum önbellekli (stateful)
    özellik motorunu ve saf futbol ML topluluğunu bellekte tutan yüksek performanslı servis.
    """

    def __init__(self, n_seasons: int = 7, data_dir: str = "."):
        self.data_dir = data_dir
        self.loader = DataLoader(data_dir=data_dir, n_seasons=n_seasons)
        self.models = FootballModels()
        self.mc_sim = MonteCarloSimulation(num_simulations=10000)
        self.ml_model = HybridEnsembleModel(model_dir=os.path.join(data_dir, "models_cache"))
        self.tactical_engine = DataMBTacticalLoader()
        self._league_cache: dict[str, dict] = {}
        self.last_scan_stats: dict = {"scanned_matches": 0, "filtered_traps": 0}

    def invalidate_cache(self, league_code: str | None = None):
        if league_code:
            self._league_cache.pop(league_code, None)
        else:
            self._league_cache.clear()

    def get_leagues(self) -> dict:
        return LEAGUES

    def get_league_context(self, league_code: str, verbose: bool = False) -> dict | None:
        if league_code in self._league_cache:
            return self._league_cache[league_code]

        df = self.loader.load_league_data(league_code)
        if df.empty:
            return None

        if verbose:
            print(f"  [{league_code}] {len(df)} tamamlanmış maç yüklendi.")

        aux_df = self.loader.load_related_division_data(league_code)
        fe = FeatureEngineer(df, auxiliary_df=aux_df)
        cache_path = os.path.join(self.data_dir, "models_cache", f"{league_code}_features_v10.pkl")
        features_df, state = fe.create_features(df, cache_path=cache_path)

        stats, home_avg, away_avg = self.models.get_attack_defense_rates(df)
        if not stats:
            return None

        dc_params = None
        try:
            if verbose:
                print("  [Dixon-Coles] Zaman ağırlıklı MLE optimize ediliyor...")
            dc_params = self.models.fit_dixon_coles_mle(df, xi=0.003, fit_rho=True)
            if dc_params.get("success", False) and verbose:
                print(
                    f"  [Dixon-Coles] Fit başarılı (ρ = {dc_params['rho']:+.3f}, "
                    f"Ev Avantajı = {dc_params['home_adv']:+.3f})"
                )
        except Exception as e:
            if verbose:
                print(f"  [Dixon-Coles] Fit uyarısı: {e}")
            dc_params = None

        ml_ready = False
        try:
            self.ml_model.train_or_load(features_df, league_code, max_age_days=7, verbose=verbose)
            ml_ready = league_code in self.ml_model.models
        except Exception as e:
            if verbose:
                print(f"  [ML] Model eğitimi başarısız: {e}")
            ml_ready = False

        latest_teams = self.loader.get_latest_season_teams(df)
        sorted_teams = sorted([t for t in latest_teams if t in stats])

        ctx = {
            "df": df,
            "fe": fe,
            "state": state,
            "stats": stats,
            "home_avg": home_avg,
            "away_avg": away_avg,
            "dc_params": dc_params,
            "ml_ready": ml_ready,
            "teams": sorted_teams,
        }
        self._league_cache[league_code] = ctx
        return ctx

    def get_teams(self, league_code: str, verbose: bool = False) -> list[str]:
        ctx = self.get_league_context(league_code, verbose=verbose)
        return ctx["teams"] if ctx else []

    @staticmethod
    def resolve_team_name(raw_name: str, valid_teams: list[str]) -> str | None:
        if not raw_name or not valid_teams:
            return None
        if raw_name in valid_teams:
            return raw_name
        low = (
            raw_name.strip()
            .lower()
            .replace("ş", "s")
            .replace("ğ", "g")
            .replace("ü", "u")
            .replace("ö", "o")
            .replace("ç", "c")
            .replace("ı", "i")
        )
        alias_map = {
            "basaksehir": "Buyuksehyr",
            "istanbul basaksehir": "Buyuksehyr",
            "buyuksehir": "Buyuksehyr",
            "goztepe": "Goztep",
            "eyup": "Eyupspor",
            "leipzig": "RB Leipzig",
            "nec": "Nijmegen",
        }
        if low in alias_map and alias_map[low] in valid_teams:
            return alias_map[low]
        for t in valid_teams:
            if t.lower() == low or low in t.lower():
                return t
        matches = difflib.get_close_matches(raw_name, valid_teams, n=1, cutoff=0.72)
        return matches[0] if matches else None

    def get_upcoming_league_fixtures(self, league_code: str, only_future: bool = True) -> list[dict]:
        """
        İlgili lig için yaklaşan fikstürleri ve oranlarını döndürür.
        Önce saat filtresini uygular; gelecekte maçı olmayan ligler için
        gereksiz Excel/ML yüklemesi yapmaz (anında [] döner).
        """
        from datetime import datetime, timezone

        raw_fx = self.loader.load_upcoming_fixtures(league_code=league_code)
        if raw_fx.empty:
            return []

        now_utc = pd.Timestamp(datetime.now(timezone.utc))
        local_tz = datetime.now().astimezone().tzinfo

        candidate_rows = []
        for _, row in raw_fx.iterrows():
            dt_val = pd.to_datetime(row.get("Date"), errors="coerce")
            raw_time = str(row.get("Time", "")).strip() if pd.notna(row.get("Time")) else ""
            date_str = dt_val.strftime("%Y-%m-%d") if pd.notna(dt_val) else ""
            time_str = raw_time

            if pd.notna(dt_val):
                hm = raw_time if ":" in raw_time else "23:59"
                kickoff_utc = pd.to_datetime(f"{date_str} {hm}", errors="coerce")
                if pd.notna(kickoff_utc):
                    kickoff_utc = kickoff_utc.tz_localize("UTC")
                    if only_future and kickoff_utc < (now_utc - pd.Timedelta(minutes=15)):
                        continue
                    if ":" in raw_time and local_tz is not None:
                        kickoff_local = kickoff_utc.tz_convert(local_tz)
                        date_str = kickoff_local.strftime("%Y-%m-%d")
                        time_str = kickoff_local.strftime("%H:%M")

            candidate_rows.append((row, date_str, time_str))

        # Oynanmamış maç yoksa modeli hiç yükleme / eğitme!
        if not candidate_rows:
            return []

        teams = self.get_teams(league_code, verbose=False)
        if not teams:
            return []

        fixtures = []
        for row, date_str, time_str in candidate_rows:
            h_team = self.resolve_team_name(str(row.get("HomeTeam", "")), teams)
            a_team = self.resolve_team_name(str(row.get("AwayTeam", "")), teams)
            if not h_team or not a_team or h_team == a_team:
                continue

            d_1x2 = HybridEnsembleModel.sharp_1x2_details_from_row(row)
            d_ou25 = HybridEnsembleModel.sharp_over25_details_from_row(row)

            fixtures.append({
                "league_code": league_code,
                "date": date_str,
                "time": time_str,
                "home_team": h_team,
                "away_team": a_team,
                "market_odds": d_1x2["playable_odds"],
                "sharp_odds": d_1x2["sharp_odds"],
                "sharp_source": d_1x2["sharp_source"],
                "bfe_odds": d_1x2["bfe_odds"],
                "max_odds": d_1x2["max_odds"],
                "ou25_odds": d_ou25["playable_ou25_odds"],
                "sharp_ou25_odds": d_ou25["sharp_ou25_odds"],
                "sharp_ou25_source": d_ou25["sharp_ou25_source"],
                "bfe_ou25_odds": d_ou25["bfe_ou25_odds"],
                "max_ou25_odds": d_ou25["max_ou25_odds"],
            })
        return fixtures

    def predict_match(
        self,
        league_code: str,
        home_team: str,
        away_team: str,
        market_odds: tuple[float, float, float] | None = None,
        match_date=None,
        verbose: bool = False,
        sharp_odds: tuple[float, float, float] | None = None,
        sharp_source: str | None = None,
        bfe_odds: tuple[float, float, float] | None = None,
        ou25_odds: tuple[float, float] | None = None,
        sharp_ou25_odds: tuple[float, float] | None = None,
        sharp_ou25_source: str | None = None,
        bfe_ou25_odds: tuple[float, float] | None = None,
    ) -> dict:
        ctx = self.get_league_context(league_code, verbose=verbose)
        if not ctx:
            raise ValueError(f"Lig verisi bulunamadı: {league_code}")

        t1, t2 = home_team, away_team
        league_info = LEAGUES.get(league_code, {"name": league_code, "country": ""})
        dc_params = ctx["dc_params"]
        dc_ok = bool(dc_params and dc_params.get("success", False))
        dc_rho = float(dc_params["rho"]) if dc_ok else -0.08

        # 1. Taban Dixon-Coles MLE / Ağırlıklı Poisson olasılıkları
        base_probs = (
            self.models.calculate_match_probabilities_dc(t1, t2, dc_params)
            if dc_ok
            else None
        )
        if base_probs is None:
            base_probs = self.models.calculate_match_probabilities(
                t1, t2, ctx["stats"], ctx["home_avg"], ctx["away_avg"]
            )
        if base_probs is None:
            raise ValueError(f"Maç hesaplanamadı: {t1} vs {t2}")

        # 2. Lig Korumalı DataMB Taktiksel xG İnce Ayarı (yalnızca desteklenen 7 büyük ligde)
        tactical_impact = self.tactical_engine.calculate_match_tactical_impact(
            t1, t2, league_code=league_code
        )
        tactical_base_probs = base_probs
        if tactical_impact:
            h_tac = float(tactical_impact.get("home_tactical_multiplier", 1.0))
            a_tac = float(tactical_impact.get("away_tactical_multiplier", 1.0))
            adj_h_xg = max(0.15, base_probs["HomeXG"] * h_tac)
            adj_a_xg = max(0.15, base_probs["AwayXG"] * a_tac)
            tactical_base_probs = self.models.probabilities_from_expected_goals(
                adj_h_xg, adj_a_xg, rho=dc_rho, use_bivariate=False
            )

        # 3. %100 Saf Futbol Özellikleri ve ML Tahmini (Sahte oran sapması sıfır!)
        match_features = ctx["fe"].get_current_features_for_match(
            t1, t2, match_date=match_date
        )
        ml_probs = None
        goal_prediction = None
        ml_over25_prob = None
        if ctx["ml_ready"]:
            try:
                ml_probs = self.ml_model.predict_probs(match_features, league_code)
                goal_prediction = self.ml_model.predict_goal_expectations(match_features, league_code)
                ml_over25_prob = self.ml_model.predict_over25_prob(match_features, league_code)
            except Exception:
                ml_probs = None
                goal_prediction = None
                ml_over25_prob = None

        blend_alpha = self.ml_model.get_blend_alpha(league_code) if ctx["ml_ready"] else 0.0
        market_alpha = self.ml_model.get_market_alpha(league_code) if ctx["ml_ready"] else 0.0
        goal_blend_alpha = self.ml_model.get_goal_blend_alpha(league_code) if ctx["ml_ready"] else 0.0
        score_blend_alpha = self.ml_model.get_score_blend_alpha(league_code) if ctx["ml_ready"] else 0.0
        over25_blend_alpha = self.ml_model.get_over25_blend_alpha(league_code) if ctx["ml_ready"] else 0.0
        over25_market_alpha = self.ml_model.get_over25_market_alpha(league_code) if ctx["ml_ready"] else 0.0

        # 4. Saf Hibrit Olasılıklar (Oransız / Piyasa Bağımsız Gerçek Model Görüşü)
        pure_probs = self.ml_model.combine_predictions(
            tactical_base_probs, ml_probs, alpha=blend_alpha
        )

        # 5. Betfair Borsası (BFE) Öncelikli Shin Piyasa Olasılığı ve Tavanlı Harmanlama
        ref_1x2_odds = sharp_odds or market_odds
        ref_1x2_source = sharp_source or ("B365/Manuel" if market_odds else None)
        market_probs = (
            HybridEnsembleModel.market_probabilities_from_odds(
                ref_1x2_odds[0], ref_1x2_odds[1], ref_1x2_odds[2]
            )
            if ref_1x2_odds
            else None
        )
        book_1x2_probs = (
            HybridEnsembleModel.market_probabilities_from_odds(
                market_odds[0], market_odds[1], market_odds[2]
            )
            if market_odds
            else None
        )
        bfe_1x2_probs = (
            HybridEnsembleModel.market_probabilities_from_odds(
                bfe_odds[0], bfe_odds[1], bfe_odds[2]
            )
            if bfe_odds
            else None
        )
        final_probs = self.ml_model.combine_with_market(
            pure_probs, market_probs, alpha=market_alpha
        )

        # 6. Tutarlı Gol Beklentisi (xG), Kalibreli 2.5 Alt/Üst ML ve Skor Matrisi
        home_xg, away_xg = self.ml_model.blend_goal_expectations(
            tactical_base_probs, goal_prediction, alpha=goal_blend_alpha
        )
        home_xg = max(0.15, round(home_xg, 3))
        away_xg = max(0.15, round(away_xg, 3))

        goal_distribution = self.models.probabilities_from_expected_goals(
            home_xg, away_xg, rho=dc_rho, use_bivariate=False
        )
        raw_matrix = goal_distribution["ProbMatrix"]

        if ctx["ml_ready"] and score_blend_alpha > 0:
            ml_score_probs = self.ml_model.predict_score_probs(match_features, league_code)
            if ml_score_probs:
                raw_matrix = self.ml_model.blend_score_matrix(
                    raw_matrix, ml_score_probs, alpha=score_blend_alpha
                )

        # Önce saf 1X2 marjinalinde taban 2.5 Üst olasılığını çıkar, sonra 2.5 Alt/Üst ML + Borsa ile kalibre et
        pure_base_matrix = self.models.adjust_matrix_to_probs(raw_matrix, pure_probs)
        indices = np.indices(pure_base_matrix.shape)
        total_goals = indices[0] + indices[1]
        base_over25_prob = float(pure_base_matrix[total_goals >= 3].sum())

        pure_over25_prob = self.ml_model.combine_over25_predictions(
            base_over25_prob, ml_over25_prob, alpha=over25_blend_alpha
        )

        ref_ou25_odds = sharp_ou25_odds or ou25_odds
        ref_ou25_source = sharp_ou25_source or ("B365/Manuel" if ou25_odds else None)
        market_over25_prob = (
            HybridEnsembleModel.over25_market_probability_from_odds(ref_ou25_odds[0], ref_ou25_odds[1])
            if ref_ou25_odds
            else None
        )
        book_over25_prob = (
            HybridEnsembleModel.over25_market_probability_from_odds(ou25_odds[0], ou25_odds[1])
            if ou25_odds
            else None
        )
        bfe_over25_prob = (
            HybridEnsembleModel.over25_market_probability_from_odds(bfe_ou25_odds[0], bfe_ou25_odds[1])
            if bfe_ou25_odds
            else None
        )
        calibrated_over25_prob = self.ml_model.combine_over25_with_market(
            pure_over25_prob, market_over25_prob, alpha=over25_market_alpha
        )

        # Sinkhorn IPF raking: Skor matrisi hem 1X2 hem de kalibreli 2.5 Alt/Üst ile %100 tutarlı!
        prob_matrix = self.models.adjust_matrix_to_probs(
            raw_matrix, final_probs, target_over25=calibrated_over25_prob
        )
        ht_matrix = goal_distribution["HTMatrix"]
        ht_ft_probs = self.models.adjust_ht_ft_to_probs(
            goal_distribution["HT_FT_Probs"], final_probs
        )

        # 7. En Olası Skorlar & Yan Pazarlar
        flat = prob_matrix.ravel()
        top12_idx = np.argsort(flat)[-12:][::-1]
        cols = prob_matrix.shape[1]
        top_scores = [
            (int(idx // cols), int(idx % cols), float(flat[idx]))
            for idx in top12_idx
        ]

        over15_prob = float(prob_matrix[total_goals >= 2].sum())
        over25_prob = float(prob_matrix[total_goals >= 3].sum())
        over35_prob = float(prob_matrix[total_goals >= 4].sum())
        btts_prob = float(prob_matrix[(indices[0] >= 1) & (indices[1] >= 1)].sum())
        btts_and_over25_prob = float(
            prob_matrix[(indices[0] >= 1) & (indices[1] >= 1) & (total_goals >= 3)].sum()
        )
        ms1_and_over25_prob = float(prob_matrix[(indices[0] > indices[1]) & (total_goals >= 3)].sum())
        ms2_and_over25_prob = float(prob_matrix[(indices[0] < indices[1]) & (total_goals >= 3)].sum())

        ht_results = {
            "1": float(np.sum(np.tril(ht_matrix, -1))),
            "X": float(np.sum(np.diag(ht_matrix))),
            "2": float(np.sum(np.triu(ht_matrix, 1))),
        }
        ht_idx = np.unravel_index(np.argmax(ht_matrix), ht_matrix.shape)
        ht_home, ht_away = int(ht_idx[0]), int(ht_idx[1])

        fair_odds = (
            1.0 / max(final_probs["HomeWin"], 1e-9),
            1.0 / max(final_probs["Draw"], 1e-9),
            1.0 / max(final_probs["AwayWin"], 1e-9),
        )
        pure_fair_odds = (
            1.0 / max(pure_probs["HomeWin"], 1e-9),
            1.0 / max(pure_probs["Draw"], 1e-9),
            1.0 / max(pure_probs["AwayWin"], 1e-9),
        )
        ou25_fair_odds = (
            1.0 / max(over25_prob, 1e-9),
            1.0 / max(1.0 - over25_prob, 1e-9),
        )

        # 8. Value Bet (+EV), Betfair Şüpheli Oran Denetimi, Yarım Kelly & Monte Carlo
        kelly_values = None
        ev_edges = None
        pure_ev_edges = None
        signals_1x2 = None
        risk = None
        best_kelly = None
        suspicious_warnings: list[str] = []

        if market_odds:
            probs_tuple = (final_probs["HomeWin"], final_probs["Draw"], final_probs["AwayWin"])
            pure_tuple = (pure_probs["HomeWin"], pure_probs["Draw"], pure_probs["AwayWin"])
            sharp_tuple = (
                (market_probs["HomeWin"], market_probs["Draw"], market_probs["AwayWin"])
                if market_probs
                else (None, None, None)
            )
            bfe_tuple = (
                (bfe_1x2_probs["HomeWin"], bfe_1x2_probs["Draw"], bfe_1x2_probs["AwayWin"])
                if bfe_1x2_probs
                else (None, None, None)
            )
            book_tuple = (
                (book_1x2_probs["HomeWin"], book_1x2_probs["Draw"], book_1x2_probs["AwayWin"])
                if book_1x2_probs
                else (None, None, None)
            )
            labels = ("Ev Sahibi (1)", "Beraberlik (X)", "Deplasman (2)")
            signals_1x2 = tuple(
                self.models.assess_market_signal(
                    pure_prob=pure_tuple[i],
                    final_prob=probs_tuple[i],
                    playable_odd=market_odds[i],
                    sharp_prob=sharp_tuple[i],
                    bfe_prob=bfe_tuple[i],
                    book_prob=book_tuple[i],
                    market_type="1X2",
                )
                for i in range(3)
            )
            ev_edges = tuple(sig["ev"] for sig in signals_1x2)
            pure_ev_edges = tuple(sig["pure_ev"] for sig in signals_1x2)
            kelly_values = tuple(
                0.0 if signals_1x2[i]["is_suspicious_trap"] else HybridEnsembleModel.kelly_criterion(probs_tuple[i], market_odds[i])
                for i in range(3)
            )
            for i in range(3):
                if signals_1x2[i]["is_suspicious_trap"] and signals_1x2[i]["ev"] >= 0.025:
                    suspicious_warnings.append(f"[{labels[i]}] {signals_1x2[i]['trap_reason']}")

            risk = self.mc_sim.simulate_betting_strategy(
                final_probs["HomeWin"],
                final_probs["Draw"],
                final_probs["AwayWin"],
                odds_home=market_odds[0],
                odds_draw=market_odds[1],
                odds_away=market_odds[2],
                bankroll=1000.0,
                stake=10.0,
                n_bets=100,
                only_value_bets=True,
            )
            candidates = [
                (kelly_values[i], labels[i], kelly_values[i] * 1000.0, market_odds[i], ev_edges[i], pure_ev_edges[i])
                for i in range(3)
            ]
            best_kelly = max(candidates, key=lambda item: item[4])

        ou25_ev_edges = None
        ou25_pure_ev_edges = None
        ou25_kelly_values = None
        signals_ou25 = None
        if ou25_odds:
            ou_final_tuple = (over25_prob, 1.0 - over25_prob)
            ou_pure_tuple = (pure_over25_prob, 1.0 - pure_over25_prob)
            ou_sharp_tuple = (
                (market_over25_prob, 1.0 - market_over25_prob)
                if market_over25_prob is not None
                else (None, None)
            )
            ou_bfe_tuple = (
                (bfe_over25_prob, 1.0 - bfe_over25_prob)
                if bfe_over25_prob is not None
                else (None, None)
            )
            ou_book_tuple = (
                (book_over25_prob, 1.0 - book_over25_prob)
                if book_over25_prob is not None
                else (None, None)
            )
            ou_labels = ("2.5 Üst", "2.5 Alt")
            signals_ou25 = tuple(
                self.models.assess_market_signal(
                    pure_prob=ou_pure_tuple[i],
                    final_prob=ou_final_tuple[i],
                    playable_odd=ou25_odds[i],
                    sharp_prob=ou_sharp_tuple[i],
                    bfe_prob=ou_bfe_tuple[i],
                    book_prob=ou_book_tuple[i],
                    market_type="OU25",
                )
                for i in range(2)
            )
            ou25_ev_edges = tuple(sig["ev"] for sig in signals_ou25)
            ou25_pure_ev_edges = tuple(sig["pure_ev"] for sig in signals_ou25)
            ou25_kelly_values = tuple(
                0.0 if signals_ou25[i]["is_suspicious_trap"] else HybridEnsembleModel.kelly_criterion(ou_final_tuple[i], ou25_odds[i])
                for i in range(2)
            )
            for i in range(2):
                if signals_ou25[i]["is_suspicious_trap"] and signals_ou25[i]["ev"] >= 0.025:
                    suspicious_warnings.append(f"[{ou_labels[i]}] {signals_ou25[i]['trap_reason']}")

        six_market_decisions = self.build_six_market_decisions(
            final_probs=final_probs,
            over15_prob=over15_prob,
            over25_prob=over25_prob,
            btts_prob=btts_prob,
            btts_and_over25_prob=btts_and_over25_prob,
            ms1_and_over25_prob=ms1_and_over25_prob,
            ms2_and_over25_prob=ms2_and_over25_prob,
            market_odds=market_odds,
            signals_1x2=signals_1x2,
            ou25_odds=ou25_odds,
            signals_ou25=signals_ou25,
        )

        commentary = self.generate_match_commentary(
            home_team=t1,
            away_team=t2,
            pure_probs=pure_probs,
            final_probs=final_probs,
            market_probs=market_probs,
            fair_odds=fair_odds,
            market_odds=market_odds,
            home_xg=home_xg,
            away_xg=away_xg,
            over25_prob=over25_prob,
            btts_prob=btts_prob,
            top_scores=top_scores,
            match_features=match_features,
            tactical_impact=tactical_impact,
            best_kelly=best_kelly,
            ou25_odds=ou25_odds,
            ou25_ev_edges=ou25_ev_edges,
            ou25_kelly_values=ou25_kelly_values,
            suspicious_warnings=suspicious_warnings,
        )

        return {
            "home_team": t1,
            "away_team": t2,
            "league_code": league_code,
            "league_name": league_info["name"],
            "dc_ok": dc_ok,
            "dc_params": dc_params,
            "ml_ready": ctx["ml_ready"],
            "blend_alpha": blend_alpha,
            "market_alpha": market_alpha,
            "goal_blend_alpha": goal_blend_alpha,
            "score_blend_alpha": score_blend_alpha,
            "over25_blend_alpha": over25_blend_alpha,
            "over25_market_alpha": over25_market_alpha,
            "sharp_source": ref_1x2_source,
            "sharp_ou25_source": ref_ou25_source,
            "base_probs": tactical_base_probs,
            "ml_probs": ml_probs,
            "pure_probs": pure_probs,
            "market_probs": market_probs,
            "bfe_probs": bfe_1x2_probs,
            "final_probs": final_probs,
            "fair_odds": fair_odds,
            "pure_fair_odds": pure_fair_odds,
            "market_odds": market_odds,
            "ev_edges": ev_edges,
            "pure_ev_edges": pure_ev_edges,
            "kelly_values": kelly_values,
            "signals_1x2": signals_1x2,
            "best_kelly": best_kelly,
            "risk": risk,
            "home_xg": home_xg,
            "away_xg": away_xg,
            "home_ht_xg": round(home_xg * 0.45, 2),
            "away_ht_xg": round(away_xg * 0.45, 2),
            "base_over25_prob": base_over25_prob,
            "ml_over25_prob": ml_over25_prob,
            "pure_over25_prob": pure_over25_prob,
            "market_over25_prob": market_over25_prob,
            "bfe_over25_prob": bfe_over25_prob,
            "over15_prob": over15_prob,
            "over25_prob": over25_prob,
            "ou25_odds": ou25_odds,
            "ou25_fair_odds": ou25_fair_odds,
            "ou25_ev_edges": ou25_ev_edges,
            "ou25_pure_ev_edges": ou25_pure_ev_edges,
            "ou25_kelly_values": ou25_kelly_values,
            "signals_ou25": signals_ou25,
            "suspicious_warnings": suspicious_warnings,
            "over35_prob": over35_prob,
            "btts_prob": btts_prob,
            "btts_and_over25_prob": btts_and_over25_prob,
            "ms1_and_over25_prob": ms1_and_over25_prob,
            "ms2_and_over25_prob": ms2_and_over25_prob,
            "six_market_decisions": six_market_decisions,
            "prob_matrix": prob_matrix,
            "top_scores": top_scores,
            "ht_results": ht_results,
            "ht_home": ht_home,
            "ht_away": ht_away,
            "ht_ft_probs": ht_ft_probs,
            "match_features": match_features,
            "tactical_impact": tactical_impact,
            "commentary": commentary,
        }

    def scan_value_bets(
        self,
        league_codes: list[str] | None = None,
        min_ev: float = 0.03,
        top_n: int = 20,
        show_progress: bool = False,
        include_ou25: bool = True,
    ) -> list[dict]:
        """
        Güncel bültendeki (upcoming_fixtures.csv) oynanmamış maçları tarayarak
        hem 1X2 hem de 2.5 Alt/Üst pazarında Betfair tuzak filtresinden geçmiş
        doğrulanmış +EV ve Kelly sinyalli fırsatları sıralar.
        """
        raw_all = self.loader.load_upcoming_fixtures()
        if raw_all.empty or "Div" not in raw_all.columns:
            self.last_scan_stats = {"scanned_matches": 0, "filtered_traps": 0}
            return []

        present_leagues = sorted(raw_all["Div"].dropna().astype(str).unique().tolist())
        target_leagues = (
            [lg for lg in league_codes if lg in present_leagues]
            if league_codes
            else [lg for lg in present_leagues if lg in LEAGUES]
        )

        opportunities = []
        scanned_matches = 0
        filtered_traps = 0
        side_codes = ("MS 1", "MS X", "MS 2")
        side_names = ("Ev Sahibi (1)", "Beraberlik (X)", "Deplasman (2)")
        prob_keys = ("HomeWin", "Draw", "AwayWin")
        ou_codes = ("2.5 ÜST", "2.5 ALT")
        ou_names = ("2.5 Üst", "2.5 Alt")

        for idx_lg, lg in enumerate(target_leagues, 1):
            fixtures = self.get_upcoming_league_fixtures(lg, only_future=True)
            if not fixtures:
                continue
            if show_progress:
                lg_title = LEAGUES.get(lg, {}).get("name", lg)
                print(f"  [{idx_lg}/{len(target_leagues)}] {lg_title} ({lg}) -> {len(fixtures)} yaklaşan maç analiz ediliyor...")
            for fx in fixtures:
                odds = fx.get("market_odds")
                ou_odds = fx.get("ou25_odds")
                if not odds and not ou_odds:
                    continue
                scanned_matches += 1
                try:
                    pred = self.predict_match(
                        lg,
                        fx["home_team"],
                        fx["away_team"],
                        market_odds=odds,
                        sharp_odds=fx.get("sharp_odds"),
                        sharp_source=fx.get("sharp_source"),
                        bfe_odds=fx.get("bfe_odds"),
                        ou25_odds=ou_odds,
                        sharp_ou25_odds=fx.get("sharp_ou25_odds"),
                        sharp_ou25_source=fx.get("sharp_ou25_source"),
                        bfe_ou25_odds=fx.get("bfe_ou25_odds"),
                        verbose=False,
                    )
                except Exception:
                    continue

                # 1) 1X2 Fırsat Kontrolü
                ev_edges = pred.get("ev_edges")
                pure_edges = pred.get("pure_ev_edges")
                kellys = pred.get("kelly_values")
                sigs_1x2 = pred.get("signals_1x2")
                if odds and ev_edges and kellys and sigs_1x2:
                    best_idx = int(np.argmax(ev_edges))
                    ev_val = float(ev_edges[best_idx])
                    sig = sigs_1x2[best_idx]
                    if ev_val >= min_ev and sig["is_suspicious_trap"]:
                        filtered_traps += 1
                    elif (
                        min_ev <= ev_val <= 0.22
                        and 1.45 <= float(odds[best_idx]) <= 3.50
                        and kellys[best_idx] > 0
                        and not sig["is_suspicious_trap"]
                    ):
                        opportunities.append({
                            "market_group": "1X2",
                            "league_code": lg,
                            "league_name": LEAGUES.get(lg, {}).get("name", lg),
                            "date": fx["date"],
                            "time": fx["time"],
                            "home_team": fx["home_team"],
                            "away_team": fx["away_team"],
                            "pick_code": side_codes[best_idx],
                            "pick_label": side_names[best_idx],
                            "market_odd": float(odds[best_idx]),
                            "fair_odd": float(pred["fair_odds"][best_idx]),
                            "model_prob": float(pred["final_probs"][prob_keys[best_idx]]),
                            "pure_prob": float(pred["pure_probs"][prob_keys[best_idx]]),
                            "ev_pct": ev_val * 100.0,
                            "pure_ev_pct": float(pure_edges[best_idx]) * 100.0 if pure_edges else ev_val * 100.0,
                            "kelly_pct": float(kellys[best_idx]) * 100.0,
                            "sharp_confirmed": bool(sig["sharp_confirmed"]),
                            "sharp_source": pred.get("sharp_source") or "B365",
                        })

                # 2) 2.5 Alt / Üst Fırsat Kontrolü
                ou_edges = pred.get("ou25_ev_edges")
                ou_pure_edges = pred.get("ou25_pure_ev_edges")
                ou_kellys = pred.get("ou25_kelly_values")
                sigs_ou = pred.get("signals_ou25")
                if include_ou25 and ou_odds and ou_edges and ou_kellys and sigs_ou:
                    best_ou = int(np.argmax(ou_edges))
                    ou_ev = float(ou_edges[best_ou])
                    sig_o = sigs_ou[best_ou]
                    ou_probs_pair = (pred["over25_prob"], 1.0 - pred["over25_prob"])
                    ou_pure_pair = (pred["pure_over25_prob"], 1.0 - pred["pure_over25_prob"])
                    if ou_ev >= min_ev and sig_o["is_suspicious_trap"]:
                        filtered_traps += 1
                    elif (
                        min_ev <= ou_ev <= 0.20
                        and 1.50 <= float(ou_odds[best_ou]) <= 2.75
                        and ou_kellys[best_ou] > 0
                        and not sig_o["is_suspicious_trap"]
                    ):
                        opportunities.append({
                            "market_group": "2.5 A/Ü",
                            "league_code": lg,
                            "league_name": LEAGUES.get(lg, {}).get("name", lg),
                            "date": fx["date"],
                            "time": fx["time"],
                            "home_team": fx["home_team"],
                            "away_team": fx["away_team"],
                            "pick_code": ou_codes[best_ou],
                            "pick_label": ou_names[best_ou],
                            "market_odd": float(ou_odds[best_ou]),
                            "fair_odd": float(pred["ou25_fair_odds"][best_ou]),
                            "model_prob": float(ou_probs_pair[best_ou]),
                            "pure_prob": float(ou_pure_pair[best_ou]),
                            "ev_pct": ou_ev * 100.0,
                            "pure_ev_pct": float(ou_pure_edges[best_ou]) * 100.0 if ou_pure_edges else ou_ev * 100.0,
                            "kelly_pct": float(ou_kellys[best_ou]) * 100.0,
                            "sharp_confirmed": bool(sig_o["sharp_confirmed"]),
                            "sharp_source": pred.get("sharp_ou25_source") or "B365",
                        })

        self.last_scan_stats = {
            "scanned_matches": scanned_matches,
            "filtered_traps": filtered_traps,
        }
        opportunities.sort(key=lambda item: item["ev_pct"], reverse=True)
        return opportunities[:top_n]

    @staticmethod
    def build_six_market_decisions(
        final_probs: dict,
        over15_prob: float,
        over25_prob: float,
        btts_prob: float,
        btts_and_over25_prob: float,
        ms1_and_over25_prob: float,
        ms2_and_over25_prob: float,
        market_odds: tuple | None = None,
        signals_1x2: tuple | None = None,
        ou25_odds: tuple | None = None,
        signals_ou25: tuple | None = None,
    ) -> list[dict]:
        """
        Adil Oran ve minimum değer eşiğine göre 6 ana bahis market grubunun
        TÜM alt seçenekleri (toplam 13 satır) için OYNA / ORANA GÖRE / OYNAMA üretir:
        [1] MS 1, MS X, MS 2
        [2] MS 1.5 Üst, MS 1.5 Alt
        [3] MS 2.5 Üst, MS 2.5 Alt
        [4] MS KG Var, MS KG Yok
        [5] 2.5 Üst & KG Var
        [6] MS 1 & 2.5 Üst, MS X & 2.5 Üst, MS 2 & 2.5 Üst
        """
        rows: list[dict] = []

        def _cap_odd(val: float) -> float:
            return min(float(val), 99.0)

        def _fmt_o(val: float) -> str:
            return f"{val:.2f}" if val < 10.0 else f"{val:.1f}"

        def _eval_with_live_odd(p: float, min_o: float, odd: float, is_trap: bool):
            ev = ((p * odd) - 1.0) * 100.0
            if is_trap and ev >= 2.5:
                return ev, "OYNAMA", f"OYNAMA (Şüpheli {_fmt_o(odd)}!)"
            if odd >= min_o and not is_trap:
                return ev, "OYNA", f"OYNA (Büro {_fmt_o(odd)} +%{ev:.0f})"
            return ev, "OYNAMA", f"OYNAMA (Büro {_fmt_o(odd)}<{_fmt_o(min_o)})"

        # ── [1] MAÇ SONUCU: MS 1, MS X, MS 2 ─────────────────────────
        probs_1x2 = (
            float(final_probs["HomeWin"]),
            float(final_probs["Draw"]),
            float(final_probs["AwayWin"]),
        )
        codes_1x2 = ("MS 1", "MS X", "MS 2")
        for idx_1x2 in range(3):
            p = max(probs_1x2[idx_1x2], 1e-6)
            fair_o = _cap_odd(1.0 / p)
            min_o = _cap_odd(1.04 / p)
            live_o = float(market_odds[idx_1x2]) if market_odds else None
            ev_pct = None
            if live_o is not None:
                trap = bool(signals_1x2 and signals_1x2[idx_1x2]["is_suspicious_trap"])
                ev_pct, act, ver = _eval_with_live_odd(p, min_o, live_o, trap)
            else:
                if idx_1x2 == 1:  # Beraberlik
                    if p >= 0.33:
                        act, ver = "ORANA GÖRE", f"SADECE >= {_fmt_o(min_o)} İSE OYNA"
                    else:
                        act, ver = "OYNAMA", f"OYNAMA (Düşük %{p*100:.0f})"
                else:  # MS 1 veya MS 2
                    if p >= 0.54:
                        act, ver = "OYNA", f"OYNA (Oran >= {_fmt_o(min_o)} ise)"
                    elif p >= 0.42:
                        act, ver = "ORANA GÖRE", f"SADECE >= {_fmt_o(min_o)} İSE OYNA"
                    else:
                        act, ver = "OYNAMA", f"OYNAMA (Düşük %{p*100:.0f})"

            rows.append({
                "group": 1,
                "id": "1X2",
                "market_name": "Maç Sonucu",
                "pick": codes_1x2[idx_1x2],
                "prob": p,
                "fair_odd": fair_o,
                "min_value_odd": min_o,
                "market_odd": live_o,
                "ev_pct": ev_pct,
                "action": act,
                "verdict": ver,
            })

        # ── [2] TOPLAM 1.5 GOL: MS 1.5 ÜST, MS 1.5 ALT ───────────────
        for is_over, pick_lbl, raw_p in (
            (True, "MS 1.5 Üst", float(over15_prob)),
            (False, "MS 1.5 Alt", 1.0 - float(over15_prob)),
        ):
            p = max(raw_p, 1e-6)
            fair_o, min_o = _cap_odd(1.0 / p), _cap_odd(1.04 / p)
            if is_over:
                if p >= 0.76:
                    act, ver = "OYNA", f"OYNA (Oran >= {_fmt_o(min_o)} ise)"
                elif p >= 0.69:
                    act, ver = "ORANA GÖRE", f"SADECE >= {_fmt_o(min_o)} İSE OYNA"
                else:
                    act, ver = "OYNAMA", f"OYNAMA (Alt Riski %{(1.0-p)*100:.0f})"
            else:
                if p >= 0.42:
                    act, ver = "OYNA", f"OYNA (Oran >= {_fmt_o(min_o)} ise)"
                elif p >= 0.33:
                    act, ver = "ORANA GÖRE", f"SADECE >= {_fmt_o(min_o)} İSE OYNA"
                else:
                    act, ver = "OYNAMA", f"OYNAMA (Düşük %{p*100:.0f})"

            rows.append({
                "group": 2,
                "id": "OU15",
                "market_name": "Toplam 1.5 Gol",
                "pick": pick_lbl,
                "prob": p,
                "fair_odd": fair_o,
                "min_value_odd": min_o,
                "market_odd": None,
                "ev_pct": None,
                "action": act,
                "verdict": ver,
            })

        # ── [3] TOPLAM 2.5 GOL: MS 2.5 ÜST, MS 2.5 ALT ───────────────
        ou_probs = (float(over25_prob), 1.0 - float(over25_prob))
        ou_codes = ("MS 2.5 Üst", "MS 2.5 Alt")
        for idx_ou in range(2):
            p = max(ou_probs[idx_ou], 1e-6)
            fair_o, min_o = _cap_odd(1.0 / p), _cap_odd(1.04 / p)
            live_o = float(ou25_odds[idx_ou]) if ou25_odds else None
            ev_pct = None
            if live_o is not None:
                trap = bool(signals_ou25 and signals_ou25[idx_ou]["is_suspicious_trap"])
                ev_pct, act, ver = _eval_with_live_odd(p, min_o, live_o, trap)
            else:
                if p >= 0.57:
                    act, ver = "OYNA", f"OYNA (Oran >= {_fmt_o(min_o)} ise)"
                elif p >= 0.525:
                    act, ver = "ORANA GÖRE", f"SADECE >= {_fmt_o(min_o)} İSE OYNA"
                elif p >= 0.46:
                    act, ver = "OYNAMA", f"OYNAMA (Sınırda %{p*100:.0f})"
                else:
                    act, ver = "OYNAMA", f"OYNAMA (Düşük %{p*100:.0f})"

            rows.append({
                "group": 3,
                "id": "OU25",
                "market_name": "Toplam 2.5 Gol",
                "pick": ou_codes[idx_ou],
                "prob": p,
                "fair_odd": fair_o,
                "min_value_odd": min_o,
                "market_odd": live_o,
                "ev_pct": ev_pct,
                "action": act,
                "verdict": ver,
            })

        # ── [4] KARŞILIKLI GOL: MS KG VAR, MS KG YOK ─────────────────
        for pick_lbl, raw_p in (
            ("MS KG Var", float(btts_prob)),
            ("MS KG Yok", 1.0 - float(btts_prob)),
        ):
            p = max(raw_p, 1e-6)
            fair_o, min_o = _cap_odd(1.0 / p), _cap_odd(1.05 / p)
            if p >= 0.60:
                act, ver = "OYNA", f"OYNA (Oran >= {_fmt_o(min_o)} ise)"
            elif p >= 0.55:
                act, ver = "ORANA GÖRE", f"SADECE >= {_fmt_o(min_o)} İSE OYNA"
            elif p >= 0.46:
                act, ver = "OYNAMA", f"OYNAMA (Yazı-tura %{p*100:.0f})"
            else:
                act, ver = "OYNAMA", f"OYNAMA (Düşük %{p*100:.0f})"

            rows.append({
                "group": 4,
                "id": "BTTS",
                "market_name": "Karşılıklı Gol",
                "pick": pick_lbl,
                "prob": p,
                "fair_odd": fair_o,
                "min_value_odd": min_o,
                "market_odd": None,
                "ev_pct": None,
                "action": act,
                "verdict": ver,
            })

        # ── [5] BİRLEŞİK: 2.5 ÜST & KG VAR ───────────────────────────
        p5 = max(float(btts_and_over25_prob), 1e-6)
        fair5, min5 = _cap_odd(1.0 / p5), _cap_odd(1.05 / p5)
        if p5 >= 0.50:
            act5, ver5 = "OYNA", f"OYNA (Oran >= {_fmt_o(min5)} ise)"
        elif p5 >= 0.42:
            act5, ver5 = "ORANA GÖRE", f"SADECE >= {_fmt_o(min5)} İSE OYNA"
        else:
            act5, ver5 = "OYNAMA", f"OYNAMA (Düşük %{p5*100:.0f})"

        rows.append({
            "group": 5,
            "id": "BTTS_O25",
            "market_name": "2.5 Üst & KG Var",
            "pick": "2.5 Üst & KG Var",
            "prob": p5,
            "fair_odd": fair5,
            "min_value_odd": min5,
            "market_odd": None,
            "ev_pct": None,
            "action": act5,
            "verdict": ver5,
        })

        # ── [6] BİRLEŞİK: MS 1 & 2.5 ÜST, MS X & 2.5 ÜST, MS 2 & 2.5 ÜST
        msx_and_over25_prob = max(
            0.0,
            float(over25_prob) - float(ms1_and_over25_prob) - float(ms2_and_over25_prob),
        )
        combo_items = (
            ("MS 1 & 2.5 Üst", float(ms1_and_over25_prob), False),
            ("MS X & 2.5 Üst", float(msx_and_over25_prob), True),
            ("MS 2 & 2.5 Üst", float(ms2_and_over25_prob), False),
        )
        for pick_lbl, raw_p, is_draw_combo in combo_items:
            p = max(raw_p, 1e-6)
            fair_o, min_o = _cap_odd(1.0 / p), _cap_odd(1.05 / p)
            if is_draw_combo:
                if p >= 0.12:
                    act, ver = "ORANA GÖRE", f"SADECE >= {_fmt_o(min_o)} İSE OYNA"
                else:
                    act, ver = "OYNAMA", f"OYNAMA (Düşük %{p*100:.0f})"
            else:
                if p >= 0.43:
                    act, ver = "OYNA", f"OYNA (Oran >= {_fmt_o(min_o)} ise)"
                elif p >= 0.34:
                    act, ver = "ORANA GÖRE", f"SADECE >= {_fmt_o(min_o)} İSE OYNA"
                else:
                    act, ver = "OYNAMA", f"OYNAMA (Düşük %{p*100:.0f})"

            rows.append({
                "group": 6,
                "id": "MS_O25",
                "market_name": "MS + 2.5 Üst",
                "pick": pick_lbl,
                "prob": p,
                "fair_odd": fair_o,
                "min_value_odd": min_o,
                "market_odd": None,
                "ev_pct": None,
                "action": act,
                "verdict": ver,
            })

        return rows

    @staticmethod
    def generate_match_commentary(
        home_team: str,
        away_team: str,
        pure_probs: dict,
        final_probs: dict,
        market_probs: dict | None,
        fair_odds: tuple,
        market_odds: tuple | None,
        home_xg: float,
        away_xg: float,
        over25_prob: float,
        btts_prob: float,
        top_scores: list,
        match_features: dict,
        tactical_impact: dict | None = None,
        best_kelly: tuple | None = None,
        ou25_odds: tuple | None = None,
        ou25_ev_edges: tuple | None = None,
        ou25_kelly_values: tuple | None = None,
        suspicious_warnings: list[str] | None = None,
    ) -> str:
        """Gerçek Elo, EWMA xG, şut kalitesi, DataMB pres ve Shin +EV metriklerine dayalı analist raporu."""
        p_1 = final_probs["HomeWin"] * 100.0
        p_x = final_probs["Draw"] * 100.0
        p_2 = final_probs["AwayWin"] * 100.0
        h_elo = match_features.get("home_elo", 1500.0)
        a_elo = match_features.get("away_elo", 1500.0)
        elo_diff = h_elo - a_elo

        lines = ["  [+] GÜÇ DENGESİ & ELO ANALİZİ:"]
        if p_1 >= 53.0:
            lines.append(
                f"      {home_team} (%{p_1:.1f}, Elo {h_elo:.0f}) iç saha ve form üstünlüğüyle net favori konumunda; "
                f"{away_team} (%{p_2:.1f}, Elo {a_elo:.0f}) karşısında +{elo_diff:.0f} Elo farkı üretiyor."
            )
        elif p_2 >= 50.0:
            lines.append(
                f"      {away_team} (%{p_2:.1f}, Elo {a_elo:.0f}) deplasmanda olmasına rağmen belirgin kalite farkıyla "
                f"önde; {home_team} (%{p_1:.1f}) geçiş hücumları ve duran toplarla denge arayacaktır."
            )
        else:
            lines.append(
                f"      Dengeli bir güç eşleşmesi ({home_team} %{p_1:.1f} vs {away_team} %{p_2:.1f}, Elo farkı {elo_diff:+.0f}). "
                f"Beraberlik olasılığı (%{p_x:.1f}) lig ortalaması civarında ağırlık taşıyor."
            )

        lines.append("\n  [+] FORM, ÜRETKENLİK & TAKTİKSEL DİNAMİKLER:")
        h_luck = match_features.get("home_finishing_overperf", 0.0)
        a_luck = match_features.get("away_finishing_overperf", 0.0)
        h_adj = match_features.get("home_adj_attack", 1.35)
        a_adj = match_features.get("away_adj_attack", 1.35)
        lines.append(
            f"      Rakip gücüne göre düzeltilmiş hücum endeksi: {home_team} {h_adj:.2f} — {away_team} {a_adj:.2f}."
        )
        if h_luck < -0.22:
            lines.append(
                f"      {home_team} son haftalarda ürettiği xG'nin altında gol buldu ({h_luck:+.2f}); pozitif ortalamaya dönüş sinyali var."
            )
        elif h_luck > 0.28:
            lines.append(
                f"      {home_team} son dönemde xG beklentisinin üzerinde bitiricilik sergiledi ({h_luck:+.2f}); skorda hafif sönümlenme olası."
            )
        if a_luck < -0.22:
            lines.append(
                f"      {away_team} pozisyon kalitesine göre şanssız bir seri geçirdi ({a_luck:+.2f}); hücum tehlikesi skorlarından daha yüksek."
            )
        elif a_luck > 0.28:
            lines.append(
                f"      {away_team} son dönemde xG beklentisinin üzerinde bitiricilik sergiledi ({a_luck:+.2f}); skorda hafif ortalamaya dönüş olası."
            )

        if tactical_impact and tactical_impact.get("tactical_edge"):
            lines.append(f"      DataMB Opta Analizi: {tactical_impact['tactical_edge']}.")

        lines.append("\n  [+] GOL BEKLENTİSİ & SKOR SENARYOSU:")
        tot_xg = home_xg + away_xg
        if over25_prob >= 0.55:
            lines.append(
                f"      Toplam {tot_xg:.2f} xG beklentisiyle yüksek tempolu bir maç öngörülüyor "
                f"(2.5 Üst: %{over25_prob * 100:.1f} | KG Var: %{btts_prob * 100:.1f})."
            )
        elif over25_prob <= 0.45:
            lines.append(
                f"      Toplam {tot_xg:.2f} xG ile kontrollü ve düşük skorlu bir maç profili öne çıkıyor "
                f"(2.5 Alt: %{(1.0 - over25_prob) * 100:.1f} | KG Yok: %{(1.0 - btts_prob) * 100:.1f})."
            )
        else:
            lines.append(
                f"      Toplam {tot_xg:.2f} xG ile bıçak sırtı gol barajı (2.5 Üst: %{over25_prob * 100:.1f} | KG Var: %{btts_prob * 100:.1f})."
            )
        if top_scores:
            top_strs = [f"{h}-{a} (%{p * 100:.1f})" for h, a, p in top_scores[:3]]
            lines.append(f"      En olası kesin skorlar: {', '.join(top_strs)}.")

        lines.append("\n  [+] PİYASA KIYASI, 2.5 ALT/ÜST & BETFAIR TUZAK DENETİMİ:")
        if suspicious_warnings:
            for warn in suspicious_warnings:
                lines.append(f"      [UYARI] {warn}. Maç önü kadro/sakatlık kontrolü yapılmadan oynanmamalıdır!")
        if market_odds and best_kelly and best_kelly[4] > 0.02 and best_kelly[0] > 0:
            lines.append(
                f"      1X2 Pazarında '{best_kelly[1]}' tercihinde +%{best_kelly[4] * 100:.1f} doğrulanmış +EV "
                f"yakalandı (Saf Model +EV: +%{best_kelly[5] * 100:.1f} | Oran: {best_kelly[3]:.2f} vs Adil: "
                f"{fair_odds[0 if '1' in best_kelly[1] else (1 if 'X' in best_kelly[1] else 2)]:.2f} | Yarım Kelly: %{best_kelly[0] * 100:.1f})."
            )
        elif market_odds:
            lines.append(
                "      1X2 oranları Shin/Betfair düzeltmesi sonrası modelin adil oranlarıyla dengede; "
                "1X2 tarafında zorlama bahis yerine pas geçilmesi disiplinli stratejidir."
            )
        if ou25_odds and ou25_ev_edges and ou25_kelly_values:
            best_ou = 0 if ou25_ev_edges[0] >= ou25_ev_edges[1] else 1
            ou_lbl = "2.5 Üst" if best_ou == 0 else "2.5 Alt"
            if ou25_ev_edges[best_ou] >= 0.025 and ou25_kelly_values[best_ou] > 0:
                lines.append(
                    f"      Gol Pazarında '{ou_lbl}' tercihinde +%{ou25_ev_edges[best_ou] * 100:.1f} doğrulanmış +EV "
                    f"mevcut (Oran: {ou25_odds[best_ou]:.2f} | Yarım Kelly: %{ou25_kelly_values[best_ou] * 100:.1f})."
                )
        if not market_odds and not ou25_odds:
            lines.append(
                "      Oransız saf model modunda çalışıldı; bahis bürosu oranınız modelin Adil Oran değerinin "
                "en az %3–%4 üzerindeyse pozitif beklenen değer (+EV) oluşur."
            )

        return "\n".join(lines)
