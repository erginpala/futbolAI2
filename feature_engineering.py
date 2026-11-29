import hashlib
import os
from datetime import timedelta

import numpy as np
import pandas as pd


class UltimateFeatureEngineering:
    """
    Tüm ligler için O(N) tek geçişli, durum önbellekli (stateful cache) ve
    bahis oranlarından arındırılmış (100% Pure Football) özellik mühendisliği.
    Üstel ağırlıklı hareketli ortalamalar (EWMA span=8 & span=20), rakip Elo'suna
    göre düzeltilmiş hücum/savunma metrikleri, Proxy/Gerçek xG, sezonlar arası
    Elo regresyonu, H2H ve fikstür yoğunluğu özelliklerini üretir.
    """

    FEATURE_SCHEMA_VERSION = 10

    # EWMA sönüm katsayıları: alpha = 2 / (span + 1)
    ALPHA_8 = 2.0 / 9.0
    ALPHA_20 = 2.0 / 21.0
    ALPHA_10 = 2.0 / 11.0

    def __init__(self, df, auxiliary_df=None):
        self.df = df.copy()
        if 'Date' in self.df.columns:
            self.df['Date'] = pd.to_datetime(self.df['Date'], errors='coerce')
            self.df = self.df.sort_values('Date').reset_index(drop=True)

        self.auxiliary_df = (
            auxiliary_df.copy()
            if auxiliary_df is not None and not auxiliary_df.empty
            else pd.DataFrame()
        )
        if not self.auxiliary_df.empty and 'Date' in self.auxiliary_df.columns:
            self.auxiliary_df['Date'] = pd.to_datetime(self.auxiliary_df['Date'], errors='coerce')
            self.auxiliary_df = (
                self.auxiliary_df.dropna(subset=['Date'])
                .sort_values('Date')
                .reset_index(drop=True)
            )

        self.team_history = {}
        self.team_home_history = {}
        self.team_away_history = {}
        self.h2h_history = {}
        self.running_elos = {}
        self.team_ewma = {}
        self.top_flight_counts = {}
        self.aux_teams_seeded = set()

    @staticmethod
    def _default_ewma_state():
        return {
            'gf_8': 1.35,
            'ga_8': 1.35,
            'gf_20': 1.35,
            'ga_20': 1.35,
            'xgf_8': 1.35,
            'xga_8': 1.35,
            'xgf_20': 1.35,
            'xga_20': 1.35,
            'sotf_8': 4.3,
            'sota_8': 4.3,
            'pts_8': 1.35,
            'pts_20': 1.35,
            'adj_att_10': 1.35,
            'adj_def_10': 1.35,
            'home_gf_10': 1.50,
            'home_ga_10': 1.20,
            'away_gf_10': 1.20,
            'away_ga_10': 1.50,
            'corners_10': 4.8,
            'fouls_10': 11.5,
            'cards_10': 1.9,
        }

    @classmethod
    def _update_ewma_state(cls, state, rec, opp_elo):
        a8 = cls.ALPHA_8
        a20 = cls.ALPHA_20
        a10 = cls.ALPHA_10

        gf = rec['goals_for']
        ga = rec['goals_against']
        xgf = rec['xg_for']
        xga = rec['xg_against']
        sotf = rec['sot_for']
        sota = rec['sot_against']
        pts = float(rec['points'])

        # Rakip Elo gücüne göre düzeltme (1500 referans)
        opp_factor = float(np.clip(10.0 ** ((opp_elo - 1500.0) / 800.0), 0.65, 1.55))
        adj_att = (0.55 * xgf + 0.45 * gf) * opp_factor
        adj_def = (0.55 * xga + 0.45 * ga) / opp_factor

        state['gf_8'] = a8 * gf + (1.0 - a8) * state['gf_8']
        state['ga_8'] = a8 * ga + (1.0 - a8) * state['ga_8']
        state['gf_20'] = a20 * gf + (1.0 - a20) * state['gf_20']
        state['ga_20'] = a20 * ga + (1.0 - a20) * state['ga_20']

        state['xgf_8'] = a8 * xgf + (1.0 - a8) * state['xgf_8']
        state['xga_8'] = a8 * xga + (1.0 - a8) * state['xga_8']
        state['xgf_20'] = a20 * xgf + (1.0 - a20) * state['xgf_20']
        state['xga_20'] = a20 * xga + (1.0 - a20) * state['xga_20']

        state['sotf_8'] = a8 * sotf + (1.0 - a8) * state['sotf_8']
        state['sota_8'] = a8 * sota + (1.0 - a8) * state['sota_8']

        state['pts_8'] = a8 * pts + (1.0 - a8) * state['pts_8']
        state['pts_20'] = a20 * pts + (1.0 - a20) * state['pts_20']

        state['adj_att_10'] = a10 * adj_att + (1.0 - a10) * state['adj_att_10']
        state['adj_def_10'] = a10 * adj_def + (1.0 - a10) * state['adj_def_10']

        if rec['is_home']:
            state['home_gf_10'] = a10 * gf + (1.0 - a10) * state['home_gf_10']
            state['home_ga_10'] = a10 * ga + (1.0 - a10) * state['home_ga_10']
        else:
            state['away_gf_10'] = a10 * gf + (1.0 - a10) * state['away_gf_10']
            state['away_ga_10'] = a10 * ga + (1.0 - a10) * state['away_ga_10']

        state['corners_10'] = a10 * rec['corners_for'] + (1.0 - a10) * state['corners_10']
        state['fouls_10'] = a10 * rec['foul'] + (1.0 - a10) * state['fouls_10']
        state['cards_10'] = a10 * (rec['yellow'] + 2.5 * rec['red']) + (1.0 - a10) * state['cards_10']

    @staticmethod
    def _extract_match_record(row, is_home, pre_elo=1500.0):
        hg = row.get('FTHG')
        ag = row.get('FTAG')
        if pd.isna(hg) or pd.isna(ag):
            return None
        goals_for = float(hg if is_home else ag)
        goals_against = float(ag if is_home else hg)
        points = 3 if goals_for > goals_against else (1 if goals_for == goals_against else 0)

        hs = row.get('HS')
        as_ = row.get('AS')
        hst = row.get('HST')
        ast = row.get('AST')
        hc = row.get('HC')
        ac = row.get('AC')
        hy = row.get('HY')
        ay = row.get('AY')
        hr = row.get('HR')
        ar = row.get('AR')
        hf = row.get('HF')
        af = row.get('AF')
        hthg = row.get('HTHG')
        htag = row.get('HTAG')
        hxg = row.get('HxG')
        axg = row.get('AxG')

        ht_gf = float(hthg if is_home else htag) if pd.notna(hthg if is_home else htag) else (goals_for * 0.45)
        ht_ga = float(htag if is_home else hthg) if pd.notna(htag if is_home else hthg) else (goals_against * 0.45)

        shots_for = float(hs if is_home else as_) if pd.notna(hs if is_home else as_) else 12.0
        shots_against = float(as_ if is_home else hs) if pd.notna(as_ if is_home else hs) else 12.0
        sot_for = float(hst if is_home else ast) if pd.notna(hst if is_home else ast) else 4.2
        sot_against = float(ast if is_home else hst) if pd.notna(ast if is_home else hst) else 4.2
        corners_for = float(hc if is_home else ac) if pd.notna(hc if is_home else ac) else 5.0
        corners_against = float(ac if is_home else hc) if pd.notna(ac if is_home else hc) else 4.5
        yellow = float(hy if is_home else ay) if pd.notna(hy if is_home else ay) else 1.8
        red = float(hr if is_home else ar) if pd.notna(hr if is_home else ar) else 0.05
        foul = float(hf if is_home else af) if pd.notna(hf if is_home else af) else 11.5

        # Gerçek HxG/AxG mevcutsa doğrudan kullan, yoksa kalibre edilmiş Shot-Quality Proxy xG üret
        raw_xg_for = hxg if is_home else axg
        raw_xg_against = axg if is_home else hxg
        if pd.notna(raw_xg_for) and float(raw_xg_for) >= 0:
            xg_for = float(raw_xg_for)
        else:
            xg_for = 0.25 * sot_for + 0.032 * max(0.0, shots_for - sot_for) + 0.022 * corners_for

        if pd.notna(raw_xg_against) and float(raw_xg_against) >= 0:
            xg_against = float(raw_xg_against)
        else:
            xg_against = 0.25 * sot_against + 0.032 * max(0.0, shots_against - sot_against) + 0.022 * corners_against

        return {
            'date': pd.to_datetime(row.get('Date')),
            'season': str(row.get('Season', '')),
            'is_home': is_home,
            'goals_for': goals_for,
            'goals_against': goals_against,
            'xg_for': xg_for,
            'xg_against': xg_against,
            'points': points,
            'shots_for': shots_for,
            'shots_against': shots_against,
            'sot_for': sot_for,
            'sot_against': sot_against,
            'corners_for': corners_for,
            'corners_against': corners_against,
            'yellow': yellow,
            'red': red,
            'foul': foul,
            'ht_goals_for': ht_gf,
            'ht_goals_against': ht_ga,
            'pre_elo': float(pre_elo),
        }

    @classmethod
    def _compute_features_from_state(
        cls,
        home_team,
        away_team,
        match_date,
        current_season,
        h_hist,
        a_hist,
        h_home,
        a_away,
        h2h_matches,
        h_elo,
        a_elo,
        h_ewma,
        a_ewma,
        h_aux_share=0.0,
        a_aux_share=0.0,
    ):
        """O(1) sürede geçmiş durum ve EWMA izlerinden 100% saf futbol özelliklerini türetir."""
        h_ew = h_ewma or cls._default_ewma_state()
        a_ew = a_ewma or cls._default_ewma_state()

        def get_form(hist, n):
            if not hist:
                return 0.45
            rec = hist[-n:]
            return sum(m['points'] for m in rec) / (len(rec) * 3.0)

        def get_recent_rate(hist, pred, n=20, default=0.30):
            if not hist:
                return default
            rec = hist[-n:]
            return sum(1 for m in rec if pred(m)) / len(rec)

        def get_tail_avg(hist, key, n, default):
            if not hist:
                return default
            rec = hist[-n:]
            return sum(m[key] for m in rec) / len(rec)

        def get_accuracy(hist, num_k, den_k, n=15, default=0.31):
            if not hist:
                return default
            rec = hist[-n:]
            den = sum(m[den_k] for m in rec)
            return sum(m[num_k] for m in rec) / den if den > 0 else default

        def get_streaks(hist):
            w_s = l_s = u_s = 0
            for m in reversed(hist):
                if m['points'] == 3:
                    w_s += 1
                else:
                    break
            for m in reversed(hist):
                if m['points'] == 0:
                    l_s += 1
                else:
                    break
            for m in reversed(hist):
                if m['points'] >= 1:
                    u_s += 1
                else:
                    break
            return min(w_s / 5.0, 1.0), min(l_s / 5.0, 1.0), min(u_s / 10.0, 1.0)

        def get_consistency(hist):
            if len(hist) < 5:
                return 0.55
            pts = [m['points'] for m in hist[-6:]]
            return 1.0 - (float(np.std(pts)) / 3.0)

        def get_elo_trend(hist, current_elo):
            if len(hist) < 5:
                return 0.0
            return (current_elo - hist[-5].get('pre_elo', current_elo)) / 100.0

        def get_rest_and_counts(hist, cur_d):
            if not hist or pd.isna(cur_d):
                return 7.0 / 30.0, 0.0, 0.0, 0.0
            last_d = hist[-1]['date']
            rest = max(0, int((cur_d - last_d).days)) if pd.notna(last_d) else 7
            c7 = c14 = c30 = 0
            for m in reversed(hist):
                if pd.isna(m['date']):
                    continue
                d = (cur_d - m['date']).days
                if d < 0:
                    continue
                if d <= 7:
                    c7 += 1
                if d <= 14:
                    c14 += 1
                if d <= 30:
                    c30 += 1
                else:
                    break
            return min(rest, 30) / 30.0, c7 / 2.0, c14 / 4.0, c30 / 8.57

        hw_s, hl_s, hu_s = get_streaks(h_hist)
        aw_s, al_s, au_s = get_streaks(a_hist)
        h_rest, h_c7, h_c14, h_c30 = get_rest_and_counts(h_hist, match_date)
        a_rest, a_c7, a_c14, a_c30 = get_rest_and_counts(a_hist, match_date)

        # Bayesyen sönümlü H2H istatistikleri
        if h2h_matches:
            recent_h2h = h2h_matches[-8:]
            h_wins = sum(
                1 for m in recent_h2h
                if (m['HomeTeam'] == home_team and m['FTHG'] > m['FTAG'])
                or (m['AwayTeam'] == home_team and m['FTAG'] > m['FTHG'])
            )
            draws = sum(1 for m in recent_h2h if m['FTHG'] == m['FTAG'])
            tot = len(recent_h2h)
            tot_goals = sum(m['FTHG'] + m['FTAG'] for m in recent_h2h)
            o25_h2h = sum(1 for m in recent_h2h if (m['FTHG'] + m['FTAG']) >= 3)
            h2h_home_win_rate = (h_wins + 4.0 * 0.42) / (tot + 4.0)
            h2h_draw_rate = (draws + 4.0 * 0.26) / (tot + 4.0)
            h2h_avg_goals = (tot_goals + 4.0 * 2.65) / (tot + 4.0)
            h2h_over25_rate = (o25_h2h + 4.0 * 0.52) / (tot + 4.0)
            last_m = recent_h2h[-1]
            if last_m['HomeTeam'] == home_team:
                h2h_last_result = 1.0 if last_m['FTHG'] > last_m['FTAG'] else (-1.0 if last_m['FTHG'] < last_m['FTAG'] else 0.0)
            else:
                h2h_last_result = 1.0 if last_m['FTAG'] > last_m['FTHG'] else (-1.0 if last_m['FTAG'] < last_m['FTHG'] else 0.0)
            last5 = recent_h2h[-5:]
            h_w5 = sum(
                1 for m in last5
                if (m['HomeTeam'] == home_team and m['FTHG'] > m['FTAG'])
                or (m['AwayTeam'] == home_team and m['FTAG'] > m['FTHG'])
            )
            h2h_home_win_rate_5 = (h_w5 + 2.0 * 0.42) / (len(last5) + 2.0)
            h2h_m_count = min(len(h2h_matches), 10) / 10.0
        else:
            h2h_home_win_rate = 0.42
            h2h_draw_rate = 0.26
            h2h_avg_goals = 2.65
            h2h_over25_rate = 0.52
            h2h_last_result = 0.0
            h2h_home_win_rate_5 = 0.42
            h2h_m_count = 0.0

        h_season_matches = sum(1 for m in h_hist if m['season'] == current_season)
        a_season_matches = sum(1 for m in a_hist if m['season'] == current_season)

        # Şut Hakimiyeti & Bitiricilik Regresyonu
        h_net_sot = h_ew['sotf_8'] - h_ew['sota_8']
        a_net_sot = a_ew['sotf_8'] - a_ew['sota_8']
        h_conv = get_accuracy(h_hist, 'goals_for', 'sot_for', 15, 0.31)
        a_conv = get_accuracy(a_hist, 'goals_for', 'sot_for', 15, 0.31)

        # Bitiricilik şans/sürdürülebilirlik farkı (Gol - xG: pozitifse aşırı performans, ortalamaya dönüş sinyali)
        h_finishing_luck = h_ew['gf_8'] - h_ew['xgf_8']
        a_finishing_luck = a_ew['gf_8'] - a_ew['xgf_8']

        # İlk Yarı Liderlik Oranı (son 20 maç)
        h_ht_lead = get_recent_rate(h_hist, lambda m: m['ht_goals_for'] > m['ht_goals_against'], 20, 0.30)
        a_ht_lead = get_recent_rate(a_hist, lambda m: m['ht_goals_for'] > m['ht_goals_against'], 20, 0.25)

        # Elo beklenen kazanma olasılığı (iç saha +55 Elo avantajıyla)
        elo_diff = h_elo - a_elo
        elo_exp_home = 1.0 / (1.0 + 10.0 ** ((a_elo - (h_elo + 55.0)) / 400.0))

        # Pisagor (Pythagorean) puan beklentisi (xG tabanlı gerçek güç)
        h_pyth = (h_ew['xgf_20'] ** 1.7) / max((h_ew['xgf_20'] ** 1.7) + (h_ew['xga_20'] ** 1.7), 1e-6)
        a_pyth = (a_ew['xgf_20'] ** 1.7) / max((a_ew['xgf_20'] ** 1.7) + (a_ew['xga_20'] ** 1.7), 1e-6)

        # Maç bazlı beklenen xG eşleşmesi (hücum x rakip savunma etkileşimi)
        expected_home_xg_matchup = 0.5 * (h_ew['adj_att_10'] + a_ew['adj_def_10']) * 0.55 + 0.45 * h_ew['home_gf_10']
        expected_away_xg_matchup = 0.5 * (a_ew['adj_att_10'] + h_ew['adj_def_10']) * 0.55 + 0.45 * a_ew['away_gf_10']

        return {
            # Form & Puan EWMA
            'home_form_5': get_form(h_hist, 5),
            'away_form_5': get_form(a_hist, 5),
            'home_form_10': get_form(h_hist, 10),
            'away_form_10': get_form(a_hist, 10),
            'home_ewma_pts_8': h_ew['pts_8'] / 3.0,
            'away_ewma_pts_8': a_ew['pts_8'] / 3.0,
            'home_ewma_pts_20': h_ew['pts_20'] / 3.0,
            'away_ewma_pts_20': a_ew['pts_20'] / 3.0,

            # Saha Bazlı Kazanma & Beraberlik Eğilimleri (son 20 maç — 6 yıllık düz ortalama yerine güncel!)
            'home_home_win_rate': get_recent_rate(h_home, lambda m: m['points'] == 3, 15, 0.44),
            'away_away_win_rate': get_recent_rate(a_away, lambda m: m['points'] == 3, 15, 0.30),
            'home_draw_rate': get_recent_rate(h_hist, lambda m: m['points'] == 1, 20, 0.25),
            'away_draw_rate': get_recent_rate(a_hist, lambda m: m['points'] == 1, 20, 0.25),

            # EWMA Gol & Gerçek/Proxy xG Metrikleri
            'home_goals_scored_avg': h_ew['gf_20'],
            'home_goals_conceded_avg': h_ew['ga_20'],
            'away_goals_scored_avg': a_ew['gf_20'],
            'away_goals_conceded_avg': a_ew['ga_20'],
            'home_goals_ewma_8': h_ew['gf_8'],
            'home_conceded_ewma_8': h_ew['ga_8'],
            'away_goals_ewma_8': a_ew['gf_8'],
            'away_conceded_ewma_8': a_ew['ga_8'],
            'home_xg_ewma_8': h_ew['xgf_8'],
            'home_xga_ewma_8': h_ew['xga_8'],
            'away_xg_ewma_8': a_ew['xgf_8'],
            'away_xga_ewma_8': a_ew['xga_8'],
            'home_xg_ewma_20': h_ew['xgf_20'],
            'away_xg_ewma_20': a_ew['xgf_20'],
            'home_venue_gf_ewma': h_ew['home_gf_10'],
            'home_venue_ga_ewma': h_ew['home_ga_10'],
            'away_venue_gf_ewma': a_ew['away_gf_10'],
            'away_venue_ga_ewma': a_ew['away_ga_10'],

            # Rakip Elo'suna Göre Düzeltilmiş Güç & Pisagor Beklentisi
            'home_adj_attack': h_ew['adj_att_10'],
            'home_adj_defense': h_ew['adj_def_10'],
            'away_adj_attack': a_ew['adj_att_10'],
            'away_adj_defense': a_ew['adj_def_10'],
            'diff_adj_net_rating': (h_ew['adj_att_10'] - h_ew['adj_def_10']) - (a_ew['adj_att_10'] - a_ew['adj_def_10']),
            'home_pythagorean': h_pyth,
            'away_pythagorean': a_pyth,
            'diff_pythagorean': h_pyth - a_pyth,
            'home_matchup_xg': expected_home_xg_matchup,
            'away_matchup_xg': expected_away_xg_matchup,
            'diff_matchup_xg': expected_home_xg_matchup - expected_away_xg_matchup,

            # Şut Baskısı & Bitiricilik
            'home_net_sot_dominance': h_net_sot,
            'away_net_sot_dominance': a_net_sot,
            'home_net_sot_diff': h_net_sot - a_net_sot,
            'home_shot_conversion': h_conv,
            'away_shot_conversion': a_conv,
            'home_conversion_diff': h_conv - a_conv,
            'home_finishing_overperf': h_finishing_luck,
            'away_finishing_overperf': a_finishing_luck,

            # Korner, Disiplin, Savunma Sağlamlığı & Gol Temposu (2.5 Alt/Üst Sinyalleri)
            'home_corners_avg': h_ew['corners_10'],
            'away_corners_avg': a_ew['corners_10'],
            'home_cards_ewma': h_ew['cards_10'],
            'away_cards_ewma': a_ew['cards_10'],
            'home_fouls_avg': h_ew['fouls_10'],
            'away_fouls_avg': a_ew['fouls_10'],
            'home_clean_sheet_rate': get_recent_rate(h_hist, lambda m: m['goals_against'] == 0, 20, 0.28),
            'away_clean_sheet_rate': get_recent_rate(a_hist, lambda m: m['goals_against'] == 0, 20, 0.24),
            'home_over25_rate_10': get_recent_rate(h_hist, lambda m: (m['goals_for'] + m['goals_against']) >= 3, 10, 0.52),
            'away_over25_rate_10': get_recent_rate(a_hist, lambda m: (m['goals_for'] + m['goals_against']) >= 3, 10, 0.52),
            'home_over25_rate_20': get_recent_rate(h_hist, lambda m: (m['goals_for'] + m['goals_against']) >= 3, 20, 0.52),
            'away_over25_rate_20': get_recent_rate(a_hist, lambda m: (m['goals_for'] + m['goals_against']) >= 3, 20, 0.52),
            'home_venue_over25_rate': get_recent_rate(h_home, lambda m: (m['goals_for'] + m['goals_against']) >= 3, 15, 0.53),
            'away_venue_over25_rate': get_recent_rate(a_away, lambda m: (m['goals_for'] + m['goals_against']) >= 3, 15, 0.51),
            'home_btts_rate_15': get_recent_rate(h_hist, lambda m: m['goals_for'] >= 1 and m['goals_against'] >= 1, 15, 0.52),
            'away_btts_rate_15': get_recent_rate(a_hist, lambda m: m['goals_for'] >= 1 and m['goals_against'] >= 1, 15, 0.52),
            'home_total_xg_ewma_8': h_ew['xgf_8'] + h_ew['xga_8'],
            'away_total_xg_ewma_8': a_ew['xgf_8'] + a_ew['xga_8'],
            'home_total_goals_ewma_8': h_ew['gf_8'] + h_ew['ga_8'],
            'away_total_goals_ewma_8': a_ew['gf_8'] + a_ew['ga_8'],
            'home_combined_matchup_xg': expected_home_xg_matchup + expected_away_xg_matchup,

            # H2H
            'h2h_home_win_rate': h2h_home_win_rate,
            'h2h_draw_rate': h2h_draw_rate,
            'h2h_avg_goals': h2h_avg_goals,
            'h2h_over25_rate': h2h_over25_rate,
            'h2h_last_result': h2h_last_result,
            'h2h_home_win_rate_5': h2h_home_win_rate_5,
            'h2h_matches': h2h_m_count,

            # Dinamik Momentum, İstikrar & Fikstür Yoğunluğu
            'home_momentum': (h_ew['pts_8'] - h_ew['pts_20']) / 3.0,
            'away_momentum': (a_ew['pts_8'] - a_ew['pts_20']) / 3.0,
            'home_consistency': get_consistency(h_hist),
            'away_consistency': get_consistency(a_hist),
            'home_rest_days': h_rest,
            'home_matches_last_7': h_c7,
            'home_matches_last_14': h_c14,
            'home_matches_last_30': h_c30,
            'away_rest_days': a_rest,
            'away_matches_last_7': a_c7,
            'away_matches_last_14': a_c14,
            'away_matches_last_30': a_c30,
            'diff_rest_days': h_rest - a_rest,
            'home_win_streak': hw_s,
            'away_win_streak': aw_s,
            'home_lose_streak': hl_s,
            'away_lose_streak': al_s,
            'home_unbeaten_streak': hu_s,
            'away_unbeaten_streak': au_s,
            'home_matches_played': min(h_season_matches, 38) / 38.0,
            'away_matches_played': min(a_season_matches, 38) / 38.0,
            'home_promoted_prior_share': h_aux_share,
            'away_promoted_prior_share': a_aux_share,

            # Dinamik Elo & Trend
            'home_elo': h_elo,
            'away_elo': a_elo,
            'elo_diff': elo_diff,
            'elo_home_exp': elo_exp_home,
            'home_elo_trend_5': get_elo_trend(h_hist, h_elo),
            'away_elo_trend_5': get_elo_trend(a_hist, a_elo),

            # İlk Yarı Liderlik
            'home_ht_lead_rate': h_ht_lead,
            'away_ht_lead_rate': a_ht_lead,
            'home_ht_lead_diff': h_ht_lead - a_ht_lead,
        }

    def _feature_fingerprint(self, df):
        digest = hashlib.sha256(f"feature-schema:{self.FEATURE_SCHEMA_VERSION}".encode())
        columns = [
            c for c in ('Season', 'Date', 'HomeTeam', 'AwayTeam', 'FTHG', 'FTAG', 'HTHG', 'HTAG', 'HxG', 'AxG', 'HST', 'AST')
            if c in df.columns
        ]
        stable = df[columns].copy()
        if 'Date' in stable:
            stable['Date'] = pd.to_datetime(stable['Date'], errors='coerce').astype(str)
        hashes = pd.util.hash_pandas_object(stable, index=False).values
        digest.update(hashes.tobytes())
        return digest.hexdigest()

    def _restore_state(self, state: dict):
        self.team_history = state.get('team_history', {})
        self.team_home_history = state.get('team_home_history', {})
        self.team_away_history = state.get('team_away_history', {})
        self.h2h_history = state.get('h2h_history', {})
        self.running_elos = state.get('running_elos', {})
        self.team_ewma = state.get('team_ewma', {})
        self.top_flight_counts = state.get('top_flight_counts', {})
        self.aux_teams_seeded = state.get('aux_teams_seeded', set())

    def create_features(self, df, cache_path=None):
        """Tüm veri seti için özellikleri tek geçişte (O(N)) hesaplar ve son durumu önbellekler."""
        fingerprint = self._feature_fingerprint(df)
        if cache_path and os.path.exists(cache_path):
            try:
                payload = pd.read_pickle(cache_path)
                if (
                    isinstance(payload, dict)
                    and 'data' in payload
                    and 'state' in payload
                    and payload.get('fingerprint') == fingerprint
                    and len(payload.get('data', ())) == len(df)
                ):
                    self._restore_state(payload['state'])
                    return payload['data'], payload['state']
            except (OSError, ValueError, TypeError, AttributeError, KeyError):
                pass

        teams = [t for t in pd.unique(df[['HomeTeam', 'AwayTeam']].values.ravel('K')) if pd.notna(t)]
        top_flight_team_set = set(teams)
        self.team_history = {t: [] for t in teams}
        self.team_home_history = {t: [] for t in teams}
        self.team_away_history = {t: [] for t in teams}
        self.h2h_history = {}
        self.running_elos = {t: 1500.0 for t in teams}
        self.team_ewma = {t: self._default_ewma_state() for t in teams}
        self.top_flight_counts = {t: 0 for t in teams}
        self.aux_teams_seeded = set()

        # Yükselen takımlar için alt lig geçmişi ön beslemesi (henüz üst ligde hiç maç oynamamış olanlar dahil!)
        if not self.auxiliary_df.empty:
            first_top_date = {}
            if 'Date' in df.columns:
                for _, r_top in df.iterrows():
                    d_top = pd.to_datetime(r_top.get('Date'), errors='coerce')
                    if pd.notna(d_top):
                        for col_t in ('HomeTeam', 'AwayTeam'):
                            tm = r_top.get(col_t)
                            if pd.notna(tm) and tm not in first_top_date:
                                first_top_date[tm] = d_top

            for _, arow in self.auxiliary_df.iterrows():
                adate = pd.to_datetime(arow.get('Date'), errors='coerce')
                for col_t, is_h in (('HomeTeam', True), ('AwayTeam', False)):
                    tm = arow.get(col_t)
                    if pd.isna(tm):
                        continue
                    # Üst ligde zaten köklü olan ve bu alt lig maçından ÖNCE üst ligde oynamış takımları kirletme
                    if tm in first_top_date and pd.notna(adate) and adate >= first_top_date[tm]:
                        continue
                    if tm not in self.aux_teams_seeded and tm not in top_flight_team_set:
                        self.running_elos[tm] = 1445.0
                    elif tm not in self.aux_teams_seeded:
                        self.running_elos[tm] = 1445.0
                    rec = self._extract_match_record(arow, is_h, pre_elo=1445.0)
                    if rec:
                        self.team_history.setdefault(tm, []).append(rec)
                        if is_h:
                            self.team_home_history.setdefault(tm, []).append(rec)
                        else:
                            self.team_away_history.setdefault(tm, []).append(rec)
                        ew = self.team_ewma.setdefault(tm, self._default_ewma_state())
                        self._update_ewma_state(ew, rec, opp_elo=1420.0)
                        self.aux_teams_seeded.add(tm)

        all_match_features = []
        last_seen_season = None

        for i in range(len(df)):
            row = df.iloc[i]
            ht = row.get('HomeTeam')
            at = row.get('AwayTeam')
            m_date = pd.to_datetime(row.get('Date'))
            season = str(row.get('Season', ''))

            # Yeni sezon geçişinde FiveThirtyEight tarzı %15 ortalamaya dönüş (yaz transferi etkisi)
            if season and last_seen_season is not None and season != last_seen_season:
                for t in self.running_elos:
                    self.running_elos[t] = 0.85 * self.running_elos[t] + 0.15 * 1500.0
            if season:
                last_seen_season = season

            h_hist = self.team_history.setdefault(ht, [])
            a_hist = self.team_history.setdefault(at, [])
            h_home = self.team_home_history.setdefault(ht, [])
            a_away = self.team_away_history.setdefault(at, [])
            h_ew = self.team_ewma.setdefault(ht, self._default_ewma_state())
            a_ew = self.team_ewma.setdefault(at, self._default_ewma_state())

            h2h_key = (min(str(ht), str(at)), max(str(ht), str(at)))
            h2h_list = self.h2h_history.get(h2h_key, [])

            h_elo = self.running_elos.setdefault(ht, 1465.0 if len(h_hist) == 0 else 1500.0)
            a_elo = self.running_elos.setdefault(at, 1465.0 if len(a_hist) == 0 else 1500.0)

            h_top_cnt = self.top_flight_counts.get(ht, 0)
            a_top_cnt = self.top_flight_counts.get(at, 0)
            feat = self._compute_features_from_state(
                ht, at, m_date, season,
                h_hist, a_hist, h_home, a_away,
                h2h_list, h_elo, a_elo, h_ew, a_ew,
                h_aux_share=max(0.0, 1.0 - h_top_cnt / 10.0) if ht in self.aux_teams_seeded and h_top_cnt < 10 else 0.0,
                a_aux_share=max(0.0, 1.0 - a_top_cnt / 10.0) if at in self.aux_teams_seeded and a_top_cnt < 10 else 0.0,
            )
            all_match_features.append(feat)

            # Maç tamamlandıysa canlı durumu güncelle (Gelecek satır sızıntısı sıfır!)
            hg = row.get('FTHG')
            ag = row.get('FTAG')
            if pd.notna(hg) and pd.notna(ag):
                self.top_flight_counts[ht] = h_top_cnt + 1
                self.top_flight_counts[at] = a_top_cnt + 1
                rec_h = self._extract_match_record(row, True, pre_elo=h_elo)
                rec_a = self._extract_match_record(row, False, pre_elo=a_elo)
                if rec_h:
                    h_hist.append(rec_h)
                    h_home.append(rec_h)
                    self._update_ewma_state(h_ew, rec_h, opp_elo=a_elo)
                if rec_a:
                    a_hist.append(rec_a)
                    a_away.append(rec_a)
                    self._update_ewma_state(a_ew, rec_a, opp_elo=h_elo)

                self.h2h_history.setdefault(h2h_key, []).append(
                    {'HomeTeam': ht, 'AwayTeam': at, 'FTHG': float(hg), 'FTAG': float(ag)}
                )

                # Otokorelasyon düzeltmeli (FiveThirtyEight margin-of-victory) Elo güncellemesi
                home_elo_adj = h_elo + 55.0
                exp_home = 1.0 / (1.0 + 10.0 ** ((a_elo - home_elo_adj) / 400.0))
                act_h = 1.0 if hg > ag else (0.5 if hg == ag else 0.0)
                g_diff = abs(float(hg) - float(ag))
                if g_diff == 0:
                    mov_mult = 1.0
                else:
                    elo_winner_diff = (home_elo_adj - a_elo) if hg > ag else (a_elo - home_elo_adj)
                    mov_mult = np.log(g_diff + 1.0) * (2.2 / (max(elo_winner_diff * 0.001 + 2.2, 0.5)))
                k_val = 22.0 * mov_mult
                delta = k_val * (act_h - exp_home)
                self.running_elos[ht] = h_elo + delta
                self.running_elos[at] = a_elo - delta

        feat_df = pd.DataFrame(all_match_features)
        combined_df = pd.concat([df.reset_index(drop=True), feat_df], axis=1)

        state = {
            'team_history': self.team_history,
            'team_home_history': self.team_home_history,
            'team_away_history': self.team_away_history,
            'h2h_history': self.h2h_history,
            'running_elos': self.running_elos,
            'team_ewma': self.team_ewma,
            'top_flight_counts': self.top_flight_counts,
            'aux_teams_seeded': self.aux_teams_seeded,
        }

        if cache_path:
            cache_dir = os.path.dirname(cache_path)
            if cache_dir:
                os.makedirs(cache_dir, exist_ok=True)
            temp_path = f"{cache_path}.tmp"
            pd.to_pickle({'fingerprint': fingerprint, 'data': combined_df, 'state': state}, temp_path)
            os.replace(temp_path, cache_path)

        return combined_df, state

    def create_all_features(self, match_index):
        """Geriye dönük uyumluluk: tek maç indeksinin özelliklerini DataFrame olarak döndürür."""
        feat_df, _ = self.create_features(self.df)
        prefixes = ('home_', 'away_', 'elo_', 'h2h_', 'diff_')
        match_features = {
            c: feat_df.iloc[match_index][c]
            for c in feat_df.columns
            if c.startswith(prefixes)
        }
        return pd.DataFrame([match_features])

    def get_current_features_for_match(
        self,
        home_team,
        away_team,
        team_stats=None,
        match_date=None,
        market_odds=None,
    ):
        """
        Gelecek maç için eğitim şemasıyla birebir aynı özellikleri O(1) sürede üretir.
        Bahis oranı girilse de girilmese de özellik vektörü %100 saf futbol verisidir (sahte oran sapması sıfır).
        """
        del team_stats, market_odds

        if not self.team_history:
            self.create_features(self.df)

        if match_date is None:
            valid_dates = pd.to_datetime(self.df.get('Date'), errors='coerce')
            latest_date = valid_dates.max() if valid_dates is not None else pd.NaT
            match_date = (
                latest_date + timedelta(days=7)
                if pd.notna(latest_date)
                else pd.Timestamp.now().normalize()
            )

        current_season = ''
        if 'Season' in self.df.columns and self.df['Season'].notna().any():
            current_season = sorted(self.df['Season'].dropna().astype(str).unique())[-1]

        h_hist = self.team_history.get(home_team, [])
        a_hist = self.team_history.get(away_team, [])
        h_home = self.team_home_history.get(home_team, [])
        a_away = self.team_away_history.get(away_team, [])
        h_ew = self.team_ewma.get(home_team, self._default_ewma_state())
        a_ew = self.team_ewma.get(away_team, self._default_ewma_state())

        h2h_key = (min(str(home_team), str(away_team)), max(str(home_team), str(away_team)))
        h2h_list = self.h2h_history.get(h2h_key, [])

        h_elo = self.running_elos.get(home_team, 1465.0 if not h_hist else 1500.0)
        a_elo = self.running_elos.get(away_team, 1465.0 if not a_hist else 1500.0)

        h_top_cnt = self.top_flight_counts.get(home_team, 0)
        a_top_cnt = self.top_flight_counts.get(away_team, 0)
        features = self._compute_features_from_state(
            home_team, away_team, pd.to_datetime(match_date), current_season,
            h_hist, a_hist, h_home, a_away,
            h2h_list, h_elo, a_elo, h_ew, a_ew,
            h_aux_share=max(0.0, 1.0 - h_top_cnt / 10.0) if home_team in self.aux_teams_seeded and h_top_cnt < 10 else 0.0,
            a_aux_share=max(0.0, 1.0 - a_top_cnt / 10.0) if away_team in self.aux_teams_seeded and a_top_cnt < 10 else 0.0,
        )

        # Arayüz gösterimi için O(1) son 5 maç özeti (DataFrame taraması yerine doğrudan h_hist[-5:])
        for role, hist in (('home', h_hist), ('away', a_hist)):
            tail5 = hist[-5:]
            features[f'display_{role}_last5_points'] = float(sum(m['points'] for m in tail5))
            features[f'display_{role}_last5_scored'] = float(sum(m['goals_for'] for m in tail5))
            features[f'display_{role}_last5_conceded'] = float(sum(m['goals_against'] for m in tail5))

        return features
