import os
import tempfile
import unittest

import numpy as np
import pandas as pd

from data_loader import DataLoader
from datamb_loader import DataMBTacticalLoader
from feature_engineering import UltimateFeatureEngineering
from ml_models import HybridEnsembleModel
from models import FootballModels
from risk_analysis import MonteCarloSimulation


def make_matches(n_matches=120):
    teams = ('Alpha', 'Bravo', 'Charlie', 'Delta')
    rows = []
    start = pd.Timestamp('2023-08-01')
    for index in range(n_matches):
        home = teams[index % len(teams)]
        away = teams[(index + 1 + index // len(teams)) % len(teams)]
        if home == away:
            away = teams[(teams.index(home) + 1) % len(teams)]
        home_goals = (index * 3 + 1) % 4
        away_goals = (index * 2) % 3
        rows.append({
            'Div': 'TST',
            'Season': f"202{3 + index // 40}-202{4 + index // 40}",
            'Date': start + pd.Timedelta(days=index * 3),
            'HomeTeam': home,
            'AwayTeam': away,
            'FTHG': home_goals,
            'FTAG': away_goals,
            'FTR': (
                'H' if home_goals > away_goals
                else 'A' if home_goals < away_goals
                else 'D'
            ),
        })
    return pd.DataFrame(rows)


class DataAndFeatureTests(unittest.TestCase):
    def test_latest_season_team_filter(self):
        frame = pd.DataFrame({
            'Season': ['2024-2025', '2025-2026'],
            'HomeTeam': ['Old Club', 'Current A'],
            'AwayTeam': ['Current A', 'Current B'],
        })
        self.assertEqual(
            DataLoader.get_latest_season_teams(frame),
            ['Current A', 'Current B'],
        )

    def test_live_feature_schema_matches_training_schema_and_is_pure_football(self):
        frame = make_matches(40)
        engineer = UltimateFeatureEngineering(frame)
        training = engineer.create_all_features(len(frame) - 1).iloc[0]
        live_no_odds = engineer.get_current_features_for_match('Alpha', 'Bravo')
        live_with_odds = engineer.get_current_features_for_match(
            'Alpha', 'Bravo', market_odds={'B365H': 1.25, 'B365D': 6.0, 'B365A': 12.0}
        )

        prefixes = ('home_', 'away_', 'elo_', 'h2h_', 'diff_')
        training_keys = {
            key.lower()
            for key, value in training.items()
            if key.lower().startswith(prefixes)
            and isinstance(value, (int, float, np.number))
        }
        live_keys = {
            key.lower()
            for key, value in live_no_odds.items()
            if key.lower().startswith(prefixes)
            and isinstance(value, (int, float, np.number))
        }
        self.assertEqual(training_keys, live_keys)
        self.assertGreater(len(training_keys), 55)
        self.assertIn('home_rest_days', live_no_odds)
        self.assertIn('away_matches_last_14', live_no_odds)
        self.assertIn('diff_adj_net_rating', live_no_odds)
        # Oran girilip girilmemesi saf futbol özelliklerini değiştirmemeli (sahte oran sapması sıfır)
        for k in training_keys:
            self.assertAlmostEqual(live_no_odds[k], live_with_odds[k], places=12)

    def test_stateful_feature_cache_restores_history_without_recomputing(self):
        frame = make_matches(50)
        with tempfile.TemporaryDirectory() as tmp:
            cache_file = os.path.join(tmp, 'tst_features.pkl')
            eng1 = UltimateFeatureEngineering(frame)
            eng1.create_features(frame, cache_path=cache_file)
            f1 = eng1.get_current_features_for_match('Alpha', 'Bravo')

            eng2 = UltimateFeatureEngineering(frame)
            eng2.create_features(frame, cache_path=cache_file)
            self.assertTrue(bool(eng2.team_history))
            self.assertTrue(bool(eng2.team_ewma))
            f2 = eng2.get_current_features_for_match('Alpha', 'Bravo')
            self.assertEqual(f1, f2)

    def test_lower_division_history_only_tops_up_new_team(self):
        top_flight = make_matches(20)
        top_flight = top_flight[~top_flight['HomeTeam'].eq('Promoted')].copy()
        auxiliary = pd.DataFrame([
            {
                'Season': '2023-2024',
                'Date': pd.Timestamp('2024-04-01') + pd.Timedelta(days=i * 7),
                'HomeTeam': 'Promoted' if i % 2 == 0 else 'Lower',
                'AwayTeam': 'Lower' if i % 2 == 0 else 'Promoted',
                'FTHG': 2,
                'FTAG': 1,
            }
            for i in range(8)
        ])
        engineer = UltimateFeatureEngineering(top_flight, auxiliary_df=auxiliary)
        features = engineer.get_current_features_for_match(
            'Promoted', 'Alpha', match_date=pd.Timestamp('2025-08-01')
        )
        self.assertGreater(features['home_promoted_prior_share'], 0)
        self.assertEqual(features['away_promoted_prior_share'], 0)


class ProbabilityModelTests(unittest.TestCase):
    def test_home_advantage_is_not_applied_twice(self):
        frame = pd.DataFrame([
            {'HomeTeam': 'A', 'AwayTeam': 'B', 'FTHG': 2, 'FTAG': 1},
            {'HomeTeam': 'B', 'AwayTeam': 'A', 'FTHG': 2, 'FTAG': 1},
        ] * 20)
        model = FootballModels()
        stats, home_average, away_average = model.get_attack_defense_rates(frame)
        probabilities = model.calculate_match_probabilities(
            'A', 'B', stats, home_average, away_average
        )
        self.assertAlmostEqual(probabilities['HomeXG'], 2.0, places=6)
        self.assertAlmostEqual(probabilities['AwayXG'], 1.0, places=6)
        self.assertAlmostEqual(probabilities['ProbMatrix'].sum(), 1.0, places=10)

    def test_shin_devigging_removes_favorite_longshot_bias(self):
        # 1.40 - 4.80 - 8.50 (%104.0 overround)
        shin = FootballModels.shin_probabilities_from_odds(1.40, 4.80, 8.50)
        naive = np.array([1 / 1.40, 1 / 4.80, 1 / 8.50])
        naive /= naive.sum()
        self.assertAlmostEqual(float(shin.sum()), 1.0, places=9)
        # Shin yöntemi ağır favoriye naif yönteme kıyasla biraz daha yüksek, sürprize daha düşük olasılık verir
        self.assertGreater(shin[0], naive[0])
        self.assertLess(shin[2], naive[2])

    def test_fast_dixon_coles_mle_converges(self):
        frame = make_matches(120)
        model = FootballModels()
        dc = model.fit_dixon_coles_mle(frame, xi=0.003, fit_rho=True)
        self.assertTrue(dc['success'])
        probs = model.calculate_match_probabilities_dc('Alpha', 'Bravo', dc)
        self.assertAlmostEqual(probs['ProbMatrix'].sum(), 1.0, places=10)

    def test_adjusted_matrix_matches_ensemble_marginals(self):
        model = FootballModels()
        matrix = np.full((4, 4), 1 / 16)
        target = {'HomeWin': 0.55, 'Draw': 0.25, 'AwayWin': 0.20}
        adjusted = model.adjust_matrix_to_probs(matrix, target)
        self.assertAlmostEqual(np.tril(adjusted, -1).sum(), 0.55)
        self.assertAlmostEqual(np.diag(adjusted).sum(), 0.25)
        self.assertAlmostEqual(np.triu(adjusted, 1).sum(), 0.20)

    def test_blend_score_matrix_isolates_other_to_4plus_cells(self):
        base = np.full((6, 6), 1.0 / 36.0)
        ml_scores = {f"{h}-{a}": 0.05 for h in range(4) for a in range(4)}  # 16 * 0.05 = 0.80
        ml_scores['Other'] = 0.20
        blended = HybridEnsembleModel.blend_score_matrix(base, ml_scores, alpha=1.0)
        self.assertAlmostEqual(float(blended.sum()), 1.0, places=10)
        self.assertAlmostEqual(float(blended[0, 0]), 0.05, places=10)
        self.assertAlmostEqual(float(blended[:4, :4].sum()), 0.80, places=10)


class DataMBLockAndMLTests(unittest.TestCase):
    def test_datamb_blocks_cross_league_false_positives(self):
        dmb = DataMBTacticalLoader()
        self.assertIsNone(dmb.match_team_name('Gaziantep', league_code='T1'))
        self.assertIsNone(dmb.match_team_name('Rangers', league_code='SC0'))
        self.assertIsNone(dmb.match_team_name('Aris', league_code='G1'))
        self.assertIsNone(dmb.calculate_match_tactical_impact('Galatasaray', 'Gaziantep', league_code='T1'))
        if not dmb._data.empty:
            self.assertEqual(dmb.match_team_name('Nijmegen', league_code='N1'), 'NEC')
            self.assertEqual(dmb.match_team_name('Sp Lisbon', league_code='P1'), 'Sporting CP')

    def test_no_value_bet_does_not_simulate_forced_losses(self):
        simulation = MonteCarloSimulation(num_simulations=100, random_seed=1)
        result = simulation.simulate_betting_strategy(
            0.5, 0.3, 0.2, odds_home=1.9, odds_draw=3.0, odds_away=4.0, n_bets=20
        )
        self.assertFalse(result['Has_Value_Bet'])
        self.assertEqual(result['Expected_Final_Bankroll'], 1000.0)

    def test_ml_training_and_live_prediction_share_schema_with_market_cap(self):
        frame = make_matches(120)
        engineer = UltimateFeatureEngineering(frame)
        featured, _ = engineer.create_features(frame)
        model = HybridEnsembleModel(model_dir=None)
        model.train(featured, 'TST', persist=False, validate=True)

        live = engineer.get_current_features_for_match('Alpha', 'Bravo')
        probabilities = model.predict_probs(live, 'TST')
        self.assertAlmostEqual(sum(probabilities.values()), 1.0, places=6)
        self.assertLessEqual(model.get_market_alpha('TST'), HybridEnsembleModel.MAX_MARKET_ALPHA)

        market = model.market_probabilities_from_odds(2.0, 3.5, 4.0)
        combined = model.combine_with_market(probabilities, market, alpha=0.90)
        # 0.90 verilse dahi MAX_MARKET_ALPHA (0.35) tavanına kırpılmalı
        expected_h = 0.65 * probabilities['HomeWin'] + 0.35 * market['HomeWin']
        self.assertAlmostEqual(combined['HomeWin'], expected_h / sum(0.65 * probabilities[k] + 0.35 * market[k] for k in model.RESULT_KEYS), places=6)

        live.pop('home_form_5')
        with self.assertRaises(ValueError):
            model.predict_probs(live, 'TST')

    def test_two_way_shin_and_joint_matrix_raking(self):
        shin_ou = FootballModels.shin_probabilities_two_way(1.80, 2.00)
        self.assertIsNotNone(shin_ou)
        self.assertAlmostEqual(float(shin_ou.sum()), 1.0, places=9)
        self.assertGreater(shin_ou[0], shin_ou[1])

        fm = FootballModels()
        base = fm.probabilities_from_expected_goals(1.55, 1.25, rho=-0.06)['ProbMatrix']
        target_1x2 = {'HomeWin': 0.50, 'Draw': 0.26, 'AwayWin': 0.24}
        raked = fm.adjust_matrix_to_probs(base, target_1x2, target_over25=0.62)
        grid = np.indices(raked.shape)
        self.assertAlmostEqual(float(raked.sum()), 1.0, places=9)
        self.assertAlmostEqual(float(np.tril(raked, -1).sum()), 0.50, places=6)
        self.assertAlmostEqual(float(np.diag(raked).sum()), 0.26, places=6)
        self.assertAlmostEqual(float(np.triu(raked, 1).sum()), 0.24, places=6)
        self.assertAlmostEqual(float(raked[(grid[0] + grid[1]) >= 3].sum()), 0.62, places=2)

    def test_betfair_priority_and_suspicious_trap_detector(self):
        row = pd.Series({
            'B365H': 2.10, 'B365D': 3.40, 'B365A': 3.50,
            'BFEH': 2.38, 'BFED': 3.55, 'BFEA': 3.30,
            'B365>2.5': 1.90, 'B365<2.5': 1.95,
            'BFE>2.5': 1.88, 'BFE<2.5': 2.08,
        })
        d1 = HybridEnsembleModel.sharp_1x2_details_from_row(row)
        dou = HybridEnsembleModel.sharp_over25_details_from_row(row)
        self.assertEqual(d1['sharp_source'], 'Betfair')
        self.assertEqual(dou['sharp_ou25_source'], 'Betfair')

        # Betfair olasılığı büronun 4+ puan altındaysa ters para girişi (şüpheli tuzak) yakalanmalı
        trap_sig = FootballModels.assess_market_signal(
            pure_prob=0.52,
            final_prob=0.50,
            playable_odd=2.10,
            sharp_prob=float(d1['sharp_probs'][0]),
            bfe_prob=float(d1['bfe_probs'][0]),
            book_prob=float(d1['b365_probs'][0]),
            market_type='1X2',
        )
        self.assertTrue(trap_sig['is_suspicious_trap'])

        # Borsa ile uyumlu makul +EV seçim temiz geçmeli
        clean_sig = FootballModels.assess_market_signal(
            pure_prob=0.56,
            final_prob=0.55,
            playable_odd=1.95,
            sharp_prob=0.53,
            bfe_prob=0.53,
            book_prob=0.51,
            market_type='OU25',
        )
        self.assertFalse(clean_sig['is_suspicious_trap'])
        self.assertTrue(clean_sig['sharp_confirmed'])

    def test_over25_ml_training_and_market_cap(self):
        frame = make_matches(140)
        engineer = UltimateFeatureEngineering(frame)
        featured, _ = engineer.create_features(frame)
        model = HybridEnsembleModel(model_dir=None)
        model.train(featured, 'TST', persist=False, validate=True)

        live = engineer.get_current_features_for_match('Alpha', 'Bravo')
        p_o25 = model.predict_over25_prob(live, 'TST')
        self.assertIsNotNone(p_o25)
        self.assertGreater(p_o25, 0.01)
        self.assertLess(p_o25, 0.99)
        self.assertLessEqual(model.get_over25_market_alpha('TST'), HybridEnsembleModel.MAX_OVER25_MARKET_ALPHA)

        capped = model.combine_over25_with_market(0.60, 0.30, alpha=0.95)
        w_m = HybridEnsembleModel.MAX_OVER25_MARKET_ALPHA
        self.assertAlmostEqual(capped, (1.0 - w_m) * 0.60 + w_m * 0.30, places=6)

    def test_six_market_fair_odds_decisions(self):
        from prediction_service import PredictionService

        fm = FootballModels()
        dist = fm.probabilities_from_expected_goals(1.90, 1.35, rho=-0.05)
        mat = dist['ProbMatrix']
        grid = np.indices(mat.shape)
        tot = grid[0] + grid[1]

        o15 = float(mat[tot >= 2].sum())
        o25 = float(mat[tot >= 3].sum())
        btts = float(mat[(grid[0] >= 1) & (grid[1] >= 1)].sum())
        btts_o25 = float(mat[(grid[0] >= 1) & (grid[1] >= 1) & (tot >= 3)].sum())
        ms1_o25 = float(mat[(grid[0] > grid[1]) & (tot >= 3)].sum())
        ms2_o25 = float(mat[(grid[0] < grid[1]) & (tot >= 3)].sum())

        rows = PredictionService.build_six_market_decisions(
            final_probs={'HomeWin': dist['HomeWin'], 'Draw': dist['Draw'], 'AwayWin': dist['AwayWin']},
            over15_prob=o15,
            over25_prob=o25,
            btts_prob=btts,
            btts_and_over25_prob=btts_o25,
            ms1_and_over25_prob=ms1_o25,
            ms2_and_over25_prob=ms2_o25,
        )
        self.assertEqual(len(rows), 13)
        expected_picks = [
            'MS 1', 'MS X', 'MS 2',
            'MS 1.5 Üst', 'MS 1.5 Alt',
            'MS 2.5 Üst', 'MS 2.5 Alt',
            'MS KG Var', 'MS KG Yok',
            '2.5 Üst & KG Var',
            'MS 1 & 2.5 Üst', 'MS X & 2.5 Üst', 'MS 2 & 2.5 Üst',
        ]
        self.assertEqual([r['pick'] for r in rows], expected_picks)
        self.assertGreaterEqual(o15, o25)
        self.assertLessEqual(btts_o25, min(o25, btts) + 1e-9)
        self.assertAlmostEqual(sum(r['prob'] for r in rows if r['group'] == 6), o25, places=6)
        for r in rows:
            self.assertIn(r['action'], ('OYNA', 'ORANA GÖRE', 'OYNAMA'))
            self.assertGreaterEqual(r['min_value_odd'], r['fair_odd'])


if __name__ == '__main__':
    unittest.main()
