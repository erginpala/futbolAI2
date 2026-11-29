import numpy as np

from data_loader import DataLoader
from feature_engineering import UltimateFeatureEngineering
from ml_models import HybridEnsembleModel
from models import FootballModels

RESULT_KEYS = ('HomeWin', 'Draw', 'AwayWin')


def _actual_result_index(home_goals, away_goals):
    if home_goals > away_goals:
        return 0
    if home_goals < away_goals:
        return 2
    return 1


def _new_metrics(include_scores=True):
    return {
        'total': 0,
        'correct_1x2': 0,
        'log_loss_sum': 0.0,
        'brier_sum': 0.0,
        'include_scores': include_scores,
        'correct_score_top1': 0,
        'correct_score_top3': 0,
        'correct_score_top5': 0,
        'over25_count': 0,
        'correct_over25': 0,
        'brier_over25_sum': 0.0,
        'correct_over35': 0,
        'correct_btts': 0,
        'brier_btts_sum': 0.0,
    }


def _update_metrics(
    accumulator,
    probabilities,
    actual_result,
    probability_matrix=None,
    actual_score=None,
    standalone_over25_prob=None,
):
    vector = np.asarray([probabilities[key] for key in RESULT_KEYS], dtype=float)
    vector = np.clip(vector, 1e-12, 1.0)
    vector = vector / vector.sum()
    target = np.eye(3)[actual_result]

    accumulator['total'] += 1
    accumulator['correct_1x2'] += int(np.argmax(vector) == actual_result)
    accumulator['log_loss_sum'] -= float(np.log(vector[actual_result]))
    accumulator['brier_sum'] += float(np.sum((vector - target) ** 2))

    if actual_score is not None and standalone_over25_prob is not None and probability_matrix is None:
        hg, ag = map(int, actual_score)
        actual_o25 = 1.0 if (hg + ag) >= 3 else 0.0
        accumulator['over25_count'] += 1
        accumulator['correct_over25'] += int((float(standalone_over25_prob) >= 0.50) == (actual_o25 == 1.0))
        accumulator['brier_over25_sum'] += float((float(standalone_over25_prob) - actual_o25) ** 2)
        return

    if probability_matrix is None or actual_score is None:
        return

    home_goals, away_goals = map(int, actual_score)

    grid_indices = np.indices(probability_matrix.shape)
    total_goals_grid = grid_indices[0] + grid_indices[1]
    over25_prob = float(probability_matrix[total_goals_grid >= 3].sum())
    over35_prob = float(probability_matrix[total_goals_grid >= 4].sum())
    btts_prob = float(probability_matrix[(grid_indices[0] >= 1) & (grid_indices[1] >= 1)].sum())

    actual_total = home_goals + away_goals
    actual_o25 = 1.0 if actual_total >= 3 else 0.0
    actual_o35 = 1.0 if actual_total >= 4 else 0.0
    actual_btts = 1.0 if (home_goals >= 1 and away_goals >= 1) else 0.0

    accumulator['over25_count'] += 1
    accumulator['correct_over25'] += int((over25_prob >= 0.50) == (actual_o25 == 1.0))
    accumulator['brier_over25_sum'] += float((over25_prob - actual_o25) ** 2)
    accumulator['correct_over35'] += int((over35_prob >= 0.50) == (actual_o35 == 1.0))
    accumulator['correct_btts'] += int((btts_prob >= 0.50) == (actual_btts == 1.0))
    accumulator['brier_btts_sum'] += float((btts_prob - actual_btts) ** 2)

    if home_goals >= probability_matrix.shape[0] or away_goals >= probability_matrix.shape[1]:
        return

    actual_flat_index = home_goals * probability_matrix.shape[1] + away_goals
    ranked = np.argsort(probability_matrix.ravel())[::-1]
    accumulator['correct_score_top1'] += int(actual_flat_index in ranked[:1])
    accumulator['correct_score_top3'] += int(actual_flat_index in ranked[:3])
    accumulator['correct_score_top5'] += int(actual_flat_index in ranked[:5])


def _finalize_metrics(accumulator):
    total = accumulator['total']
    if total == 0:
        return {'Total_Test_Matches': 0}

    result = {
        'Total_Test_Matches': int(total),
        'Correct_1X2': int(accumulator['correct_1x2']),
        'Result_Accuracy': accumulator['correct_1x2'] / total,
        'Log_Loss': accumulator['log_loss_sum'] / total,
        'Brier_Score': accumulator['brier_sum'] / total,
    }
    if accumulator['include_scores']:
        o25_denom = max(1, accumulator['over25_count'])
        result.update({
            'Correct_Scores': int(accumulator['correct_score_top1']),
            'Score_Accuracy': accumulator['correct_score_top1'] / total,
            'Correct_Scores_Top3': int(accumulator['correct_score_top3']),
            'Score_Accuracy_Top3': accumulator['correct_score_top3'] / total,
            'Correct_Scores_Top5': int(accumulator['correct_score_top5']),
            'Score_Accuracy_Top5': accumulator['correct_score_top5'] / total,
            'Over25_Accuracy': accumulator['correct_over25'] / o25_denom,
            'Over25_Brier': accumulator['brier_over25_sum'] / o25_denom,
            'Over35_Accuracy': accumulator['correct_over35'] / total,
            'BTTS_Accuracy': accumulator['correct_btts'] / total,
            'BTTS_Brier': accumulator['brier_btts_sum'] / total,
        })
    elif accumulator['over25_count'] > 0:
        o25_denom = accumulator['over25_count']
        result.update({
            'Over25_Matches': int(o25_denom),
            'Over25_Accuracy': accumulator['correct_over25'] / o25_denom,
            'Over25_Brier': accumulator['brier_over25_sum'] / o25_denom,
        })
    return result


def _new_roi_bucket():
    return {
        'bets': 0,
        'wins': 0,
        'odds_sum': 0.0,
        'flat_profit': 0.0,
        'peak_profit': 0.0,
        'max_drawdown': 0.0,
        'kelly_bankroll': 100.0,
        'filtered_traps': 0,
    }


def _record_bet(bucket, won: bool, odd: float, kelly_frac: float = 0.01):
    bucket['bets'] += 1
    bucket['odds_sum'] += float(odd)
    if won:
        bucket['wins'] += 1
        pnl = float(odd) - 1.0
    else:
        pnl = -1.0
    bucket['flat_profit'] += pnl
    if bucket['flat_profit'] > bucket['peak_profit']:
        bucket['peak_profit'] = bucket['flat_profit']
    dd = bucket['peak_profit'] - bucket['flat_profit']
    if dd > bucket['max_drawdown']:
        bucket['max_drawdown'] = dd

    stake = bucket['kelly_bankroll'] * float(np.clip(kelly_frac, 0.0, 0.05))
    if won:
        bucket['kelly_bankroll'] += stake * (float(odd) - 1.0)
    else:
        bucket['kelly_bankroll'] -= stake


def _finalize_roi_bucket(bucket):
    bets = int(bucket['bets'])
    if bets == 0:
        return {
            'Bets': 0,
            'Wins': 0,
            'Hit_Rate': 0.0,
            'Avg_Odds': 0.0,
            'Flat_Profit_Units': 0.0,
            'Flat_ROI_Pct': 0.0,
            'Max_Drawdown_Units': 0.0,
            'Kelly_Final_Bankroll_100': round(float(bucket['kelly_bankroll']), 2),
            'Filtered_Traps': int(bucket['filtered_traps']),
        }
    return {
        'Bets': bets,
        'Wins': int(bucket['wins']),
        'Hit_Rate': round(bucket['wins'] / bets, 4),
        'Avg_Odds': round(bucket['odds_sum'] / bets, 3),
        'Flat_Profit_Units': round(float(bucket['flat_profit']), 2),
        'Flat_ROI_Pct': round((bucket['flat_profit'] / bets) * 100.0, 2),
        'Max_Drawdown_Units': round(float(bucket['max_drawdown']), 2),
        'Kelly_Final_Bankroll_100': round(float(bucket['kelly_bankroll']), 2),
        'Filtered_Traps': int(bucket['filtered_traps']),
    }


def evaluate_score_accuracy(
    league_code: str = "E0",
    n_seasons: int = 7,
    include_dixon_coles: bool = True,
    ml_feature_seasons: int = 7,
    test_season: str | None = None,
    min_ev: float = 0.03,
) -> dict:
    """
    Dokunulmamış test sezonunda:
    - Baseline (Zaman ağırlıklı Poisson)
    - DixonColes_MLE (Zaman ağırlıklı Dixon-Coles MLE)
    - Hybrid_NoMarket (%100 bahis oransız Saf Futbol ML + 2.5 A/Ü ML + Dixon-Coles MLE)
    - Hybrid (Saf Hibrit + Betfair/Shin sönümlemeli 1X2 & 2.5 Alt/Üst)
    - Market_B365 (Piyasa 1X2 ve 2.5 Alt/Üst referansı)
    - ROI_Simulation (Gerçek geçmiş oranlarla Kör Favori vs Tuzak-Filtreli +EV Kasa Testi)
    modellerini karşılaştırır.
    """
    loader = DataLoader(n_seasons=n_seasons)
    df = loader.load_league_data(league_code)
    if df.empty:
        loader = DataLoader(n_seasons=max(n_seasons, len(loader.files)))
        df = loader.load_league_data(league_code)
    if df.empty or 'Season' not in df.columns:
        print(f"Veri bulunamadı veya Season alanı yok: {league_code}")
        return {}

    seasons = sorted(df['Season'].astype(str).unique())
    if len(seasons) < 2:
        print("Backtest için en az iki sezon gerekli.")
        return {}

    target_test_season = test_season if (test_season and test_season in seasons) else seasons[-1]
    train_mask = df['Season'].astype(str) < target_test_season
    test_mask = df['Season'].astype(str) == target_test_season
    train_df = df[train_mask].reset_index(drop=True)
    test_df = df[test_mask].reset_index(drop=True)

    if train_df.empty or test_df.empty:
        print("Eğitim veya test seti boş.")
        return {}

    football = FootballModels()
    stats, home_avg, away_avg = football.get_attack_defense_rates(train_df)
    dc_params = {'success': False}
    if include_dixon_coles:
        dc_params = football.fit_dixon_coles_mle(train_df, xi=0.003, fit_rho=True)
    dc_ok = bool(dc_params.get('success', False))
    dc_rho = float(dc_params['rho']) if dc_ok else -0.08

    selected_ml_seasons = seasons[-max(2, int(ml_feature_seasons)) :]
    ml_source = df[df['Season'].astype(str).isin(selected_ml_seasons)].reset_index(drop=True)
    auxiliary_source = loader.load_related_division_data(league_code)
    if not auxiliary_source.empty and 'Season' in auxiliary_source.columns:
        auxiliary_source = auxiliary_source[
            auxiliary_source['Season'].astype(str).isin(selected_ml_seasons)
        ].reset_index(drop=True)

    ml_train_mask = ml_source['Season'].astype(str) < target_test_season
    ml_test_mask = ml_source['Season'].astype(str) == target_test_season
    feature_engineer = UltimateFeatureEngineering(ml_source, auxiliary_df=auxiliary_source)
    feature_cache = f"models_cache/{league_code}_backtest_features_v10.pkl"
    featured_df, _ = feature_engineer.create_features(ml_source, cache_path=feature_cache)
    featured_train = featured_df[ml_train_mask.to_numpy()].reset_index(drop=True)
    featured_test = featured_df[ml_test_mask.to_numpy()].reset_index(drop=True)

    ml_model = HybridEnsembleModel(model_dir=None)
    ml_error = None
    blend_alpha = 0.0
    market_alpha = 0.0
    goal_blend_alpha = 0.0
    score_blend_alpha = 0.0
    over25_blend_alpha = 0.0
    over25_market_alpha = 0.0
    try:
        ml_model.train(featured_train, league_code, persist=False, validate=True)
        blend_alpha = ml_model.get_blend_alpha(league_code)
        market_alpha = ml_model.get_market_alpha(league_code)
        goal_blend_alpha = ml_model.get_goal_blend_alpha(league_code)
        score_blend_alpha = ml_model.get_score_blend_alpha(league_code)
        over25_blend_alpha = ml_model.get_over25_blend_alpha(league_code)
        over25_market_alpha = ml_model.get_over25_market_alpha(league_code)
    except Exception as error:
        ml_error = str(error)
        print(f"[ML] Backtest modeli eğitilemedi: {error}")

    ml_test_probabilities = []
    ml_goal_expectations = []
    ml_score_predictions = []
    ml_over25_predictions = []
    if ml_error is None:
        test_records = featured_test.to_dict(orient='records')
        try:
            ml_test_probabilities = ml_model.predict_probs_batch(test_records, league_code)
            ml_goal_expectations = ml_model.predict_goal_expectations_batch(test_records, league_code)
            ml_over25_predictions = ml_model.predict_over25_probs_batch(test_records, league_code)
            if score_blend_alpha > 0:
                ml_score_predictions = ml_model.predict_score_probs_batch(test_records, league_code)
        except ValueError as error:
            ml_error = str(error)
            print(f"[ML] Test özellikleri reddedildi: {error}")

    accumulators = {
        'Baseline': _new_metrics(),
        'Hybrid_NoMarket': _new_metrics(),
        'Hybrid': _new_metrics(),
        'Market_B365': _new_metrics(include_scores=False),
    }
    if include_dixon_coles:
        accumulators['DixonColes_MLE'] = _new_metrics()

    roi_blind_1x2 = _new_roi_bucket()
    roi_quant_1x2 = _new_roi_bucket()
    roi_quant_ou25 = _new_roi_bucket()
    roi_combined = _new_roi_bucket()
    roi_best_line = _new_roi_bucket()

    for position, match in featured_test.iterrows():
        hg_int, ag_int = int(match['FTHG']), int(match['FTAG'])
        actual_result = _actual_result_index(hg_int, ag_int)
        actual_score = (hg_int, ag_int)
        actual_is_over25 = (hg_int + ag_int) >= 3

        baseline = football.calculate_match_probabilities(
            match['HomeTeam'], match['AwayTeam'], stats, home_avg, away_avg, allow_unknown=True
        )
        if baseline is not None:
            _update_metrics(
                accumulators['Baseline'], baseline, actual_result, baseline['ProbMatrix'], actual_score
            )

        dc_probs = None
        if dc_ok:
            dc_probs = football.calculate_match_probabilities_dc(
                match['HomeTeam'], match['AwayTeam'], dc_params, max_goals=10
            )
            if dc_probs is not None:
                _update_metrics(
                    accumulators['DixonColes_MLE'], dc_probs, actual_result, dc_probs['ProbMatrix'], actual_score
                )

        primary_base = dc_probs if dc_probs is not None else baseline
        if primary_base is not None:
            ml_probs = ml_test_probabilities[position] if position < len(ml_test_probabilities) else None
            pure_probs = ml_model.combine_predictions(primary_base, ml_probs, alpha=blend_alpha)

            goal_prediction = ml_goal_expectations[position] if position < len(ml_goal_expectations) else None
            home_xg, away_xg = ml_model.blend_goal_expectations(
                primary_base, goal_prediction, alpha=goal_blend_alpha
            )
            goal_distribution = football.probabilities_from_expected_goals(
                home_xg, away_xg, rho=dc_rho, use_bivariate=False
            )
            raw_matrix = goal_distribution['ProbMatrix']
            if score_blend_alpha > 0 and position < len(ml_score_predictions):
                raw_matrix = ml_model.blend_score_matrix(
                    raw_matrix, ml_score_predictions[position], alpha=score_blend_alpha
                )

            pure_base_matrix = football.adjust_matrix_to_probs(raw_matrix, pure_probs)
            grid_idx = np.indices(pure_base_matrix.shape)
            base_o25 = float(pure_base_matrix[(grid_idx[0] + grid_idx[1]) >= 3].sum())
            ml_o25 = ml_over25_predictions[position] if position < len(ml_over25_predictions) else None
            pure_o25 = ml_model.combine_over25_predictions(base_o25, ml_o25, alpha=over25_blend_alpha)
            pure_matrix = football.adjust_matrix_to_probs(
                raw_matrix, pure_probs, target_over25=pure_o25
            )

            _update_metrics(
                accumulators['Hybrid_NoMarket'], pure_probs, actual_result, pure_matrix, actual_score
            )

            d_1x2 = HybridEnsembleModel.sharp_1x2_details_from_row(match)
            d_ou25 = HybridEnsembleModel.sharp_over25_details_from_row(match)

            sharp_1x2_dict = (
                dict(zip(RESULT_KEYS, d_1x2['sharp_probs']))
                if d_1x2['sharp_probs'] is not None
                else None
            )
            final_probs = ml_model.combine_with_market(pure_probs, sharp_1x2_dict, alpha=market_alpha)
            final_o25 = ml_model.combine_over25_with_market(
                pure_o25, d_ou25['sharp_over25_prob'], alpha=over25_market_alpha
            )
            final_matrix = football.adjust_matrix_to_probs(
                raw_matrix, final_probs, target_over25=final_o25
            )
            final_o25_consistent = float(final_matrix[(grid_idx[0] + grid_idx[1]) >= 3].sum())

            _update_metrics(
                accumulators['Hybrid'], final_probs, actual_result, final_matrix, actual_score
            )

            # Piyasa referansı (1X2 + Over 2.5)
            b365_ref = d_1x2['b365_probs'] if d_1x2['b365_probs'] is not None else d_1x2['sharp_probs']
            o25_ref = d_ou25['b365_over25_prob'] if d_ou25['b365_over25_prob'] is not None else d_ou25['sharp_over25_prob']
            if b365_ref is not None:
                _update_metrics(
                    accumulators['Market_B365'],
                    dict(zip(RESULT_KEYS, b365_ref)),
                    actual_result,
                    actual_score=actual_score,
                    standalone_over25_prob=o25_ref,
                )

            # ── GERÇEK GEÇMİŞ ORANLARLA WALK-FORWARD KASA / ROI SİMÜLASYONU ──
            playable_1x2 = d_1x2['playable_odds']
            if playable_1x2 is not None:
                p_vec = (final_probs['HomeWin'], final_probs['Draw'], final_probs['AwayWin'])
                pure_vec = (pure_probs['HomeWin'], pure_probs['Draw'], pure_probs['AwayWin'])
                sharp_vec = tuple(d_1x2['sharp_probs']) if d_1x2['sharp_probs'] is not None else (None, None, None)
                bfe_vec = tuple(d_1x2['bfe_probs']) if d_1x2['bfe_probs'] is not None else (None, None, None)
                b365_vec = tuple(d_1x2['b365_probs']) if d_1x2['b365_probs'] is not None else (None, None, None)

                # 1) Kör Favori (Oran/EV bakmadan en yüksek yüzdeli tarafa oynamak)
                fav_idx = int(np.argmax(p_vec))
                _record_bet(roi_blind_1x2, fav_idx == actual_result, playable_1x2[fav_idx], kelly_frac=0.01)

                # 2) Tuzak Filtreli Disiplinli 1X2 +EV
                sigs_1x2 = [
                    football.assess_market_signal(
                        pure_prob=pure_vec[i],
                        final_prob=p_vec[i],
                        playable_odd=playable_1x2[i],
                        sharp_prob=sharp_vec[i],
                        bfe_prob=bfe_vec[i],
                        book_prob=b365_vec[i],
                        market_type="1X2",
                    )
                    for i in range(3)
                ]
                best_i = int(np.argmax([s['ev'] for s in sigs_1x2]))
                best_sig = sigs_1x2[best_i]
                if best_sig['ev'] >= min_ev and best_sig['is_suspicious_trap']:
                    roi_quant_1x2['filtered_traps'] += 1
                    roi_combined['filtered_traps'] += 1
                elif (
                    min_ev <= best_sig['ev'] <= 0.22
                    and 1.45 <= playable_1x2[best_i] <= 3.50
                    and not best_sig['is_suspicious_trap']
                ):
                    k_frac = HybridEnsembleModel.kelly_criterion(p_vec[best_i], playable_1x2[best_i])
                    if k_frac > 0:
                        won_1x2 = best_i == actual_result
                        _record_bet(roi_quant_1x2, won_1x2, playable_1x2[best_i], kelly_frac=k_frac)
                        _record_bet(roi_combined, won_1x2, playable_1x2[best_i], kelly_frac=k_frac)
                        best_odd_1x2 = d_1x2['max_odds'][best_i] if d_1x2['max_odds'] is not None else playable_1x2[best_i]
                        _record_bet(roi_best_line, won_1x2, best_odd_1x2, kelly_frac=k_frac)

            playable_ou25 = d_ou25['playable_ou25_odds']
            if playable_ou25 is not None:
                ou_final = (final_o25_consistent, 1.0 - final_o25_consistent)
                ou_pure = (pure_o25, 1.0 - pure_o25)
                ou_sharp = (
                    (d_ou25['sharp_over25_prob'], 1.0 - d_ou25['sharp_over25_prob'])
                    if d_ou25['sharp_over25_prob'] is not None
                    else (None, None)
                )
                ou_bfe = (
                    (d_ou25['bfe_over25_prob'], 1.0 - d_ou25['bfe_over25_prob'])
                    if d_ou25['bfe_over25_prob'] is not None
                    else (None, None)
                )
                ou_book = (
                    (d_ou25['b365_over25_prob'], 1.0 - d_ou25['b365_over25_prob'])
                    if d_ou25['b365_over25_prob'] is not None
                    else (None, None)
                )
                sigs_ou = [
                    football.assess_market_signal(
                        pure_prob=ou_pure[i],
                        final_prob=ou_final[i],
                        playable_odd=playable_ou25[i],
                        sharp_prob=ou_sharp[i],
                        bfe_prob=ou_bfe[i],
                        book_prob=ou_book[i],
                        market_type="OU25",
                    )
                    for i in range(2)
                ]
                best_ou = int(np.argmax([s['ev'] for s in sigs_ou]))
                sig_o = sigs_ou[best_ou]
                if sig_o['ev'] >= min_ev and sig_o['is_suspicious_trap']:
                    roi_quant_ou25['filtered_traps'] += 1
                    roi_combined['filtered_traps'] += 1
                elif (
                    min_ev <= sig_o['ev'] <= 0.20
                    and 1.50 <= playable_ou25[best_ou] <= 2.75
                    and not sig_o['is_suspicious_trap']
                ):
                    k_ou = HybridEnsembleModel.kelly_criterion(ou_final[best_ou], playable_ou25[best_ou])
                    if k_ou > 0:
                        won_ou = actual_is_over25 if best_ou == 0 else (not actual_is_over25)
                        _record_bet(roi_quant_ou25, won_ou, playable_ou25[best_ou], kelly_frac=k_ou)
                        _record_bet(roi_combined, won_ou, playable_ou25[best_ou], kelly_frac=k_ou)
                        best_odd_ou = d_ou25['max_ou25_odds'][best_ou] if d_ou25['max_ou25_odds'] is not None else playable_ou25[best_ou]
                        _record_bet(roi_best_line, won_ou, best_odd_ou, kelly_frac=k_ou)

    roi_summary = {
        'Blind_Favorite_1X2': _finalize_roi_bucket(roi_blind_1x2),
        'Quant_1X2_EV': _finalize_roi_bucket(roi_quant_1x2),
        'Quant_OU25_EV': _finalize_roi_bucket(roi_quant_ou25),
        'Combined_Portfolio': _finalize_roi_bucket(roi_combined),
        'Best_Line_Portfolio': _finalize_roi_bucket(roi_best_line),
    }

    metrics = {
        'League': league_code,
        'Seasons_Used': seasons,
        'Train_Seasons': [s for s in seasons if s < target_test_season],
        'ML_Feature_Seasons': selected_ml_seasons,
        'Test_Season': target_test_season,
        'Total_Test_Fixtures': int(len(test_df)),
        'Unseen_Test_Teams': sorted(
            (set(test_df['HomeTeam']) | set(test_df['AwayTeam']))
            - (set(train_df['HomeTeam']) | set(train_df['AwayTeam']))
        ),
        'Baseline': _finalize_metrics(accumulators['Baseline']),
        'Hybrid_NoMarket': _finalize_metrics(accumulators['Hybrid_NoMarket']),
        'Hybrid': _finalize_metrics(accumulators['Hybrid']),
        'Market_B365': _finalize_metrics(accumulators['Market_B365']),
        'ROI_Simulation': roi_summary,
        'Hybrid_Validation': ml_model.metadata.get(league_code, {}).get('validation', {}),
        'Blend_Alpha': float(blend_alpha),
        'Market_Alpha': float(market_alpha),
        'Goal_Blend_Alpha': float(goal_blend_alpha),
        'Score_Blend_Alpha': float(score_blend_alpha),
        'Over25_Blend_Alpha': float(over25_blend_alpha),
        'Over25_Market_Alpha': float(over25_market_alpha),
        'ML_Error': ml_error,
    }
    if include_dixon_coles:
        metrics['DixonColes_MLE'] = _finalize_metrics(accumulators['DixonColes_MLE'])
        if dc_ok:
            metrics['DixonColes_MLE'].update({'rho': float(dc_params['rho']), 'xi': float(dc_params['xi'])})

    print(f"\nLig: {league_code} | Test sezonu: {target_test_season}")
    print(f"Test maçları: {len(test_df)} | Görülmemiş takımlar: {metrics['Unseen_Test_Teams'] or 'yok'}")
    report_names = ['Baseline', 'Hybrid_NoMarket', 'Hybrid', 'Market_B365']
    if include_dixon_coles:
        report_names.insert(1, 'DixonColes_MLE')
    for name in report_names:
        result = metrics[name]
        if result.get('Total_Test_Matches', 0) == 0:
            continue
        o25_text = f" | 2.5A/Ü %{result['Over25_Accuracy'] * 100:5.2f}" if 'Over25_Accuracy' in result else ""
        score_text = f" | Top5 Skor %{result['Score_Accuracy_Top5'] * 100:4.1f}" if 'Score_Accuracy_Top5' in result else ""
        print(
            f"{name:<16} 1X2 %{result['Result_Accuracy'] * 100:5.2f} "
            f"| LL {result['Log_Loss']:.3f}{o25_text}{score_text}"
        )
    comb = roi_summary['Combined_Portfolio']
    blind = roi_summary['Blind_Favorite_1X2']
    print(
        f"Kasa Simülasyonu -> Kör Favori ROI: %{blind['Flat_ROI_Pct']:+.2f} ({blind['Flat_Profit_Units']:+.1f}u) "
        f"| Quant +EV Portföy ({comb['Bets']} bahis, {comb['Filtered_Traps']} tuzak elendi): "
        f"ROI %{comb['Flat_ROI_Pct']:+.2f} ({comb['Flat_Profit_Units']:+.1f}u)"
    )
    return metrics


if __name__ == "__main__":
    evaluate_score_accuracy(league_code="E0", n_seasons=7, test_season="2025-2026")
