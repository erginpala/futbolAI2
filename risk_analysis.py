import numpy as np


class MonteCarloSimulation:
    """Bağımsız sermaye yolları üzerinde bahis riski simülasyonu."""

    def __init__(self, num_simulations=10000, random_seed=42):
        self.num_simulations = max(1, int(num_simulations))
        self.random_seed = random_seed

    def simulate_betting_strategy(
        self,
        home_prob,
        draw_prob,
        away_prob,
        odds_home,
        odds_draw,
        odds_away,
        bankroll=1000.0,
        stake=10.0,
        n_bets=100,
        only_value_bets=True,
    ):
        probabilities = np.asarray(
            [home_prob, draw_prob, away_prob], dtype=float
        )
        odds = np.asarray(
            [odds_home, odds_draw, odds_away], dtype=float
        )

        if (
            np.any(~np.isfinite(probabilities))
            or np.any(probabilities < 0)
            or probabilities.sum() <= 0
        ):
            raise ValueError("Sonuç olasılıkları geçersiz.")
        if np.any(~np.isfinite(odds)) or np.any(odds <= 1):
            raise ValueError("Ondalık piyasa oranları 1'den büyük olmalı.")
        if bankroll <= 0 or stake <= 0 or n_bets <= 0:
            raise ValueError("Sermaye, bahis ve bahis sayısı pozitif olmalı.")

        probabilities = probabilities / probabilities.sum()
        gross_expected_returns = probabilities * odds
        bet_index = int(np.argmax(gross_expected_returns))
        has_value_bet = bool(gross_expected_returns[bet_index] > 1.0)
        labels = ('Home', 'Draw', 'Away')

        if only_value_bets and not has_value_bet:
            return {
                'Bet_Side': None,
                'Has_Value_Bet': False,
                'Expected_Profit_Per_Bet': 0.0,
                'Volatility': 0.0,
                'Sharpe_Ratio': 0.0,
                'Risk_Of_Ruin': 0.0,
                'Mean_Max_Drawdown': 0.0,
                'Max_Drawdown_P95': 0.0,
                'Expected_Final_Bankroll': float(bankroll),
            }

        rng = np.random.default_rng(self.random_seed)
        n_bets_int = int(n_bets)
        stake_val = float(stake)
        win_mult = float(odds[bet_index] - 1.0)
        win_prob = float(probabilities[bet_index])

        # Vektörize simülasyon (19 sn yerine ~20-40 ms)
        wins = rng.random((self.num_simulations, n_bets_int)) < win_prob
        step_profits = np.where(wins, stake_val * win_mult, -stake_val)

        trajectories = np.empty((self.num_simulations, n_bets_int + 1), dtype=float)
        trajectories[:, 0] = float(bankroll)
        np.cumsum(step_profits, axis=1, out=trajectories[:, 1:])
        trajectories[:, 1:] += float(bankroll)

        dipped = trajectories <= 0.0
        ruined = np.any(dipped, axis=1)

        peaks = np.maximum.accumulate(trajectories, axis=1)
        drawdowns = peaks - trajectories
        max_drawdowns = np.max(drawdowns, axis=1)

        if np.any(ruined):
            first_ruin = np.argmax(dipped, axis=1)
            for i in np.flatnonzero(ruined):
                step = first_ruin[i]
                trajectories[i, step:] = 0.0
                max_drawdowns[i] = np.max(peaks[i, :step + 1] - trajectories[i, :step + 1])

        final_bankrolls = trajectories[:, -1]
        expected_profit = float(np.mean(step_profits))
        volatility = float(np.std(step_profits))

        return {
            'Bet_Side': labels[bet_index],
            'Has_Value_Bet': has_value_bet,
            'Expected_Profit_Per_Bet': expected_profit,
            'Volatility': volatility,
            'Sharpe_Ratio': (
                expected_profit / volatility if volatility > 0 else 0.0
            ),
            'Risk_Of_Ruin': float(ruined.mean()),
            'Mean_Max_Drawdown': float(max_drawdowns.mean()),
            'Max_Drawdown_P95': float(np.quantile(max_drawdowns, 0.95)),
            'Expected_Final_Bankroll': float(final_bankrolls.mean()),
        }
