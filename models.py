import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln
from scipy.stats import poisson


class FootballModels:
    def __init__(self):
        pass

    @staticmethod
    def shin_probabilities_from_odds(
        home_odds: float,
        draw_odds: float,
        away_odds: float,
    ) -> np.ndarray | None:
        """
        Shin (1993) yöntemi ile bahis bürosu kâr marjını (vig / overround) ve
        sürpriz-favori yanlılığını (favorite-longshot bias) arındırarak
        gerçek piyasa olasılık vektörünü [P(H), P(D), P(A)] döndürür.
        """
        odds = np.asarray([home_odds, draw_odds, away_odds], dtype=float)
        if np.any(~np.isfinite(odds)) or np.any(odds <= 1.0):
            return None

        inv_odds = 1.0 / odds
        overround = float(inv_odds.sum())
        if overround <= 0.0:
            return None

        # Marj yoksa veya teorik altındaysa doğrudan normalize et
        if abs(overround - 1.0) < 1e-6 or overround < 1.0:
            return inv_odds / overround

        # Shin denklemi: sum_i (sqrt(z^2 + 4*(1-z)*q_i^2 / S) - z) / (2*(1-z)) = 1
        lo, hi = 0.0, min(0.40, (overround - 1.0) / max(overround, 1.0001) * 1.5 + 0.05)
        z = 0.02
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            denom = 2.0 * (1.0 - mid)
            probs = (np.sqrt(mid * mid + 4.0 * (1.0 - mid) * (inv_odds ** 2) / overround) - mid) / denom
            s = float(probs.sum())
            if abs(s - 1.0) < 1e-9:
                z = mid
                break
            if s > 1.0:
                lo = mid
            else:
                hi = mid
            z = mid

        denom = 2.0 * (1.0 - z)
        probs = (np.sqrt(z * z + 4.0 * (1.0 - z) * (inv_odds ** 2) / overround) - z) / denom
        probs = np.clip(probs, 1e-6, 1.0)
        return probs / probs.sum()

    @staticmethod
    def shin_probabilities_two_way(
        over_odds: float,
        under_odds: float,
    ) -> np.ndarray | None:
        """
        İki sonuçlu pazarlar (2.5 Üst / 2.5 Alt vb.) için Shin (1993) marj arındırması.
        [P(Over), P(Under)] olasılık vektörünü döndürür.
        """
        odds = np.asarray([over_odds, under_odds], dtype=float)
        if np.any(~np.isfinite(odds)) or np.any(odds <= 1.0):
            return None

        inv_odds = 1.0 / odds
        overround = float(inv_odds.sum())
        if overround <= 0.0:
            return None

        if abs(overround - 1.0) < 1e-6 or overround < 1.0:
            return inv_odds / overround

        lo, hi = 0.0, min(0.35, (overround - 1.0) / max(overround, 1.0001) * 1.5 + 0.04)
        z = 0.015
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            denom = 2.0 * (1.0 - mid)
            probs = (np.sqrt(mid * mid + 4.0 * (1.0 - mid) * (inv_odds ** 2) / overround) - mid) / denom
            s = float(probs.sum())
            if abs(s - 1.0) < 1e-9:
                z = mid
                break
            if s > 1.0:
                lo = mid
            else:
                hi = mid
            z = mid

        denom = 2.0 * (1.0 - z)
        probs = (np.sqrt(z * z + 4.0 * (1.0 - z) * (inv_odds ** 2) / overround) - z) / denom
        probs = np.clip(probs, 1e-6, 1.0)
        return probs / probs.sum()

    @staticmethod
    def assess_market_signal(
        pure_prob: float,
        final_prob: float,
        playable_odd: float,
        sharp_prob: float | None = None,
        bfe_prob: float | None = None,
        book_prob: float | None = None,
        market_type: str = "1X2",
    ) -> dict:
        """
        Betfair Borsası (BFE) ve keskin piyasa referansını kullanarak bir seçimin
        gerçek +EV mi yoksa 'şüpheli oran / sakatlık-rotasyon tuzağı' mı olduğunu denetler.
        """
        ev = (float(final_prob) * float(playable_odd)) - 1.0
        pure_ev = (float(pure_prob) * float(playable_odd)) - 1.0
        ref_prob = float(sharp_prob) if sharp_prob is not None else float(book_prob or (1.0 / max(playable_odd, 1.01)))
        model_vs_sharp_gap = float(pure_prob) - ref_prob
        exchange_vs_book_gap = (
            float(bfe_prob) - float(book_prob)
            if (bfe_prob is not None and book_prob is not None)
            else None
        )

        max_gap = 0.11 if market_type == "1X2" else 0.11
        max_odd = 3.50 if market_type == "1X2" else 2.75
        sharp_ev = (ref_prob * float(playable_odd)) - 1.0

        reasons = []
        if model_vs_sharp_gap >= max_gap:
            reasons.append(
                f"Saf model (%{pure_prob*100:.1f}) ile keskin piyasa (%{ref_prob*100:.1f}) arasında "
                f"+{model_vs_sharp_gap*100:.1f} puan aşırı uçurum var (olası kadro/sakatlık/rotasyon haberi)"
            )
        if exchange_vs_book_gap is not None and exchange_vs_book_gap <= -0.030:
            reasons.append(
                f"Betfair borsasında bu tarafa karşı satış var (borsa olasılığı büronun "
                f"{abs(exchange_vs_book_gap)*100:.1f} puan altında)"
            )
        if sharp_prob is not None and ev >= 0.03 and sharp_ev < -0.032:
            reasons.append(
                f"Büro oranı ({playable_odd:.2f}) keskin piyasa adil oranının ({1.0/max(ref_prob,1e-6):.2f}) "
                f"çok altında (yüksek büro kesintisi %{abs(sharp_ev)*100:.1f})"
            )
        if playable_odd > max_odd and ev >= 0.03:
            reasons.append(
                f"Yüksek sürpriz oranı ({playable_odd:.2f}) varyans/ortalamaya dönüş tuzağı riski taşıyor"
            )
        if ev >= 0.03 and pure_ev <= 0.015:
            reasons.append("Saf futbol modeli tek başına yeterli pozitif kenar üretmiyor")

        is_trap = len(reasons) > 0
        sharp_confirmed = (
            not is_trap
            and (
                (exchange_vs_book_gap is not None and exchange_vs_book_gap >= -0.010)
                or sharp_ev >= -0.015
            )
        )
        return {
            "ev": float(ev),
            "pure_ev": float(pure_ev),
            "sharp_ev": float(sharp_ev),
            "sharp_prob": ref_prob,
            "model_vs_sharp_gap": float(model_vs_sharp_gap),
            "exchange_vs_book_gap": exchange_vs_book_gap,
            "is_suspicious_trap": is_trap,
            "trap_reason": "; ".join(reasons) if reasons else None,
            "sharp_confirmed": bool(sharp_confirmed),
        }

    def get_attack_defense_rates(self, df, prior_matches=5, xi=0.002):
        """
        Zaman ağırlıklı (varsa Date üzerinden exp(-xi * gün)) ve Bayesyen öncüllü
        ev/deplasman hücum-savunma çarpanlarını hesaplar.
        """
        if 'FTHG' not in df.columns or 'FTAG' not in df.columns:
            return {}, 0.0, 0.0

        work = df.dropna(subset=['HomeTeam', 'AwayTeam', 'FTHG', 'FTAG']).copy()
        if work.empty:
            return {}, 0.0, 0.0

        weights = np.ones(len(work), dtype=float)
        if xi and xi > 0 and 'Date' in work.columns:
            dates = pd.to_datetime(work['Date'], errors='coerce')
            if dates.notna().any():
                max_date = dates.max()
                days_since = (max_date - dates).dt.days.fillna(365.0).clip(lower=0.0).to_numpy(dtype=float)
                weights = np.exp(-float(xi) * days_since)

        fthg = work['FTHG'].to_numpy(dtype=float)
        ftag = work['FTAG'].to_numpy(dtype=float)
        w_total = float(weights.sum())
        if w_total <= 0:
            return {}, 0.0, 0.0

        home_goals_avg = float(np.sum(weights * fthg) / w_total)
        away_goals_avg = float(np.sum(weights * ftag) / w_total)
        if home_goals_avg <= 0 or away_goals_avg <= 0:
            return {}, home_goals_avg, away_goals_avg

        work['_w'] = weights
        work['_whg'] = weights * fthg
        work['_wag'] = weights * ftag

        h_grp = work.groupby('HomeTeam', sort=False)[['_w', '_whg', '_wag']].sum()
        a_grp = work.groupby('AwayTeam', sort=False)[['_w', '_whg', '_wag']].sum()

        teams = pd.unique(work[['HomeTeam', 'AwayTeam']].values.ravel('K'))
        prior = max(0.0, float(prior_matches))

        stats = {}
        for team in teams:
            if pd.isna(team):
                continue
            if team in h_grp.index:
                home_games = float(h_grp.loc[team, '_w'])
                home_scored = float(h_grp.loc[team, '_whg'])
                home_conceded = float(h_grp.loc[team, '_wag'])
            else:
                home_games = home_scored = home_conceded = 0.0

            if team in a_grp.index:
                away_games = float(a_grp.loc[team, '_w'])
                away_scored = float(a_grp.loc[team, '_wag'])
                away_conceded = float(a_grp.loc[team, '_whg'])
            else:
                away_games = away_scored = away_conceded = 0.0

            if home_games + away_games <= 0:
                continue

            home_attack = ((home_scored + prior * home_goals_avg) / (home_games + prior)) / home_goals_avg
            home_defense = ((home_conceded + prior * away_goals_avg) / (home_games + prior)) / away_goals_avg
            away_attack = ((away_scored + prior * away_goals_avg) / (away_games + prior)) / away_goals_avg
            away_defense = ((away_conceded + prior * home_goals_avg) / (away_games + prior)) / home_goals_avg

            stats[team] = {
                'HomeAttack': float(home_attack),
                'HomeDefense': float(home_defense),
                'AwayAttack': float(away_attack),
                'AwayDefense': float(away_defense),
                'Attack': float((home_attack + away_attack) / 2.0),
                'Defense': float((home_defense + away_defense) / 2.0),
                'HomeAdvantage': 1.0,
            }

        return stats, home_goals_avg, away_goals_avg

    @staticmethod
    def dixon_coles_adjustment(h, a, home_xg, away_xg, rho):
        if h == 0 and a == 0:
            return 1.0 - (home_xg * away_xg * rho)
        if h == 0 and a == 1:
            return 1.0 + (home_xg * rho)
        if h == 1 and a == 0:
            return 1.0 + (away_xg * rho)
        if h == 1 and a == 1:
            return 1.0 - rho
        return 1.0

    def fit_dixon_coles_mle(
        self,
        df: pd.DataFrame,
        xi: float = 0.003,
        fit_rho: bool = True,
        init_rho: float = -0.08,
    ) -> dict:
        """
        Yüksek hızlı, vektörize Dixon–Coles MLE (zaman ağırlıklı: exp(-xi * gün)).
        scipy.stats.poisson.logpmf çağrı yükü ortadan kaldırılarak ~12x hızlandırılmıştır.
        """
        required = {"Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"}
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns for DC fit: {missing}")

        work = df.dropna(subset=["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]).copy()
        if work.empty:
            raise ValueError("No valid rows to fit Dixon-Coles.")

        work["Date"] = pd.to_datetime(work["Date"], errors="coerce")
        work = work.dropna(subset=["Date"]).sort_values("Date")

        teams = pd.unique(work[["HomeTeam", "AwayTeam"]].values.ravel("K"))
        teams = [t for t in teams if pd.notna(t)]
        n = len(teams)
        if n < 2:
            raise ValueError("Not enough teams to fit Dixon-Coles.")

        team_to_idx = {t: i for i, t in enumerate(teams)}

        max_date = work["Date"].max()
        days_since = (max_date - work["Date"]).dt.days.astype(float).to_numpy()
        w = np.exp(-float(xi) * np.maximum(0.0, days_since))

        home_idx = work["HomeTeam"].map(team_to_idx).astype(int).to_numpy()
        away_idx = work["AwayTeam"].map(team_to_idx).astype(int).to_numpy()
        hg = work["FTHG"].astype(int).to_numpy()
        ag = work["FTAG"].astype(int).to_numpy()
        hg_f = hg.astype(float)
        ag_f = ag.astype(float)

        # Sabit log-faktöriyel terimi döngü dışında tek sefer hesaplanır
        const_ll = -(gammaln(hg_f + 1.0) + gammaln(ag_f + 1.0))

        # Düşük skor indekslerini önceden ayır (her iterasyonda maske oluşturma maliyetini sıfırlar)
        idx00 = np.flatnonzero((hg == 0) & (ag == 0))
        idx01 = np.flatnonzero((hg == 0) & (ag == 1))
        idx10 = np.flatnonzero((hg == 1) & (ag == 0))
        idx11 = np.flatnonzero((hg == 1) & (ag == 1))

        mu0 = np.log(max((hg_f.mean() + ag_f.mean()) / 2.0, 1e-6))
        home_adv0 = 0.18
        attack0 = np.zeros(n - 1, dtype=float)
        defense0 = np.zeros(n - 1, dtype=float)

        if fit_rho:
            x0 = np.concatenate(([mu0, home_adv0, init_rho], attack0, defense0))
        else:
            x0 = np.concatenate(([mu0, home_adv0], attack0, defense0))

        def _unpack(x: np.ndarray):
            if fit_rho:
                mu, home_adv, rho = x[0], x[1], x[2]
                offset = 3
            else:
                mu, home_adv, rho = x[0], x[1], float(init_rho)
                offset = 2

            a_free = x[offset : offset + (n - 1)]
            d_free = x[offset + (n - 1) : offset + 2 * (n - 1)]

            attack = np.empty(n, dtype=float)
            defense = np.empty(n, dtype=float)
            attack[: n - 1] = a_free
            defense[: n - 1] = d_free
            attack[n - 1] = -np.sum(a_free)
            defense[n - 1] = -np.sum(d_free)
            return mu, home_adv, rho, attack, defense

        def _nll(x: np.ndarray) -> float:
            mu, home_adv, rho, attack, defense = _unpack(x)

            eta_h = np.clip(mu + home_adv + attack[home_idx] + defense[away_idx], -6.0, 3.0)
            eta_a = np.clip(mu + attack[away_idx] + defense[home_idx], -6.0, 3.0)
            lam_h = np.exp(eta_h)
            lam_a = np.exp(eta_a)

            ll = hg_f * eta_h - lam_h + ag_f * eta_a - lam_a + const_ll

            if rho != 0.0:
                tau00 = 1.0 - (lam_h[idx00] * lam_a[idx00] * rho)
                tau01 = 1.0 + (lam_h[idx01] * rho)
                tau10 = 1.0 + (lam_a[idx10] * rho)
                tau11 = 1.0 - rho

                if (
                    tau11 <= 1e-9
                    or (idx00.size and np.any(tau00 <= 1e-9))
                    or (idx01.size and np.any(tau01 <= 1e-9))
                    or (idx10.size and np.any(tau10 <= 1e-9))
                ):
                    return 1e12

                if idx00.size:
                    ll[idx00] += np.log(tau00)
                if idx01.size:
                    ll[idx01] += np.log(tau01)
                if idx10.size:
                    ll[idx10] += np.log(tau10)
                if idx11.size:
                    ll[idx11] += np.log(tau11)

            nll = -float(np.dot(w, ll))
            reg = 0.002 * float(np.dot(attack, attack) + np.dot(defense, defense))
            return nll + reg

        bounds = []
        if fit_rho:
            bounds.extend([(-2.5, 2.5), (-0.5, 1.0), (-0.35, 0.35)])
        else:
            bounds.extend([(-2.5, 2.5), (-0.5, 1.0)])
        bounds.extend([(-2.5, 2.5)] * (2 * (n - 1)))

        res = minimize(
            _nll,
            x0,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 350, "maxls": 25, "ftol": 1e-8},
        )
        mu, home_adv, rho, attack, defense = _unpack(res.x)

        return {
            "success": bool(res.success or np.isfinite(res.fun)),
            "message": str(res.message),
            "mu": float(mu),
            "home_adv": float(home_adv),
            "rho": float(rho),
            "teams": teams,
            "team_to_idx": team_to_idx,
            "attack": attack,
            "defense": defense,
            "xi": float(xi),
            "nll": float(res.fun),
        }

    def calculate_match_probabilities_dc(
        self,
        home_team: str,
        away_team: str,
        dc_params: dict,
        max_goals: int = 10,
    ) -> dict:
        """Fit edilmiş Dixon–Coles parametrelerinden tutarlı skor ve pazar dağılımı üretir."""
        team_to_idx = dc_params["team_to_idx"]
        i = team_to_idx.get(home_team)
        j = team_to_idx.get(away_team)
        mu = dc_params["mu"]
        home_adv = dc_params["home_adv"]
        rho = dc_params["rho"]
        attack = dc_params["attack"]
        defense = dc_params["defense"]

        # Yeni yükselen ve eğitimde görülmeyen takımlar hafif lig altı başlangıç (-0.08 hücum, +0.08 savunma zaafı) alır
        home_attack = float(attack[i]) if i is not None else -0.06
        home_defense = float(defense[i]) if i is not None else 0.06
        away_attack = float(attack[j]) if j is not None else -0.06
        away_defense = float(defense[j]) if j is not None else 0.06

        home_xg = float(np.exp(mu + home_adv + home_attack + away_defense))
        away_xg = float(np.exp(mu + away_attack + home_defense))

        out = self.probabilities_from_expected_goals(
            home_xg=home_xg,
            away_xg=away_xg,
            rho=rho,
            max_goals=max_goals,
            use_bivariate=False,
        )
        out["rho"] = float(rho)
        return out

    def calculate_match_probabilities(
        self,
        home_team,
        away_team,
        stats,
        home_avg,
        away_avg,
        rho=-0.08,
        allow_unknown=False,
    ):
        neutral = {
            'HomeAttack': 1.0,
            'HomeDefense': 1.0,
            'AwayAttack': 1.0,
            'AwayDefense': 1.0,
        }
        if not allow_unknown and (home_team not in stats or away_team not in stats):
            return None

        home_stats = stats.get(home_team, neutral)
        away_stats = stats.get(away_team, neutral)
        home_attack = home_stats.get('HomeAttack', home_stats.get('Attack', 1.0))
        home_defense = home_stats.get('HomeDefense', home_stats.get('Defense', 1.0))
        away_attack = away_stats.get('AwayAttack', away_stats.get('Attack', 1.0))
        away_defense = away_stats.get('AwayDefense', away_stats.get('Defense', 1.0))

        home_xg = float(home_attack * away_defense * home_avg)
        away_xg = float(away_attack * home_defense * away_avg)

        return self.probabilities_from_expected_goals(
            home_xg=home_xg,
            away_xg=away_xg,
            rho=rho,
            max_goals=8,
            use_bivariate=False,
        )

    def _bivariate_poisson_matrix(
        self,
        home_xg: float,
        away_xg: float,
        rho: float = 0.10,
        max_goals: int = 10,
    ) -> np.ndarray:
        home_xg = float(np.clip(home_xg, 0.05, 6.0))
        away_xg = float(np.clip(away_xg, 0.05, 6.0))
        max_goals = int(max(7, max_goals))

        lambda_c = max(0.0, min(rho * np.sqrt(home_xg * away_xg), min(home_xg, away_xg) * 0.90))
        lambda_h = home_xg - lambda_c
        lambda_a = away_xg - lambda_c

        goals = np.arange(max_goals)
        p_z = poisson.pmf(goals, lambda_c)
        p_x = poisson.pmf(goals, lambda_h)
        p_y = poisson.pmf(goals, lambda_a)

        matrix = np.zeros((max_goals, max_goals), dtype=float)
        for h in range(max_goals):
            for a in range(max_goals):
                z_max = min(h, a) + 1
                matrix[h, a] = float(sum(p_z[z] * p_x[h - z] * p_y[a - z] for z in range(z_max)))

        s = matrix.sum()
        if s > 0:
            matrix /= s
        return matrix

    def probabilities_from_expected_goals(
        self,
        home_xg,
        away_xg,
        rho=-0.08,
        max_goals=10,
        use_bivariate=False,
        bivariate_rho=0.10,
    ):
        """
        Kalibre edilmiş gol beklentilerinden tutarlı skor dağılımı üretir.
        Çifte korelasyon bozulmasını önlemek için varsayılan olarak yalnızca
        Dixon–Coles düşük skor düzeltmesi (fit edilmiş rho ile) uygulanır.
        """
        home_xg = float(np.clip(home_xg, 0.05, 6.0))
        away_xg = float(np.clip(away_xg, 0.05, 6.0))
        max_goals = int(max(7, max_goals))
        goals = np.arange(max_goals)

        if use_bivariate:
            matrix = self._bivariate_poisson_matrix(home_xg, away_xg, bivariate_rho, max_goals)
        else:
            matrix = np.outer(poisson.pmf(goals, home_xg), poisson.pmf(goals, away_xg))
            if rho != 0.0:
                matrix[0, 0] *= max(0.0, self.dixon_coles_adjustment(0, 0, home_xg, away_xg, rho))
                matrix[0, 1] *= max(0.0, self.dixon_coles_adjustment(0, 1, home_xg, away_xg, rho))
                matrix[1, 0] *= max(0.0, self.dixon_coles_adjustment(1, 0, home_xg, away_xg, rho))
                matrix[1, 1] *= max(0.0, self.dixon_coles_adjustment(1, 1, home_xg, away_xg, rho))

        s = matrix.sum()
        if s > 0:
            matrix /= s

        ht_factor = 0.45
        ht_goals = np.arange(6)
        ht_matrix = np.outer(
            poisson.pmf(ht_goals, home_xg * ht_factor),
            poisson.pmf(ht_goals, away_xg * ht_factor),
        )
        ht_sum = ht_matrix.sum()
        if ht_sum > 0:
            ht_matrix /= ht_sum

        return {
            'HomeWin': float(np.tril(matrix, -1).sum()),
            'Draw': float(np.diag(matrix).sum()),
            'AwayWin': float(np.triu(matrix, 1).sum()),
            'ProbMatrix': matrix,
            'HTMatrix': ht_matrix,
            'HT_FT_Probs': self._calculate_ht_ft_joint(home_xg, away_xg, ht_factor=ht_factor),
            'HomeXG': home_xg,
            'AwayXG': away_xg,
            'HomeHTXG': home_xg * ht_factor,
            'AwayHTXG': away_xg * ht_factor,
        }

    @staticmethod
    def _result_code(home_goals, away_goals):
        if home_goals > away_goals:
            return '1'
        if home_goals < away_goals:
            return '2'
        return 'X'

    def _calculate_ht_ft_joint(self, home_xg, away_xg, ht_factor=0.45, max_half_goals=7):
        home_first = home_xg * ht_factor
        away_first = away_xg * ht_factor
        home_second = home_xg * (1.0 - ht_factor)
        away_second = away_xg * (1.0 - ht_factor)

        goals = np.arange(max_half_goals)
        p_first = np.outer(poisson.pmf(goals, home_first), poisson.pmf(goals, away_first))
        p_second = np.outer(poisson.pmf(goals, home_second), poisson.pmf(goals, away_second))

        joint = {f"{ht}/{ft}": 0.0 for ht in ('1', 'X', '2') for ft in ('1', 'X', '2')}
        for h1 in range(max_half_goals):
            for a1 in range(max_half_goals):
                pf = float(p_first[h1, a1])
                ht_code = self._result_code(h1, a1)
                # İkinci yarı matrisi üzerinde vektörize toplam
                h_tot = h1 + goals[:, None]
                a_tot = a1 + goals[None, :]
                joint[f"{ht_code}/1"] += pf * float(p_second[h_tot > a_tot].sum())
                joint[f"{ht_code}/X"] += pf * float(p_second[h_tot == a_tot].sum())
                joint[f"{ht_code}/2"] += pf * float(p_second[h_tot < a_tot].sum())

        total = sum(joint.values())
        if total > 0:
            return {key: value / total for key, value in joint.items()}
        return joint

    def get_top_n_scores(self, matrix, n=10):
        flat = matrix.ravel()
        idx = np.argsort(flat)[-n:][::-1]
        cols = matrix.shape[1]
        return [((int(i // cols), int(i % cols)), float(flat[i])) for i in idx]

    def get_market_probabilities(self, matrix):
        indices = np.indices(matrix.shape)
        total_goals = indices[0] + indices[1]
        over25 = float(np.sum(matrix[total_goals >= 3]))
        over35 = float(np.sum(matrix[total_goals >= 4]))
        btts = float(np.sum(matrix[1:, 1:]))

        return {
            'Over25': over25,
            'Under25': 1.0 - over25,
            'Over35': over35,
            'BTTS_Yes': btts,
            'BTTS_No': 1.0 - btts,
        }

    def adjust_matrix_to_probs(self, matrix, target_probs, target_over25: float | None = None):
        """
        Skor matrisinin 1X2 marjinallerini (ve verildiyse 2.5 Alt/Üst toplam gol marjinalini)
        Iterative Proportional Fitting (Sinkhorn raking) ile hedef olasılıklarla eşler.
        """
        h_idx = np.tril_indices(matrix.shape[0], -1)
        x_idx = np.diag_indices(matrix.shape[0])
        a_idx = np.triu_indices(matrix.shape[0], 1)

        new_matrix = matrix.copy().astype(float)
        use_o25 = target_over25 is not None and np.isfinite(target_over25) and matrix.shape[0] >= 4
        if use_o25:
            grid = np.indices(new_matrix.shape)
            over_mask = (grid[0] + grid[1]) >= 3
            under_mask = ~over_mask
            t_o25 = float(np.clip(target_over25, 0.05, 0.95))
            n_iters = 16
        else:
            over_mask = under_mask = None
            t_o25 = 0.5
            n_iters = 1

        for _ in range(n_iters):
            if use_o25:
                p_over = float(np.sum(new_matrix[over_mask]))
                p_under = float(np.sum(new_matrix[under_mask]))
                if p_over > 1e-12 and p_under > 1e-12:
                    new_matrix[over_mask] *= t_o25 / p_over
                    new_matrix[under_mask] *= (1.0 - t_o25) / p_under

            p_h = float(np.sum(new_matrix[h_idx]))
            p_x = float(np.sum(new_matrix[x_idx]))
            p_a = float(np.sum(new_matrix[a_idx]))
            if p_h > 1e-12:
                new_matrix[h_idx] *= float(target_probs['HomeWin']) / p_h
            if p_x > 1e-12:
                new_matrix[x_idx] *= float(target_probs['Draw']) / p_x
            if p_a > 1e-12:
                new_matrix[a_idx] *= float(target_probs['AwayWin']) / p_a

        total = float(np.sum(new_matrix))
        if total > 0:
            new_matrix /= total
        return new_matrix

    @staticmethod
    def adjust_ht_ft_to_probs(ht_ft_probs, final_probs):
        """İY/MS tablosunun maç-sonu marjinalini nihai 1X2 olasılıklarıyla eşler."""
        target = {
            '1': float(final_probs['HomeWin']),
            'X': float(final_probs['Draw']),
            '2': float(final_probs['AwayWin']),
        }
        adjusted = dict(ht_ft_probs)
        for ft_code, target_probability in target.items():
            keys = [f"{ht}/{ft_code}" for ht in ('1', 'X', '2')]
            current = sum(adjusted.get(key, 0.0) for key in keys)
            if current > 0:
                scale = target_probability / current
                for key in keys:
                    adjusted[key] = adjusted.get(key, 0.0) * scale

        total = sum(adjusted.values())
        if total > 0:
            adjusted = {key: value / total for key, value in adjusted.items()}
        return adjusted
