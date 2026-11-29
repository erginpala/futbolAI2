"""
DataMB (https://datamb.football) Taktiksel Veri Yükleyici & Analiz Motoru
========================================================================
Avrupa'nın 7 büyük ligindeki (E0, SP1, D1, I1, F1, N1, P1) 132 takımın
Opta/Wyscout tabanlı ileri düzey taktiksel metriklerini (xG/90, PPDA,
Ceza Sahası Girişleri, Kontratak Oranları, İkili Mücadele Yüzdeleri)
çeker ve lig kilidi (strict league lock) altında xG düzeltme çarpanı üretir.
"""

import difflib
import io
import os
import time
import unicodedata
import urllib.request

import numpy as np
import pandas as pd

CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "squad_cache")
DATAMB_CSV_CACHE = os.path.join(CACHE_DIR, "datamb_teamplots.csv")
DATAMB_CSV_URL = "https://datamb.football/database/TEAM/teamplots.csv"

# Yalnızca DataMB veri tabanında yer alan 7 lig aktif edilir (çapraz lig yanlış eşleşme koruması)
LEAGUE_CODE_TO_DATAMB = {
    "E0": "Premier League",
    "F1": "Ligue 1",
    "D1": "Bundesliga",
    "I1": "Serie A",
    "N1": "Eredivisie",
    "P1": "Liga Portugal",
    "SP1": "La Liga",
}

# Football-Data.co.uk takım adları -> DataMB takım adları birebir eşleme sözlüğü
TEAM_NAME_OVERRIDES = {
    # İngiltere (E0 - Premier League)
    "man united": "Manchester United",
    "man city": "Manchester City",
    "nott'm forest": "Nottingham Forest",
    "nottingham forest": "Nottingham Forest",
    "wolves": "Wolverhampton Wanderers",
    "tottenham": "Tottenham Hotspur",
    "leeds": "Leeds United",
    "newcastle": "Newcastle United",
    "sheffield united": "Sheffield United",
    "coventry": "Coventry City",
    "hull": "Hull City",
    "ipswich": "Ipswich Town",
    "brighton": "Brighton",
    "west ham": "West Ham United",
    "leicester": "Leicester City",

    # İspanya (SP1 - La Liga)
    "ath bilbao": "Athletic Club",
    "ath madrid": "Atlético Madrid",
    "atletico madrid": "Atlético Madrid",
    "barcelona": "Barcelona",
    "betis": "Real Betis",
    "real betis": "Real Betis",
    "celta": "Celta de Vigo",
    "celta vigo": "Celta de Vigo",
    "alaves": "Deportivo Alavés",
    "deportivo alaves": "Deportivo Alavés",
    "la coruna": "Deportivo La Coruña",
    "espanol": "Espanyol",
    "sociedad": "Real Sociedad",
    "real sociedad": "Real Sociedad",
    "vallecano": "Rayo Vallecano",
    "rayo vallecano": "Rayo Vallecano",
    "santander": "Racing Santander",
    "malaga": "Málaga",

    # Almanya (D1 - Bundesliga)
    "bayern munich": "Bayern München",
    "dortmund": "Borussia Dortmund",
    "leverkusen": "Bayer Leverkusen",
    "bayer leverkusen": "Bayer Leverkusen",
    "m'gladbach": "Borussia Mgladbach",
    "monchengladbach": "Borussia Mgladbach",
    "ein frankfurt": "Eintracht Frankfurt",
    "frankfurt": "Eintracht Frankfurt",
    "fc koln": "Köln",
    "koln": "Köln",
    "mainz": "Mainz 05",
    "leipzig": "RB Leipzig",
    "rb leipzig": "RB Leipzig",
    "schalke": "Schalke 04",
    "schalke 04": "Schalke 04",
    "stuttgart": "Stuttgart",
    "hamburg": "Hamburger SV",

    # İtalya (I1 - Serie A)
    "inter": "Internazionale",
    "milan": "Milan",
    "ac milan": "Milan",
    "juventus": "Juventus",
    "roma": "Roma",
    "lazio": "Lazio",
    "napoli": "Napoli",
    "verona": "Hellas Verona",

    # Fransa (F1 - Ligue 1)
    "paris sg": "PSG",
    "psg": "PSG",
    "paris fc": "Paris",
    "lyon": "Olympique Lyonnais",
    "marseille": "Olympique Marseille",
    "st etienne": "Saint-Étienne",
    "angers": "Angers SCO",

    # Hollanda (N1 - Eredivisie)
    "psv eindhoven": "PSV",
    "az alkmaar": "AZ",
    "nijmegen": "NEC",
    "nec nijmegen": "NEC",
    "for sittard": "Fortuna Sittard",
    "zwolle": "PEC Zwolle",
    "den haag": "ADO Den Haag",

    # Portekiz (P1 - Liga Portugal)
    "sp lisbon": "Sporting CP",
    "sporting": "Sporting CP",
    "sp braga": "Sporting Braga",
    "guimaraes": "Vitória Guimarães",
    "famalicao": "Famalicão",
    "casa pia": "Casa Pia AC",
    "estrela": "Estrela Amadora",
    "maritimo": "Marítimo",
    "academico viseu": "Académico de Viseu F.C.",
}


def _strip_accents(text: str) -> str:
    """Aksanları kaldırır ve küçük harfe çevirir: München -> munchen."""
    if not text:
        return ""
    return "".join(
        c for c in unicodedata.normalize("NFD", str(text))
        if unicodedata.category(c) != "Mn"
    ).lower().strip()


class DataMBTacticalLoader:
    """DataMB takım profillerini önbellekleyen ve lig korumalı taktik çarpanı hesaplayan motor."""

    _instance = None
    _data = None
    _league_averages = {}

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super(DataMBTacticalLoader, cls).__new__(cls)
        return cls._instance

    def __init__(self, max_cache_age_hours: float = 720.0):
        self.max_cache_age_hours = max_cache_age_hours
        if self._data is None:
            self._load_or_fetch_data(force_refresh=False)

    def refresh(self) -> bool:
        """DataMB CSV verisini internetten zorla günceller."""
        return self._load_or_fetch_data(force_refresh=True)

    def _load_or_fetch_data(self, force_refresh: bool = False) -> bool:
        """Önce taze yerel önbelleğe bakar, eskiyse veya istenirse internetten indirir."""
        import urllib.error
        os.makedirs(CACHE_DIR, exist_ok=True)
        content = None
        fetched_online = False

        if not force_refresh and os.path.exists(DATAMB_CSV_CACHE):
            try:
                age_hours = (time.time() - os.path.getmtime(DATAMB_CSV_CACHE)) / 3600.0
                if age_hours < self.max_cache_age_hours:
                    with open(DATAMB_CSV_CACHE, "r", encoding="utf-8") as f:
                        content = f.read()
            except OSError:
                content = None

        if not content:
            try:
                req = urllib.request.Request(DATAMB_CSV_URL, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=5) as resp:
                    if resp.status == 200:
                        content = resp.read().decode("utf-8", errors="replace")
                        with open(DATAMB_CSV_CACHE, "w", encoding="utf-8") as f:
                            f.write(content)
                        fetched_online = True
            except urllib.error.HTTPError as e:
                e.close()
            except Exception:
                pass
            if not content and os.path.exists(DATAMB_CSV_CACHE):
                try:
                    with open(DATAMB_CSV_CACHE, "r", encoding="utf-8") as f:
                        content = f.read()
                except OSError:
                    content = None

        if not content:
            self._data = pd.DataFrame()
            return False

        header = (
            "ID,Team,League,Goals_per_90,xG_per_90,SoT_per_90,SoT_pct,Passes_completed,"
            "Pass_acc_pct,Possession_pct,Positional_attacks_per_90,Counter_attacks_per_90,"
            "Touches_in_box_per_90,Goals_conceded_per_90,SoT_against_per_90,Defensive_duels_per_90,"
            "Defensive_duel_pct,Aerial_duels_per_90,Aerial_duel_pct,Passes_per_possession,PPDA\n"
        )
        try:
            # Eğer dosyada zaten başlık varsa tekrar ekleme
            first_line = content.splitlines()[0] if content else ""
            csv_text = content if first_line.startswith("ID,Team,League") else (header + content)
            df = pd.read_csv(io.StringIO(csv_text))
            numeric_cols = [
                "Goals_per_90", "xG_per_90", "SoT_per_90", "SoT_pct", "Passes_completed",
                "Pass_acc_pct", "Possession_pct", "Positional_attacks_per_90", "Counter_attacks_per_90",
                "Touches_in_box_per_90", "Goals_conceded_per_90", "SoT_against_per_90", "Defensive_duels_per_90",
                "Defensive_duel_pct", "Aerial_duels_per_90", "Aerial_duel_pct", "Passes_per_possession", "PPDA",
            ]
            for col in numeric_cols:
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors="coerce")

            self._data = df
            self._compute_league_averages()
            return fetched_online or not df.empty
        except Exception:
            self._data = pd.DataFrame()
            return False

    def _compute_league_averages(self):
        """Lig bazlı ortalamaları hesaplar."""
        self._league_averages = {}
        if self._data is None or self._data.empty:
            return
        for lg in self._data["League"].dropna().unique():
            sub = self._data[self._data["League"] == lg]
            self._league_averages[lg] = {
                "xG_per_90": float(sub["xG_per_90"].mean() or 1.35),
                "Goals_conceded_per_90": float(sub["Goals_conceded_per_90"].mean() or 1.35),
                "Touches_in_box_per_90": float(sub["Touches_in_box_per_90"].mean() or 20.0),
                "PPDA": float(sub["PPDA"].mean() or 12.0),
                "Possession_pct": float(sub["Possession_pct"].mean() or 50.0),
                "SoT_per_90": float(sub["SoT_per_90"].mean() or 4.5),
            }

    @staticmethod
    def is_league_supported(league_code: str | None) -> bool:
        return bool(league_code and league_code in LEAGUE_CODE_TO_DATAMB)

    def match_team_name(self, raw_name: str, league_code: str | None = None) -> str | None:
        """
        Takım adını DataMB takım adına eşler.
        league_code verildiyse YALNIZCA o ligdeki takımlar arasında eşleştirme yapar;
        desteklenmeyen liglerde (ör. T1, B1, G1, SC0, alt ligler) anında None döner.
        """
        if self._data is None or self._data.empty or not raw_name:
            return None

        if league_code is not None:
            datamb_league = LEAGUE_CODE_TO_DATAMB.get(str(league_code))
            if not datamb_league:
                return None
            sub_df = self._data[self._data["League"] == datamb_league]
        else:
            sub_df = self._data

        if sub_df.empty:
            return None

        candidate_teams = sub_df["Team"].dropna().tolist()
        clean_raw = raw_name.strip().lower()

        if clean_raw in TEAM_NAME_OVERRIDES:
            target = TEAM_NAME_OVERRIDES[clean_raw]
            if target in candidate_teams:
                return target

        for t in candidate_teams:
            if t.lower() == clean_raw:
                return t

        norm_raw = _strip_accents(raw_name)
        for t in candidate_teams:
            if _strip_accents(t) == norm_raw:
                return t

        # Alt-dizgi kontrolü: kısa kısaltmaların ('az' -> 'gaziantep') yanlış eşleşmesini önlemek için >= 4 karakter şartı
        if len(norm_raw) >= 4:
            for t in candidate_teams:
                t_norm = _strip_accents(t)
                if len(t_norm) >= 4 and (t_norm in norm_raw or norm_raw in t_norm):
                    return t

        norm_map = {_strip_accents(t): t for t in candidate_teams}
        matches = difflib.get_close_matches(norm_raw, list(norm_map.keys()), n=1, cutoff=0.78)
        if matches:
            return norm_map[matches[0]]

        return None

    def get_team_profile(self, team_name: str, league_code: str | None = None) -> dict | None:
        """Belirtilen takımın DataMB taktik profilini döndürür."""
        if self._data is None or self._data.empty:
            return None

        matched_name = self.match_team_name(team_name, league_code=league_code)
        if not matched_name:
            return None

        if league_code and league_code in LEAGUE_CODE_TO_DATAMB:
            row = self._data[
                (self._data["Team"] == matched_name)
                & (self._data["League"] == LEAGUE_CODE_TO_DATAMB[league_code])
            ]
        else:
            row = self._data[self._data["Team"] == matched_name]

        if row.empty:
            return None

        d = row.iloc[0].to_dict()
        lg = d.get("League", "")
        lg_avg = self._league_averages.get(lg, {
            "xG_per_90": 1.35,
            "Goals_conceded_per_90": 1.35,
            "Touches_in_box_per_90": 20.0,
            "PPDA": 12.0,
            "Possession_pct": 50.0,
        })

        ppda = float(d.get("PPDA", 12.0) or 12.0)
        if ppda <= 9.5:
            pressing_style = "Agresif Gegenpress"
        elif ppda <= 11.5:
            pressing_style = "Önde Baskı"
        elif ppda <= 14.0:
            pressing_style = "Dengeli Orta Blok"
        else:
            pressing_style = "Derin Blok (Low-Block)"

        pos_att = float(d.get("Positional_attacks_per_90", 25.0) or 25.0)
        counter_att = float(d.get("Counter_attacks_per_90", 2.0) or 2.0)
        total_att = max(pos_att + counter_att, 1.0)
        counter_share = (counter_att / total_att) * 100.0

        return {
            "team_name": matched_name,
            "league": lg,
            "xg_per_90": float(d.get("xG_per_90", 1.35) or 1.35),
            "goals_conceded_per_90": float(d.get("Goals_conceded_per_90", 1.35) or 1.35),
            "ppda": ppda,
            "pressing_style": pressing_style,
            "touches_in_box": float(d.get("Touches_in_box_per_90", 20.0) or 20.0),
            "possession_pct": float(d.get("Possession_pct", 50.0) or 50.0),
            "pass_acc_pct": float(d.get("Pass_acc_pct", 80.0) or 80.0),
            "counter_share_pct": round(counter_share, 1),
            "defensive_duel_pct": float(d.get("Defensive_duel_pct", 55.0) or 55.0),
            "aerial_duel_pct": float(d.get("Aerial_duel_pct", 50.0) or 50.0),
            "sot_per_90": float(d.get("SoT_per_90", 4.5) or 4.5),
            "sot_against_per_90": float(d.get("SoT_against_per_90", 4.5) or 4.5),
            "league_avg": lg_avg,
        }

    def calculate_match_tactical_impact(
        self,
        home_team: str,
        away_team: str,
        league_code: str | None = None,
    ) -> dict | None:
        """
        Desteklenen 7 büyük ligde iki takımın taktiksel uyumunu ve sönümlenmiş
        xG düzeltme çarpanlarını hesaplar. Desteklenmeyen liglerde None döner.
        """
        if league_code is not None and not self.is_league_supported(league_code):
            return None

        p_home = self.get_team_profile(home_team, league_code=league_code)
        p_away = self.get_team_profile(away_team, league_code=league_code)

        if not p_home and not p_away:
            return None

        default_profile = {
            "xg_per_90": 1.35,
            "goals_conceded_per_90": 1.35,
            "ppda": 12.0,
            "pressing_style": "Dengeli",
            "touches_in_box": 20.0,
            "possession_pct": 50.0,
            "pass_acc_pct": 82.0,
            "counter_share_pct": 4.0,
            "defensive_duel_pct": 53.0,
            "aerial_duel_pct": 50.0,
            "sot_per_90": 4.5,
            "sot_against_per_90": 4.5,
            "league_avg": {"xG_per_90": 1.35, "Touches_in_box_per_90": 20.0, "PPDA": 12.0},
        }
        h = p_home or default_profile
        a = p_away or default_profile

        lg_avg = h.get("league_avg") or a.get("league_avg") or default_profile["league_avg"]
        base_xg = max(float(lg_avg.get("xG_per_90", 1.35)), 0.5)
        base_box = max(float(lg_avg.get("Touches_in_box_per_90", 20.0)), 5.0)

        # Sönümlenmiş (damped) hücum/savunma/kutu oranları — Dixon-Coles'u ezmeden ince ayar yapar
        h_att_factor = (h["xg_per_90"] / base_xg) ** 0.18
        h_box_factor = (h["touches_in_box"] / base_box) ** 0.10
        a_def_factor = (a["goals_conceded_per_90"] / base_xg) ** 0.14

        a_att_factor = (a["xg_per_90"] / base_xg) ** 0.18
        a_box_factor = (a["touches_in_box"] / base_box) ** 0.10
        h_def_factor = (h["goals_conceded_per_90"] / base_xg) ** 0.14

        # Pres vs Pas Kalitesi Etkileşimi
        h_press_boost = 1.0
        if h["ppda"] < 10.5 and a["pass_acc_pct"] < 80.5:
            h_press_boost += 0.025
        elif a["ppda"] < 10.5 and h["pass_acc_pct"] < 80.5:
            h_press_boost -= 0.020

        a_press_boost = 1.0
        if a["ppda"] < 10.5 and h["pass_acc_pct"] < 80.5:
            a_press_boost += 0.025
        elif h["ppda"] < 10.5 and a["pass_acc_pct"] < 80.5:
            a_press_boost -= 0.020

        if a["counter_share_pct"] > 5.0 and h["possession_pct"] > 58.0:
            a_press_boost += 0.020

        home_mult = float(np.clip(h_att_factor * h_box_factor * a_def_factor * h_press_boost, 0.86, 1.16))
        away_mult = float(np.clip(a_att_factor * a_box_factor * h_def_factor * a_press_boost, 0.86, 1.16))

        if home_mult > away_mult + 0.04:
            edge = f"{home_team} xG & ceza sahası üretiminde üstün (x{home_mult:.2f} vs x{away_mult:.2f})"
        elif away_mult > home_mult + 0.04:
            edge = f"{away_team} taktiksel verimlilik/geçiş oyununda üstün (x{away_mult:.2f} vs x{home_mult:.2f})"
        else:
            edge = "Taktiksel metriklerde dengeli eşleşme"

        return {
            "home_profile": p_home,
            "away_profile": p_away,
            "home_tactical_multiplier": round(home_mult, 3),
            "away_tactical_multiplier": round(away_mult, 3),
            "tactical_edge": edge,
        }
