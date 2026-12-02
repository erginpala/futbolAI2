import json
import os
import re
import sys
import textwrap

try:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

from prediction_service import LEAGUES, PredictionService
from update_data import run_full_update

try:
    from colorama import Fore, Style, init
    init(autoreset=True)
except ImportError:
    class DummyColor:
        def __getattr__(self, name):
            return ""
    Fore = DummyColor()
    Style = DummyColor()

LEAGUES_MENU = {
    idx: {"name": info["name"], "code": code, "country": info["country"]}
    for idx, (code, info) in enumerate(LEAGUES.items(), start=1)
}

_ANSI_RE = re.compile(r'\x1b\[[0-9;]*m')


def clear_screen():
    os.system('cls' if os.name == 'nt' else 'clear')


def _visible_len(s: str) -> int:
    return len(_ANSI_RE.sub('', s))


def _make_bar(pct: float, length: int = 12) -> str:
    filled = max(0, min(length, int(round((pct / 100.0) * length))))
    return "█" * filled + "░" * (length - filled)


def _box_line(text: str, width: int = 72, border_color: str = Fore.CYAN) -> str:
    vis = _visible_len(text)
    pad = max(0, width - 4 - vis)
    return border_color + "│" + Style.RESET_ALL + " " + text + (" " * pad) + " " + border_color + "│" + Style.RESET_ALL


def _box_top(title: str, width: int = 72, color: str = Fore.CYAN) -> str:
    inner = f"─ {title} "
    dash_count = max(0, width - 2 - _visible_len(inner))
    return color + "┌" + inner + ("─" * dash_count) + "┐" + Style.RESET_ALL


def _two_col_top(t1_str: str, t2_str: str, w1: int = 32, w2: int = 33, color: str = Fore.MAGENTA) -> str:
    l_prefix = "─ EV: "
    l_inner = f"{t1_str.upper()}"[: w1 - 6]
    l_dashes = max(1, (w1 + 2) - len(l_prefix) - len(l_inner))
    left_part = l_prefix + l_inner + ("─" * l_dashes)

    r_prefix = "─ DEP: "
    r_inner = f"{t2_str.upper()}"[: w2 - 7]
    r_dashes = max(1, (w2 + 2) - len(r_prefix) - len(r_inner))
    right_part = r_prefix + r_inner + ("─" * r_dashes)

    return color + "┌" + left_part + "┬" + right_part + "┐" + Style.RESET_ALL


def _two_col_row(col1: str, col2: str, w1: int = 32, w2: int = 33, border_color: str = Fore.MAGENTA) -> str:
    vis1 = _visible_len(col1)
    vis2 = _visible_len(col2)
    pad1 = max(0, w1 - vis1)
    pad2 = max(0, w2 - vis2)
    return (
        border_color + "│" + Style.RESET_ALL + " " + col1 + (" " * pad1) + " "
        + border_color + "│" + Style.RESET_ALL + " " + col2 + (" " * pad2) + " "
        + border_color + "│" + Style.RESET_ALL
    )


def _three_col_row(c1: str, c2: str, c3: str, w1: int = 20, w2: int = 21, w3: int = 21, border_color: str = Fore.CYAN) -> str:
    vis1 = _visible_len(c1)
    vis2 = _visible_len(c2)
    vis3 = _visible_len(c3)
    pad1 = max(0, w1 - vis1)
    pad2 = max(0, w2 - vis2)
    pad3 = max(0, w3 - vis3)
    return (
        border_color + "│" + Style.RESET_ALL + " " + c1 + (" " * pad1) + " "
        + border_color + "│" + Style.RESET_ALL + " " + c2 + (" " * pad2) + " "
        + border_color + "│" + Style.RESET_ALL + " " + c3 + (" " * pad3) + " "
        + border_color + "│" + Style.RESET_ALL
    )


def _safe_print(text: str):
    enc = getattr(sys.stdout, "encoding", None) or "utf-8"
    try:
        print(text)
    except UnicodeEncodeError:
        print(text.encode(enc, errors="replace").decode(enc, errors="replace"))


def _parse_market_odds(raw_value: str):
    if not raw_value.strip():
        return None
    normalized = raw_value.replace(";", ",").replace(" ", ",")
    parts = [part.strip() for part in normalized.split(",") if part.strip()]
    if len(parts) != 3:
        raise ValueError("Üç oran gerekli: ev, beraberlik, deplasman.")
    odds = tuple(float(part.replace(",", ".")) for part in parts)
    if any(value <= 1.0 for value in odds):
        raise ValueError("Ondalık oranların her biri 1'den büyük olmalı.")
    return odds


def _parse_two_way_odds(raw_value: str):
    if not raw_value.strip():
        return None
    normalized = raw_value.replace(";", ",").replace(" ", ",")
    parts = [part.strip() for part in normalized.split(",") if part.strip()]
    if len(parts) != 2:
        raise ValueError("İki oran gerekli: 2.5 Üst, 2.5 Alt.")
    odds = tuple(float(part.replace(",", ".")) for part in parts)
    if any(value <= 1.0 for value in odds):
        raise ValueError("Ondalık oranların her biri 1'den büyük olmalı.")
    return odds


def print_menu():
    _safe_print(f"{Fore.CYAN}╔══════════════════════════════════════════════════════════════════════╗{Style.RESET_ALL}")
    _safe_print(f"{Fore.CYAN}║{Style.RESET_ALL}   {Fore.WHITE}{Style.BRIGHT}⚽  FUTBOL AI QUANT ENGINE v10 (1X2 + 2.5 A/Ü ML + BETFAIR + ROI){Style.RESET_ALL}  {Fore.CYAN}║{Style.RESET_ALL}")
    _safe_print(f"{Fore.CYAN}╚══════════════════════════════════════════════════════════════════════╝{Style.RESET_ALL}\n")
    _safe_print(f"{Fore.YELLOW}Mevcut Ligler:{Style.RESET_ALL}")
    keys = sorted(LEAGUES_MENU.keys())
    half = (len(keys) + 1) // 2
    for i in range(half):
        k1 = keys[i]
        left = f"  {k1:2d}. {LEAGUES_MENU[k1]['name']:<24}"
        if i + half < len(keys):
            k2 = keys[i + half]
            right = f"  {k2:2d}. {LEAGUES_MENU[k2]['name']}"
        else:
            right = ""
        _safe_print(left + right)

    _safe_print(f"\n  {Fore.MAGENTA}77. Geçmiş Sezon Gerçek Kasa / Walk-Forward ROI Kanıt Raporu{Style.RESET_ALL}")
    _safe_print(f"  {Fore.GREEN}88. Haftanın Değerli (+EV) Fikstürlerini Tara (1X2 + 2.5 Alt/Üst){Style.RESET_ALL}")
    _safe_print(f"  {Fore.CYAN}99. Verileri, Canlı Fikstürü & DataMB'yi Güncelle{Style.RESET_ALL}")
    _safe_print(f"   {Fore.RED}0. Çıkış{Style.RESET_ALL}\n")


def render_prediction_report(res: dict):
    W = 72
    w1, w2 = 32, 33
    cw1, cw2, cw3 = 20, 21, 21

    t1 = res["home_team"]
    t2 = res["away_team"]
    league_name = res["league_name"]
    league_code = res["league_code"]
    dc_params = res["dc_params"]
    base_probs = res["base_probs"]
    ml_probs = res["ml_probs"]
    pure_probs = res["pure_probs"]
    market_probs = res["market_probs"]
    bfe_probs = res.get("bfe_probs")
    final_probs = res["final_probs"]
    market_odds = res["market_odds"]
    fair_odds = res["fair_odds"]
    ev_edges = res["ev_edges"]
    kelly_values = res["kelly_values"]
    signals_1x2 = res.get("signals_1x2")
    ou25_odds = res.get("ou25_odds")
    ou25_fair = res.get("ou25_fair_odds")
    ou25_edges = res.get("ou25_ev_edges")
    ou25_kellys = res.get("ou25_kelly_values")
    signals_ou25 = res.get("signals_ou25")
    suspicious_warnings = res.get("suspicious_warnings") or []
    risk = res["risk"]
    mf = res["match_features"]
    tac = res["tactical_impact"]

    p_1 = final_probs["HomeWin"] * 100.0
    p_x = final_probs["Draw"] * 100.0
    p_2 = final_probs["AwayWin"] * 100.0

    # ── CARD 1: MAÇ BAŞLIĞI ──────────────────────────────────────────
    _safe_print("\n" + Fore.CYAN + "╔" + "═" * (W - 2) + "╗" + Style.RESET_ALL)
    match_title = f"⚽  {t1.upper()}   vs   {t2.upper()}"
    _safe_print(Fore.CYAN + "║" + Style.RESET_ALL + Fore.WHITE + Style.BRIGHT + match_title.center(W - 2) + Style.RESET_ALL + Fore.CYAN + "║" + Style.RESET_ALL)
    league_sub = f"{league_name} ({league_code}) • Quant v10 Match & Exchange Intelligence"
    _safe_print(Fore.CYAN + "║" + Style.RESET_ALL + Fore.YELLOW + league_sub.center(W - 2) + Style.RESET_ALL + Fore.CYAN + "║" + Style.RESET_ALL)
    _safe_print(Fore.CYAN + "╚" + "═" * (W - 2) + "╝" + Style.RESET_ALL)

    # ── CARD 2: MODEL & ENSEMBLE KALİBRASYONU ────────────────────────
    _safe_print("\n" + _box_top("MODEL & BETFAIR BORSA KALİBRASYONU", W, Fore.CYAN))
    dc_tag = "Dixon-Coles MLE" if res["dc_ok"] else "Ağırlıklı Poisson"
    blend_pct = res["blend_alpha"] * 100.0
    o25_ml_pct = res.get("over25_blend_alpha", 0.0) * 100.0
    src_lbl = res.get("sharp_source") or "Shin"
    mkt_pct = (res["market_alpha"] * 100.0) if market_probs else 0.0
    _safe_print(_box_line(f"Aktif Motor : {Fore.GREEN}{dc_tag} + 1X2-ML(%{blend_pct:.0f}) + 2.5-ML(%{o25_ml_pct:.0f}) + {src_lbl}(%{mkt_pct:.0f}){Style.RESET_ALL}", W, Fore.CYAN))
    if res["dc_ok"] and dc_params:
        _safe_print(_box_line(f"Dixon-Coles : ρ = {dc_params['rho']:+.3f}  │  İç Saha Avantajı = {dc_params['home_adv']:+.3f}", W, Fore.CYAN))

    _safe_print(_box_line(f"Taban (DC)  : %{base_probs['HomeWin']*100:4.1f} (1)  │  %{base_probs['Draw']*100:4.1f} (X)  │  %{base_probs['AwayWin']*100:4.1f} (2)", W, Fore.CYAN))
    if ml_probs:
        _safe_print(_box_line(f"Saf ML Ens. : %{ml_probs['HomeWin']*100:4.1f} (1)  │  %{ml_probs['Draw']*100:4.1f} (X)  │  %{ml_probs['AwayWin']*100:4.1f} (2)", W, Fore.CYAN))
    _safe_print(_box_line(f"Saf Hibrit  : %{pure_probs['HomeWin']*100:4.1f} (1)  │  %{pure_probs['Draw']*100:4.1f} (X)  │  %{pure_probs['AwayWin']*100:4.1f} (2)", W, Fore.CYAN))
    if bfe_probs:
        _safe_print(_box_line(f"Betfair BFE : %{bfe_probs['HomeWin']*100:4.1f} (1)  │  %{bfe_probs['Draw']*100:4.1f} (X)  │  %{bfe_probs['AwayWin']*100:4.1f} (2)", W, Fore.CYAN))
    elif market_probs:
        _safe_print(_box_line(f"Shin Piyasa : %{market_probs['HomeWin']*100:4.1f} (1)  │  %{market_probs['Draw']*100:4.1f} (X)  │  %{market_probs['AwayWin']*100:4.1f} (2)", W, Fore.CYAN))
    if market_probs:
        _safe_print(_box_line(Fore.GREEN + f"Nihai Karar : %{p_1:4.1f} (1)  │  %{p_x:4.1f} (X)  │  %{p_2:4.1f} (2)" + Style.RESET_ALL, W, Fore.CYAN))
    _safe_print(Fore.CYAN + "└" + "─" * (W - 2) + "┘" + Style.RESET_ALL)

    # ── ŞÜPHELİ ORAN / SAKATLIK TUZAĞI UYARISI (VARSA) ───────────────
    if suspicious_warnings:
        _safe_print("\n" + _box_top("⚠ BETFAIR BORSA & ŞÜPHELİ ORAN (TUZAK) UYARISI", W, Fore.RED))
        for warn in suspicious_warnings:
            for wl in textwrap.wrap(warn, width=W - 6):
                _safe_print(_box_line(Fore.YELLOW + "  " + wl + Style.RESET_ALL, W, Fore.RED))
        _safe_print(_box_line(Fore.RED + "  -> Bu sinyallerde Kelly payı otomatik %0'a kilitlendi (Kadro kontrolü şart!)." + Style.RESET_ALL, W, Fore.RED))
        _safe_print(Fore.RED + "└" + "─" * (W - 2) + "┘" + Style.RESET_ALL)

    # ── CARD 3: FORM, ELO, EWMA xG & DATAMB TAKTİK ANALİZİ ──────────
    _safe_print("\n" + _two_col_top(t1, t2, w1, w2, Fore.MAGENTA))

    h_elo = f"Elo    : {mf.get('home_elo', 1500):.0f} ({mf.get('home_elo_trend_5', 0)*100:+.0f} son 5)"
    a_elo = f"Elo    : {mf.get('away_elo', 1500):.0f} ({mf.get('away_elo_trend_5', 0)*100:+.0f} son 5)"
    _safe_print(_two_col_row(h_elo, a_elo, w1, w2, Fore.MAGENTA))

    h_form = f"Son 5  : {mf.get('display_home_last5_points', 0):.0f}P ({mf.get('display_home_last5_scored', 0):.0f}A / {mf.get('display_home_last5_conceded', 0):.0f}Y)"
    a_form = f"Son 5  : {mf.get('display_away_last5_points', 0):.0f}P ({mf.get('display_away_last5_scored', 0):.0f}A / {mf.get('display_away_last5_conceded', 0):.0f}Y)"
    _safe_print(_two_col_row(h_form, a_form, w1, w2, Fore.MAGENTA))

    h_ew = f"EWMA8  : {mf.get('home_goals_ewma_8', 0):.2f}G / {mf.get('home_xg_ewma_8', 0):.2f} xG"
    a_ew = f"EWMA8  : {mf.get('away_goals_ewma_8', 0):.2f}G / {mf.get('away_xg_ewma_8', 0):.2f} xG"
    _safe_print(_two_col_row(h_ew, a_ew, w1, w2, Fore.MAGENTA))

    h_o25 = f"2.5Üst%: Son 10 maç %{mf.get('home_over25_rate_10', 0.5)*100:.0f}"
    a_o25 = f"2.5Üst%: Son 10 maç %{mf.get('away_over25_rate_10', 0.5)*100:.0f}"
    _safe_print(_two_col_row(h_o25, a_o25, w1, w2, Fore.MAGENTA))

    h_adj = f"Düz.Güç: Hüc {mf.get('home_adj_attack', 0):.2f} • Sav {mf.get('home_adj_defense', 0):.2f}"
    a_adj = f"Düz.Güç: Hüc {mf.get('away_adj_attack', 0):.2f} • Sav {mf.get('away_adj_defense', 0):.2f}"
    _safe_print(_two_col_row(h_adj, a_adj, w1, w2, Fore.MAGENTA))

    if tac and tac.get("home_profile") and tac.get("away_profile"):
        hp = tac["home_profile"]
        ap = tac["away_profile"]
        _safe_print(Fore.MAGENTA + "├" + "─" * (w1 + 2) + "┼" + "─" * (w2 + 2) + "┤" + Style.RESET_ALL)
        _safe_print(_two_col_row(
            f"DataMB : {hp['xg_per_90']:.2f} xG (Yen {hp['goals_conceded_per_90']:.2f})",
            f"DataMB : {ap['xg_per_90']:.2f} xG (Yen {ap['goals_conceded_per_90']:.2f})",
            w1, w2, Fore.MAGENTA
        ))
        _safe_print(_two_col_row(
            f"Pres   : {hp['ppda']:.1f} PPDA ({hp['pressing_style'][:10]})",
            f"Pres   : {ap['ppda']:.1f} PPDA ({ap['pressing_style'][:10]})",
            w1, w2, Fore.MAGENTA
        ))
        _safe_print(Fore.MAGENTA + "├" + "─" * (W - 2) + "┤" + Style.RESET_ALL)
        for ew in textwrap.wrap(f"🎯 {tac['tactical_edge']}", width=W - 4):
            _safe_print(_box_line(Fore.YELLOW + ew + Style.RESET_ALL, W, Fore.MAGENTA))

    _safe_print(Fore.MAGENTA + "└" + "─" * (W - 2) + "┘" + Style.RESET_ALL)

    # ── CARD 4: MAÇ SONUCU TAHMİNİ (1X2) ─────────────────────────────
    _safe_print("\n" + _box_top("MAÇ SONUCU TAHMİNİ (1X2)", W, Fore.GREEN))
    rows_1x2 = [
        ("[1] Ev Galibiyeti ", p_1, fair_odds[0], 0, Fore.GREEN),
        ("[X] Beraberlik    ", p_x, fair_odds[1], 1, Fore.YELLOW),
        ("[2] Dep Galibiyeti", p_2, fair_odds[2], 2, Fore.CYAN),
    ]
    for idx_r, (lbl, pct, f_odd, idx_k, col) in enumerate(rows_1x2):
        val_tag = ""
        m_str = ""
        if market_odds and ev_edges:
            m_str = f" │ Büro: {market_odds[idx_k]:.2f}"
            edge = ev_edges[idx_k]
            is_trap = bool(signals_1x2 and signals_1x2[idx_k]["is_suspicious_trap"])
            if is_trap and edge >= 0.025:
                val_tag = f" ──► {Fore.RED}⚠ ŞÜPHELİ ORAN / TUZAK{Style.RESET_ALL}"
            elif edge >= 0.03:
                bfe_ok = " (Borsa✓)" if (signals_1x2 and signals_1x2[idx_k]["sharp_confirmed"]) else ""
                val_tag = f" ──► {Fore.GREEN}★ DEĞERLİ (+{edge*100:.1f}% EV){bfe_ok}{Style.RESET_ALL}"
            elif edge <= -0.05:
                val_tag = f" ──► {Fore.RED}Değersiz ({edge*100:+.1f}%){Style.RESET_ALL}"
            else:
                val_tag = f" ──► Nötr ({edge*100:+.1f}%)"
        _safe_print(_box_line(f"{col}{lbl}{Style.RESET_ALL} : %{pct:5.1f}  {_make_bar(pct, 16)}", W, Fore.GREEN))
        _safe_print(_box_line(f"    Adil Oran: {f_odd:.2f}{m_str}{val_tag}", W, Fore.GREEN))
        if idx_r < 2:
            _safe_print(_box_line("", W, Fore.GREEN))
    _safe_print(Fore.GREEN + "└" + "─" * (W - 2) + "┘" + Style.RESET_ALL)

    # ── CARD 5: GOL BEKLENTİSİ, 2.5 ALT/ÜST ML & SKOR MATRİSİ ────────
    over25 = res["over25_prob"]
    over35 = res["over35_prob"]
    btts = res["btts_prob"]
    _safe_print("\n" + _box_top("GOL BEKLENTİSİ, 2.5 ALT/ÜST ML & SKOR MATRİSİ", W, Fore.CYAN))
    _safe_print(_box_line(f"Beklenen Gol (xG/λ): {t1[:18]} {res['home_xg']:.2f}  ──  {res['away_xg']:.2f} {t2[:18]}", W, Fore.CYAN))
    _safe_print(_box_line(f"İlk Yarı Gol (xG)  : Ev {res['home_ht_xg']:.2f}  vs  Dep {res['away_ht_xg']:.2f}  (En Olası İY: {res['ht_home']}-{res['ht_away']})", W, Fore.CYAN))
    _safe_print(Fore.CYAN + "├" + "─" * (w1 + 2) + "┼" + "─" * (w2 + 2) + "┤" + Style.RESET_ALL)
    _safe_print(_two_col_row(f"Üst 2.5 : %{over25*100:4.1f} (Adil {ou25_fair[0]:.2f})", f"Alt 2.5 : %{(1-over25)*100:4.1f} (Adil {ou25_fair[1]:.2f})", w1, w2, Fore.CYAN))
    if ou25_odds and ou25_edges:
        o_trap0 = bool(signals_ou25 and signals_ou25[0]["is_suspicious_trap"])
        o_trap1 = bool(signals_ou25 and signals_ou25[1]["is_suspicious_trap"])
        t0 = f"{Fore.RED}⚠Tuzak{Style.RESET_ALL}" if (o_trap0 and ou25_edges[0] >= 0.025) else (f"{Fore.GREEN}★+{ou25_edges[0]*100:.1f}%EV{Style.RESET_ALL}" if ou25_edges[0] >= 0.03 else f"{ou25_edges[0]*100:+.1f}%")
        t1_s = f"{Fore.RED}⚠Tuzak{Style.RESET_ALL}" if (o_trap1 and ou25_edges[1] >= 0.025) else (f"{Fore.GREEN}★+{ou25_edges[1]*100:.1f}%EV{Style.RESET_ALL}" if ou25_edges[1] >= 0.03 else f"{ou25_edges[1]*100:+.1f}%")
        _safe_print(_two_col_row(f"Büro Üst: {ou25_odds[0]:.2f} ──► {t0}", f"Büro Alt: {ou25_odds[1]:.2f} ──► {t1_s}", w1, w2, Fore.CYAN))
    _safe_print(_two_col_row(f"Üst 3.5 : %{over35*100:4.1f}  {_make_bar(over35*100, 8)}", f"Alt 3.5 : %{(1-over35)*100:4.1f}  {_make_bar((1-over35)*100, 8)}", w1, w2, Fore.CYAN))
    _safe_print(_two_col_row(f"KG Var  : %{btts*100:4.1f}  {_make_bar(btts*100, 8)}", f"KG Yok  : %{(1-btts)*100:4.1f}  {_make_bar((1-btts)*100, 8)}", w1, w2, Fore.CYAN))
    _safe_print(Fore.CYAN + "├" + "─" * (W - 2) + "┤" + Style.RESET_ALL)
    _safe_print(_box_line(Fore.WHITE + Style.BRIGHT + "En Olası Skor Dağılımı (Top 12 Skor):" + Style.RESET_ALL, W, Fore.CYAN))
    top_scores = res["top_scores"]
    for row_i in range(0, min(12, len(top_scores)), 3):
        sub = top_scores[row_i : row_i + 3]
        items = [f"{h}-{a} : %{pr*100:4.1f}" for h, a, pr in sub]
        while len(items) < 3:
            items.append("")
        _safe_print(_three_col_row(items[0], items[1], items[2], cw1, cw2, cw3, Fore.CYAN))
    _safe_print(Fore.CYAN + "└" + "─" * (W - 2) + "┘" + Style.RESET_ALL)

    # ── CARD 6: İLK YARI & İY/MS (9'LU TABLO) ────────────────────────
    ht_res = res["ht_results"]
    ht_ft = res["ht_ft_probs"]
    _safe_print("\n" + _box_top("İLK YARI & İY/MS (9'LU TABLO)", W, Fore.YELLOW))
    _safe_print(_box_line(f"İlk Yarı Sonucu: İY 1: %{ht_res['1']*100:4.1f} │ İY X: %{ht_res['X']*100:4.1f} │ İY 2: %{ht_res['2']*100:4.1f}", W, Fore.YELLOW))
    _safe_print(Fore.YELLOW + "├" + "─" * (W - 2) + "┤" + Style.RESET_ALL)
    combos = ["1/1", "X/1", "2/1", "1/X", "X/X", "2/X", "1/2", "X/2", "2/2"]
    for row_i in range(0, 9, 3):
        items = []
        for code_key in combos[row_i : row_i + 3]:
            pr = ht_ft.get(code_key, 0.0) * 100.0
            bar = "█" * int(round(pr / 5.0))
            items.append(f"{code_key} %{pr:4.1f} {bar}")
        _safe_print(_three_col_row(items[0], items[1], items[2], cw1, cw2, cw3, Fore.YELLOW))
    _safe_print(Fore.YELLOW + "└" + "─" * (W - 2) + "┘" + Style.RESET_ALL)

    # ── CARD 7: KELLY & MONTE CARLO RİSK YÖNETİMİ ────────────────────
    if (market_odds and kelly_values) or (ou25_odds and ou25_kellys):
        _safe_print("\n" + _box_top("PORTFÖY & RİSK YÖNETİMİ (TUZAK FİLTRELİ YARIM KELLY)", W, Fore.GREEN))
        if market_odds and kelly_values:
            labels = ("Ev Sahibi (1)", "Beraberlik (X)", "Deplasman (2)")
            for i in range(3):
                frac = kelly_values[i]
                odd = market_odds[i]
                amt = frac * 1000.0
                badge = f"{Fore.GREEN}★ ÖNERİLEN{Style.RESET_ALL}" if frac > 0 and ev_edges[i] >= 0.03 else f"{Fore.WHITE}Pas Geç{Style.RESET_ALL}"
                _safe_print(_box_line(f"{labels[i]:<14} : Oran {odd:4.2f}  │  Pay %{frac*100:4.1f} ──► {amt:5.1f} TL [{badge}]", W, Fore.GREEN))
        if ou25_odds and ou25_kellys and ou25_edges:
            ou_lbls = ("2.5 Üst       ", "2.5 Alt       ")
            for i in range(2):
                frac = ou25_kellys[i]
                odd = ou25_odds[i]
                amt = frac * 1000.0
                badge = f"{Fore.GREEN}★ ÖNERİLEN{Style.RESET_ALL}" if frac > 0 and ou25_edges[i] >= 0.03 else f"{Fore.WHITE}Pas Geç{Style.RESET_ALL}"
                _safe_print(_box_line(f"{ou_lbls[i]} : Oran {odd:4.2f}  │  Pay %{frac*100:4.1f} ──► {amt:5.1f} TL [{badge}]", W, Fore.GREEN))

        if risk and risk["Has_Value_Bet"]:
            _safe_print(Fore.GREEN + "├" + "─" * (W - 2) + "┤" + Style.RESET_ALL)
            _safe_print(_box_line(Fore.WHITE + Style.BRIGHT + "Monte Carlo Simülasyonu (10.000 Yol × 100 Bahis, 10 TL Sabit):" + Style.RESET_ALL, W, Fore.GREEN))
            _safe_print(_box_line(f"  • Seçilen Taraf        : {Fore.GREEN}{risk['Bet_Side']}{Style.RESET_ALL}", W, Fore.GREEN))
            _safe_print(_box_line(f"  • Beklenen Kâr         : +{risk['Expected_Profit_Per_Bet']:.2f} TL / bahis (Sharpe: {risk['Sharpe_Ratio']:.2f})", W, Fore.GREEN))
            _safe_print(_box_line(f"  • Beklenen Bakiye      : {risk['Expected_Final_Bankroll']:.1f} TL (Başlangıç: 1,000 TL)", W, Fore.GREEN))
            _safe_print(_box_line(f"  • Maksimum Düşüş (DD)  : -{risk['Mean_Max_Drawdown']:.1f} TL (%95 Güven: -{risk['Max_Drawdown_P95']:.1f} TL)", W, Fore.GREEN))
        _safe_print(Fore.GREEN + "└" + "─" * (W - 2) + "┘" + Style.RESET_ALL)

    # ── CARD 8: QUANT ANALİST YORUMU ─────────────────────────────────
    _safe_print("\n" + _box_top("QUANT MAÇ ANALİSTİ RAPORU", W, Fore.GREEN))
    for raw_line in res["commentary"].splitlines():
        stripped = raw_line.rstrip()
        if not stripped:
            _safe_print(_box_line("", W, Fore.GREEN))
            continue
        if stripped.strip().startswith("[+]"):
            _safe_print(_box_line(Fore.CYAN + Style.BRIGHT + stripped.strip() + Style.RESET_ALL, W, Fore.GREEN))
            continue
        for w in textwrap.wrap(stripped.strip(), width=W - 6):
            _safe_print(_box_line("  " + w, W, Fore.GREEN))
    _safe_print(Fore.GREEN + "└" + "─" * (W - 2) + "┘" + Style.RESET_ALL)

    # ── CARD 9: ADİL ORANA GÖRE 6 MARKET OYNA / OYNAMA TABLOSU ───────
    six_decisions = res.get("six_market_decisions") or []
    if six_decisions:
        def _fmt_fair_pair(f_odd: float, m_odd: float) -> str:
            f_str = f"{f_odd:4.2f}" if f_odd < 10.0 else f"{f_odd:4.1f}"
            m_str = f"{m_odd:4.2f}" if m_odd < 10.0 else f"{m_odd:4.1f}"
            return f"{f_str} ({m_str}+)"

        _safe_print("\n" + _box_top("ADİL ORANA GÖRE 6 MARKET OYNA / OYNAMA TABLOSU", W, Fore.CYAN))
        header_txt = f"{'Grp':<4}{'Tercih':<17}{'Olas.':<6}{'Adil (Min+)':<13}{'Sistem Kararı'}"
        _safe_print(_box_line(Fore.WHITE + Style.BRIGHT + header_txt + Style.RESET_ALL, W, Fore.CYAN))
        _safe_print(Fore.CYAN + "├" + "─" * (W - 2) + "┤" + Style.RESET_ALL)

        prev_group = None
        for item in six_decisions:
            grp = item.get("group", 0)
            if prev_group is not None and grp != prev_group:
                _safe_print(Fore.CYAN + "├" + "─" * (W - 2) + "┤" + Style.RESET_ALL)
            grp_tag = f"[{grp}] " if grp != prev_group else "    "
            prev_group = grp

            action = item["action"]
            if action == "OYNA":
                icon = "★" if item.get("market_odd") else "✓"
                col = Fore.GREEN
            elif action == "ORANA GÖRE":
                icon = "⚖"
                col = Fore.YELLOW
            else:
                icon = "✗"
                col = Fore.RED

            pick_s = f"{item['pick']:<16}"
            prob_s = f"%{item['prob'] * 100:4.1f}"
            fair_s = _fmt_fair_pair(item["fair_odd"], item["min_value_odd"])
            verd_s = f"{col}{icon} {item['verdict']}{Style.RESET_ALL}"
            line_s = f"{grp_tag}{col}{pick_s}{Style.RESET_ALL} {prob_s} {fair_s:<12} {verd_s}"
            _safe_print(_box_line(line_s, W, Fore.CYAN))

        _safe_print(Fore.CYAN + "├" + "─" * (W - 2) + "┤" + Style.RESET_ALL)
        _safe_print(
            _box_line(
                Fore.YELLOW + "Not: Büro oranınız 'Min+' değerinin üzerindeyse +EV değer taşır." + Style.RESET_ALL,
                W,
                Fore.CYAN,
            )
        )
        _safe_print(Fore.CYAN + "└" + "─" * (W - 2) + "┘" + Style.RESET_ALL)


def run_roi_report_ui():
    clear_screen()
    _safe_print(f"{Fore.MAGENTA}╔════════════════════════════════════════════════════════════════════════════════════════╗{Style.RESET_ALL}")
    _safe_print(f"{Fore.MAGENTA}║{Style.RESET_ALL}       {Fore.WHITE}{Style.BRIGHT}📊 GEÇMİŞ SEZON GERÇEK KASA / WALK-FORWARD ROI KANIT RAPORU (v10){Style.RESET_ALL}              {Fore.MAGENTA}║{Style.RESET_ALL}")
    _safe_print(f"{Fore.MAGENTA}╚════════════════════════════════════════════════════════════════════════════════════════╝{Style.RESET_ALL}\n")

    bt_path = "backtest_results.txt"
    data = None
    if os.path.exists(bt_path):
        try:
            with open(bt_path, encoding="utf-8") as f:
                raw = f.read()
            idx = raw.find("{")
            if idx != -1:
                data = json.loads(raw[idx:])
        except Exception:
            data = None

    if not data or "ROI_Simulation" not in next(iter(next(iter(data.values()), {}).values()), {}):
        _safe_print(f"{Fore.YELLOW}[!] Güncel ROI raporu bulunamadı. Şimdi 6 büyük ligde hesaplanıyor...{Style.RESET_ALL}\n")
        from backtest_runner import run_multi_league_backtest
        data = run_multi_league_backtest(["E0", "D1", "SP1", "I1", "F1", "T1"])

    for season_key, lg_map in data.items():
        if not isinstance(lg_map, dict):
            continue
        _safe_print(f"{Fore.CYAN}{Style.BRIGHT}▶ TEST SEZONU: {season_key} (Eğitim: Yalnızca Önceki Sezonlar — %0 Veri Sızıntısı){Style.RESET_ALL}")
        _safe_print("─" * 98)
        _safe_print(
            f"{'Lig':<5} {'Maç':<5} {'1X2%':<7} {'2.5A/Ü%':<8} {'KörFav ROI':<11} "
            f"{'1X2 +EV ROI':<14} {'2.5 +EV ROI':<14} {'Toplam Net':<11} {'Portföy ROI':<12} {'Durum'}"
        )
        _safe_print("─" * 98)

        tot_matches = 0
        tot_blind_bets = 0
        tot_blind_pnl = 0.0
        tot_comb_bets = 0
        tot_comb_pnl = 0.0
        tot_traps = 0

        for lg_code, m in lg_map.items():
            if not isinstance(m, dict) or "Hybrid" not in m:
                continue
            n_m = int(m.get("Total_Test_Fixtures", 0))
            acc_1x2 = m["Hybrid"]["Result_Accuracy"] * 100.0
            acc_o25 = m["Hybrid"].get("Over25_Accuracy", 0.0) * 100.0
            roi = m.get("ROI_Simulation", {})
            bl = roi.get("Blind_Favorite_1X2", {})
            q1 = roi.get("Quant_1X2_EV", {})
            qo = roi.get("Quant_OU25_EV", {})
            cb = roi.get("Combined_Portfolio", {})

            tot_matches += n_m
            tot_blind_bets += int(bl.get("Bets", 0))
            tot_blind_pnl += float(bl.get("Flat_Profit_Units", 0.0))
            tot_comb_bets += int(cb.get("Bets", 0))
            tot_comb_pnl += float(cb.get("Flat_Profit_Units", 0.0))
            tot_traps += int(cb.get("Filtered_Traps", 0))

            c_roi = float(cb.get("Flat_ROI_Pct", 0.0))
            status = f"{Fore.GREEN}★ KÂRLI{Style.RESET_ALL}" if c_roi > 0 else f"{Fore.YELLOW}Pas/Seçici{Style.RESET_ALL}"
            q1_str = f"%{q1.get('Flat_ROI_Pct', 0):+5.1f} ({q1.get('Bets', 0)})"
            qo_str = f"%{qo.get('Flat_ROI_Pct', 0):+5.1f} ({qo.get('Bets', 0)})"
            cb_col = Fore.GREEN if c_roi > 0 else Fore.RED

            _safe_print(
                f"{lg_code:<5} {n_m:<5d} %{acc_1x2:<6.1f} %{acc_o25:<7.1f} "
                f"%{bl.get('Flat_ROI_Pct', 0):+8.2f}   {q1_str:<14} {qo_str:<14} "
                f"{cb.get('Flat_Profit_Units', 0):+7.2f}u    "
                f"{cb_col}%{c_roi:+7.2f}{Style.RESET_ALL}    {status}"
            )

        _safe_print("─" * 98)
        blind_tot_roi = (tot_blind_pnl / tot_blind_bets * 100.0) if tot_blind_bets else 0.0
        comb_tot_roi = (tot_comb_pnl / tot_comb_bets * 100.0) if tot_comb_bets else 0.0
        _safe_print(
            f"TOPLAM ({tot_matches} maç) │ Kör Favori: {tot_blind_pnl:+.2f}u (%{blind_tot_roi:+.2f}) │ "
            f"Quant +EV ({tot_comb_bets} bahis, {tot_traps} şüpheli tuzak elendi): "
            f"{Fore.GREEN if tot_comb_pnl >= 0 else Fore.YELLOW}{tot_comb_pnl:+.2f} birim (%{comb_tot_roi:+.2f} ROI){Style.RESET_ALL}\n"
        )

    input("Menüye dönmek için Enter...")


def run_value_scanner_ui(service: PredictionService):
    clear_screen()
    _safe_print(f"{Fore.GREEN}╔════════════════════════════════════════════════════════════════════════════════════════╗{Style.RESET_ALL}")
    _safe_print(f"{Fore.GREEN}║{Style.RESET_ALL}     {Fore.WHITE}{Style.BRIGHT}🔥 HAFTANIN DEĞERLİ (+EV) MAÇ TARAMA MOTORU (1X2 + 2.5 ALT/ÜST + BETFAIR){Style.RESET_ALL}         {Fore.GREEN}║{Style.RESET_ALL}")
    _safe_print(f"{Fore.GREEN}╚════════════════════════════════════════════════════════════════════════════════════════╝{Style.RESET_ALL}\n")

    raw_fx = service.loader.load_upcoming_fixtures()
    if raw_fx.empty:
        _safe_print(f"{Fore.YELLOW}[!] Yerel bülten bulunamadı. Önce canlı bülten indiriliyor...{Style.RESET_ALL}")
        run_full_update(verbose=True)

    _safe_print("\nBültendeki oynanmamış maçlar, 1X2 + 2.5 Alt/Üst ve Betfair oranları taranıyor...")
    picks = service.scan_value_bets(min_ev=0.03, top_n=20, show_progress=True, include_ou25=True)
    stats = service.last_scan_stats
    _safe_print(
        f"\n  {Fore.CYAN}🛡 Tarama Özeti: {stats.get('scanned_matches', 0)} maç incelendi │ "
        f"Betfair Borsa & Sapma Filtresi {stats.get('filtered_traps', 0)} şüpheli/tuzak oranı eledi.{Style.RESET_ALL}"
    )

    if not picks:
        _safe_print(f"\n{Fore.YELLOW}Mevcut bültende tuzak filtresini geçen +%3 üzerinde +EV fırsatı bulunamadı.{Style.RESET_ALL}")
        input("\nMenüye dönmek için Enter...")
        return

    _safe_print(f"\n{Fore.GREEN}Doğrulanmış En Yüksek +EV Fırsatları (Top {len(picks)}):{Style.RESET_ALL}")
    _safe_print("─" * 98)
    _safe_print(f"{'#':<3} {'Tarih':<11} {'Lig':<5} {'Karşılaşma':<30} {'Market':<8} {'Tercih':<8} {'Oran':<6} {'Adil':<6} {'+EV':<8} {'Kelly':<6} {'Ref'}")
    _safe_print("─" * 98)
    for idx, p in enumerate(picks, 1):
        match_str = f"{p['home_team']} - {p['away_team']}"[:29]
        ref_tag = f"{Fore.GREEN}BFE✓{Style.RESET_ALL}" if p.get("sharp_confirmed") else p.get("sharp_source", "B365")[:5]
        _safe_print(
            f"{idx:<3} {p['date']:<11} {p['league_code']:<5} {match_str:<30} "
            f"{p.get('market_group', '1X2'):<8} {Fore.GREEN}{p['pick_code']:<8}{Style.RESET_ALL} "
            f"{p['market_odd']:<6.2f} {p['fair_odd']:<6.2f} "
            f"{Fore.GREEN}+%{p['ev_pct']:<6.1f}{Style.RESET_ALL} %{p['kelly_pct']:<5.1f} {ref_tag}"
        )
    _safe_print("─" * 98)
    input("\nMenüye dönmek için Enter...")


def main():
    service = PredictionService(n_seasons=7)

    while True:
        clear_screen()
        print_menu()
        choice = input(f"{Fore.YELLOW}Seçiminiz (1-22 Lig | 77: ROI Raporu | 88: +EV Tarama | 99: Güncelle | 0: Çıkış): {Style.RESET_ALL}").strip()

        if choice == '0':
            break
        if choice == '77':
            run_roi_report_ui()
            continue
        if choice == '88':
            run_value_scanner_ui(service)
            continue
        if choice == '99':
            run_full_update(verbose=True)
            service.invalidate_cache()
            input("\nDevam etmek için Enter...")
            continue

        try:
            choice_int = int(choice)
            if choice_int not in LEAGUES_MENU:
                print("Hatalı seçim!")
                input("Devam...")
                continue
        except ValueError:
            continue

        league_info = LEAGUES_MENU[choice_int]
        league_code = league_info["code"]
        print(f"\n[{league_info['name']}] verileri ve modelleri hazırlanıyor...")

        ctx = service.get_league_context(league_code, verbose=True)
        if not ctx or len(ctx["teams"]) < 2:
            print(f"Bu lig için yeterli veri bulunamadı ({league_code}).")
            input("Devam...")
            continue

        sorted_teams = ctx["teams"]
        upcoming = service.get_upcoming_league_fixtures(league_code)

        while True:
            clear_screen()
            _safe_print(f"{Fore.CYAN}Seçili Lig: {league_info['name']} ({league_code}){Style.RESET_ALL}\n")

            if upcoming:
                _safe_print(f"{Fore.GREEN}Yaklaşan Canlı Bülten Maçları (1X2 + Betfair + 2.5 A/Ü Oranlı — Örn: F1 yazın):{Style.RESET_ALL}")
                for idx_f, fx in enumerate(upcoming[:12], 1):
                    od = fx["market_odds"]
                    ou = fx.get("ou25_odds")
                    od_str = f"1X2:[{od[0]:.2f}/{od[1]:.2f}/{od[2]:.2f}]" if od else "[Oransız]"
                    ou_str = f" 2.5Ü/A:[{ou[0]:.2f}/{ou[1]:.2f}]" if ou else ""
                    _safe_print(f"  F{idx_f:<2d}. {fx['date']} {fx['time']:<5} {fx['home_team']} vs {fx['away_team']}  {Fore.YELLOW}{od_str}{ou_str}{Style.RESET_ALL}")
                print()

            _safe_print("Lig Takımları (Alfabetik):")
            half = (len(sorted_teams) + 1) // 2
            for i in range(half):
                left = f"  {i+1:2d}. {sorted_teams[i]:<24}"
                right = f"  {i+1+half:2d}. {sorted_teams[i+half]}" if i + half < len(sorted_teams) else ""
                print(left + right)
            print("\n  Q: Ana menüye dön")

            user_match = input("\nEv,Deplasman NUMARASI (örn: 1,5) veya Fikstür Kodu (örn: F1) [Q]: ").strip()
            if not user_match:
                continue
            if user_match.lower() == 'q':
                break

            t1 = t2 = None
            market_odds = None
            ou25_odds = None
            extra_kwargs = {}

            if user_match.upper().startswith("F") and upcoming:
                try:
                    f_idx = int(user_match[1:])
                    if 1 <= f_idx <= len(upcoming):
                        sel_fx = upcoming[f_idx - 1]
                        t1 = sel_fx["home_team"]
                        t2 = sel_fx["away_team"]
                        market_odds = sel_fx["market_odds"]
                        ou25_odds = sel_fx.get("ou25_odds")
                        extra_kwargs = {
                            "sharp_odds": sel_fx.get("sharp_odds"),
                            "sharp_source": sel_fx.get("sharp_source"),
                            "bfe_odds": sel_fx.get("bfe_odds"),
                            "sharp_ou25_odds": sel_fx.get("sharp_ou25_odds"),
                            "sharp_ou25_source": sel_fx.get("sharp_ou25_source"),
                            "bfe_ou25_odds": sel_fx.get("bfe_ou25_odds"),
                        }
                    else:
                        print("Fikstür numarası aralık dışı.")
                        input("Devam...")
                        continue
                except ValueError:
                    print("Geçersiz fikstür kodu.")
                    input("Devam...")
                    continue
            else:
                parts = [p.strip() for p in (user_match.split(",") if "," in user_match else user_match.split()) if p.strip()]
                if len(parts) != 2:
                    print("Format hatası. Örnek: 3,7 veya F1")
                    input("Devam...")
                    continue
                try:
                    i_home, i_away = int(parts[0]), int(parts[1])
                except ValueError:
                    print("Sadece sayı girebilirsiniz.")
                    input("Devam...")
                    continue
                if not (1 <= i_home <= len(sorted_teams)) or not (1 <= i_away <= len(sorted_teams)) or i_home == i_away:
                    print("Farklı ve geçerli takım numaraları seçiniz.")
                    input("Devam...")
                    continue

                t1 = sorted_teams[i_home - 1]
                t2 = sorted_teams[i_away - 1]

                while True:
                    raw_odds = input("\nGerçek piyasa 1-X-2 oranları (örn: 2.10,3.30,3.60) [boş: saf model]: ")
                    try:
                        market_odds = _parse_market_odds(raw_odds)
                        break
                    except ValueError as error:
                        print(f"Oran hatası: {error}")

                while True:
                    raw_ou = input("Gerçek 2.5 Üst, 2.5 Alt oranları (örn: 1.85,1.95) [boş: geç]: ")
                    try:
                        ou25_odds = _parse_two_way_odds(raw_ou)
                        break
                    except ValueError as error:
                        print(f"Oran hatası: {error}")

            res = service.predict_match(
                league_code,
                t1,
                t2,
                market_odds=market_odds,
                ou25_odds=ou25_odds,
                verbose=False,
                **extra_kwargs,
            )
            render_prediction_report(res)

            cont = input("\nAynı ligde başka maç: Enter | Ana menüye dön: Q  => ").strip().lower()
            if cont == 'q':
                break


if __name__ == "__main__":
    main()
