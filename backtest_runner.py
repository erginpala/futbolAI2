import json
from datetime import datetime, timezone

from evaluation import evaluate_score_accuracy


def run_multi_league_backtest(
    league_codes,
    test_seasons=("2025-2026", "2026-2027"),
    n_seasons=7,
    outfile="backtest_results.txt",
):
    all_results = {}
    print("========================================================================================")
    print("ÇOKLU LİG & ÇOKLU SEZON WALK-FORWARD BACKTEST + GERÇEK KASA (ROI) SİMÜLASYONU (v10)")
    print(f"Ligler: {', '.join(league_codes)}")
    print(f"Test Sezonları: {', '.join(test_seasons)}")
    print(f"Toplam Veri Sezon Sayısı: {n_seasons}")
    print("========================================================================================\n")

    summary_rows = []

    for season in test_seasons:
        all_results[season] = {}
        print(f"\n>>> SEZON: {season} <<<")
        for code in league_codes:
            print(f"\n--- [{code}] Sezon: {season} yürütülüyor ---")
            try:
                metrics = evaluate_score_accuracy(
                    league_code=code,
                    n_seasons=n_seasons,
                    include_dixon_coles=True,
                    test_season=season,
                )
                all_results[season][code] = metrics or {}
                if metrics and 'Baseline' in metrics and 'Hybrid' in metrics:
                    hyb_acc = metrics['Hybrid']['Result_Accuracy'] * 100
                    hyb_ll = metrics['Hybrid']['Log_Loss']
                    hyb_o25 = metrics['Hybrid'].get('Over25_Accuracy', 0) * 100
                    mkt_acc = metrics['Market_B365']['Result_Accuracy'] * 100
                    mkt_o25 = metrics['Market_B365'].get('Over25_Accuracy', 0) * 100
                    n_matches = metrics.get('Total_Test_Fixtures', 0)
                    roi = metrics.get('ROI_Simulation', {})
                    blind_roi = roi.get('Blind_Favorite_1X2', {}).get('Flat_ROI_Pct', 0.0)
                    q1x2 = roi.get('Quant_1X2_EV', {})
                    qou = roi.get('Quant_OU25_EV', {})
                    comb = roi.get('Combined_Portfolio', {})

                    summary_rows.append({
                        "Season": season,
                        "League": code,
                        "Matches": n_matches,
                        "Hybrid_1X2": hyb_acc,
                        "Market_1X2": mkt_acc,
                        "Hybrid_O25": hyb_o25,
                        "Market_O25": mkt_o25,
                        "Hybrid_LL": hyb_ll,
                        "Blind_ROI": blind_roi,
                        "Q1X2_Bets": q1x2.get("Bets", 0),
                        "Q1X2_ROI": q1x2.get("Flat_ROI_Pct", 0.0),
                        "QOU_Bets": qou.get("Bets", 0),
                        "QOU_ROI": qou.get("Flat_ROI_Pct", 0.0),
                        "Comb_Bets": comb.get("Bets", 0),
                        "Comb_Profit": comb.get("Flat_Profit_Units", 0.0),
                        "Comb_ROI": comb.get("Flat_ROI_Pct", 0.0),
                        "Traps": comb.get("Filtered_Traps", 0),
                    })
            except Exception as e:
                print(f"  [{code} - {season}] Hata oluştu: {e}")
                all_results[season][code] = {"error": str(e)}

    with open(outfile, "w", encoding="utf-8") as w:
        generated_at = datetime.now(timezone.utc).isoformat()
        w.write("CURRENT CODE WALK-FORWARD MULTI-LEAGUE MULTI-SEASON BACKTEST (v10)\n")
        w.write(f"GENERATED_AT_UTC={generated_at}\n")
        w.write(f"N_SEASONS={n_seasons}\n")
        w.write(f"TEST_SEASONS={list(test_seasons)}\n")
        w.write(f"LEAGUES={league_codes}\n\n")
        w.write(json.dumps(all_results, ensure_ascii=False, indent=2))

    print("\n=========================================================================================================")
    print("GENEL DOĞRULUK & GERÇEK KASA (ROI) ÖZET TABLOSU")
    print(f"{'Sezon':<9} | {'Lig':<3} | {'Maç':<4} | {'1X2 %':<6} | {'2.5A/Ü %':<8} | {'KörFav ROI':<10} | {'+EV Bahis':<9} | {'Net Birim':<9} | {'Portföy ROI':<11} | {'Tuzak'}")
    print("-" * 105)
    for row in summary_rows:
        print(
            f"{row['Season']:<9} | {row['League']:<3} | {row['Matches']:<4} | "
            f"%{row['Hybrid_1X2']:<5.1f} | %{row['Hybrid_O25']:<7.1f} | "
            f"%{row['Blind_ROI']:+8.2f}  | {row['Comb_Bets']:<9d} | "
            f"{row['Comb_Profit']:+8.2f}u | %{row['Comb_ROI']:+9.2f}  | {row['Traps']}"
        )
    print("=========================================================================================================")
    print(f"Detaylı sonuçlar kaydedildi: {outfile}")
    return all_results


if __name__ == "__main__":
    top_leagues = ["E0", "D1", "SP1", "I1", "F1", "T1"]
    run_multi_league_backtest(
        league_codes=top_leagues,
        test_seasons=("2025-2026", "2026-2027"),
        n_seasons=7,
        outfile="backtest_results.txt",
    )
