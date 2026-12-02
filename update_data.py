"""
update_data.py - Otomatik Maç Sonuçları, Canlı Fikstür & Oran ve DataMB Güncelleyici
====================================================================================
1. Öncelikle football-data.co.uk ana çoklu-lig dosyasını
   (mmz4281/2627/all-euro-data-2026-2027.xlsx — tüm 22 lig + HxG/AxG dahil) tek adımda
   indirir; ulaşılamazsa lig bazlı CSV dosyalarını tek tek birleştirir.
2. football-data.co.uk/fixtures.csv (veya fixtures.xlsx) üzerinden haftanın oynanacak
   maç bültenini ve gerçek piyasa oranlarını indirir.
3. DataMB 7 büyük lig taktik/xG veri tabanını günceller.
"""

import io
import os
import shutil
import time
import urllib.error
import urllib.request
from glob import glob

import pandas as pd

from data_loader import DataLoader
from datamb_loader import DataMBTacticalLoader

SUPPORTED_DIVISIONS = (
    "B1", "D1", "D2", "E0", "E1", "E2", "E3", "EC",
    "F1", "F2", "G1", "I1", "I2", "N1", "P1",
    "SC0", "SC1", "SC2", "SC3", "SP1", "SP2", "T1",
)

BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-GB,en;q=0.9,tr;q=0.8",
    "Referer": "https://www.football-data.co.uk/data.php",
}

FIXTURES_CSV_URL = "https://www.football-data.co.uk/fixtures.csv"
FIXTURES_XLSX_URL = "https://www.football-data.co.uk/fixtures.xlsx"
MASTER_XLSX_TEMPLATE = "https://www.football-data.co.uk/mmz4281/{season_code}/all-euro-data-{season_label}.xlsx"
SEASON_CSV_TEMPLATE = "https://www.football-data.co.uk/mmz4281/{season_code}/{div}.csv"


def _fetch_bytes(url: str, timeout: int = 15) -> tuple[bytes | None, str | None]:
    req = urllib.request.Request(url, headers=BROWSER_HEADERS)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status == 200:
                return resp.read(), None
            return None, f"HTTP {resp.status}"
    except urllib.error.HTTPError as e:
        code = e.code
        e.close()
        return None, f"HTTP {code}"
    except Exception as e:
        return None, str(e)


def _parse_fd_csv(raw_bytes: bytes) -> pd.DataFrame:
    for enc in ("utf-8-sig", "latin-1", "cp1252"):
        try:
            text = raw_bytes.decode(enc)
            df = pd.read_csv(io.StringIO(text), on_bad_lines="skip")
            if not df.empty and "HomeTeam" in df.columns and "AwayTeam" in df.columns:
                df = df.dropna(subset=["HomeTeam", "AwayTeam"], how="any").copy()
                if "Date" in df.columns:
                    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, format="mixed", errors="coerce")
                    df = df.dropna(subset=["Date"])
                return df
        except Exception:
            continue
    return pd.DataFrame()


def _safe_write_bytes(target_path: str, payload: bytes, retries: int = 8, delay: float = 0.4) -> tuple[bool, str | None]:
    """
    OneDrive ve Windows Defender anlık dosya kilitlemelerine ([WinError 5] / [WinError 32])
    karşı dayanıklı yazma yardımcısı. Geçici .tmp dosyası oluşturmadan doğrudan bellekteki
    veriyi yeniden deneme (retry) mekanizmasıyla diske yazar.
    """
    last_err = None
    for attempt in range(retries):
        try:
            with open(target_path, "wb") as f:
                f.write(payload)
            return True, None
        except PermissionError as e:
            last_err = str(e)
            time.sleep(delay * (1.0 + 0.3 * attempt))
        except OSError as e:
            last_err = str(e)
            time.sleep(delay)
    return False, last_err


def _detect_latest_excel_and_code(data_dir: str = ".") -> tuple[str | None, str | None, str | None]:
    files = sorted(glob(os.path.join(data_dir, "all-euro-data-????-????.xlsx")))
    if not files:
        return None, None, None
    latest_path = files[-1]
    season_label = os.path.basename(latest_path).replace("all-euro-data-", "").replace(".xlsx", "")
    parts = season_label.split("-")
    if len(parts) == 2 and len(parts[0]) == 4 and len(parts[1]) == 4:
        code = parts[0][2:] + parts[1][2:]
        return latest_path, season_label, code
    return latest_path, season_label, None


def update_upcoming_fixtures(data_dir: str = ".", verbose: bool = True) -> dict:
    """Yaklaşan haftanın bültenini ve canlı bahis oranlarını indirir."""
    cache_dir = os.path.join(data_dir, "squad_cache")
    os.makedirs(cache_dir, exist_ok=True)
    out_path = os.path.join(cache_dir, "upcoming_fixtures.csv")

    df = pd.DataFrame()
    raw_csv, err_csv = _fetch_bytes(FIXTURES_CSV_URL, timeout=15)
    if raw_csv:
        df = _parse_fd_csv(raw_csv)

    if df.empty:
        raw_xlsx, err_xlsx = _fetch_bytes(FIXTURES_XLSX_URL, timeout=15)
        if raw_xlsx:
            try:
                sheets = pd.read_excel(io.BytesIO(raw_xlsx), sheet_name=None)
                frames = [s for s in sheets.values() if not s.empty and "HomeTeam" in s.columns]
                if frames:
                    df = pd.concat(frames, ignore_index=True)
                    if "Date" in df.columns:
                        df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, format="mixed", errors="coerce")
                        df = df.dropna(subset=["Date"])
            except Exception:
                df = pd.DataFrame()
        elif verbose and err_csv:
            print(f"  [!] Bülten indirme uyarısı: CSV ({err_csv}), XLSX ({err_xlsx})")

    if df.empty:
        if verbose:
            print("  [!] Güncel canlı bülten boş veya şu an bültende yayınlanmış fikstür yok.")
        return {"ok": False, "fixtures_count": 0, "path": out_path}

    if "Div" in df.columns:
        df = df[df["Div"].isin(SUPPORTED_DIVISIONS)].copy()

    csv_bytes = df.to_csv(index=False).encode("utf-8")
    ok_w, err_w = _safe_write_bytes(out_path, csv_bytes)
    if not ok_w:
        if verbose:
            print(f"  [!] Bülten dosyası yazılamadı (açık olabilir): {err_w}")
        return {"ok": False, "fixtures_count": 0, "path": out_path}

    if verbose:
        dmin = str(df["Date"].min())[:10] if "Date" in df.columns and not df.empty else "?"
        dmax = str(df["Date"].max())[:10] if "Date" in df.columns and not df.empty else "?"
        print(f"  [✓] Canlı bülten güncellendi: {len(df)} yaklaşan maç ({dmin} -> {dmax}).")
    return {"ok": True, "fixtures_count": int(len(df)), "path": out_path}


def _merge_sheet_frames(old_df: pd.DataFrame, new_df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    if new_df.empty or "FTHG" not in new_df.columns or "FTAG" not in new_df.columns:
        return old_df, 0
    work_new = new_df.copy()
    work_new["Date"] = pd.to_datetime(work_new["Date"], dayfirst=True, format="mixed", errors="coerce")
    work_new["FTHG"] = pd.to_numeric(work_new["FTHG"], errors="coerce")
    work_new["FTAG"] = pd.to_numeric(work_new["FTAG"], errors="coerce")
    work_new = work_new.dropna(subset=["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"])
    if work_new.empty:
        return old_df, 0

    if old_df is None or old_df.empty:
        merged = work_new.sort_values("Date").reset_index(drop=True)
        return merged, len(merged)

    work_old = old_df.copy()
    work_old["Date"] = pd.to_datetime(work_old["Date"], dayfirst=True, format="mixed", errors="coerce")
    work_old = work_old.dropna(subset=["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"])
    old_len = len(work_old)

    merged = pd.concat([work_old, work_new], ignore_index=True)
    merged["_date_key"] = merged["Date"].dt.strftime("%Y-%m-%d")
    merged = (
        merged.drop_duplicates(subset=["_date_key", "HomeTeam", "AwayTeam"], keep="last")
        .drop(columns=["_date_key"])
        .sort_values("Date")
        .reset_index(drop=True)
    )
    return merged, max(0, len(merged) - old_len)


def update_season_results(data_dir: str = ".", verbose: bool = True) -> dict:
    """En son sezonun tamamlanmış maç sonuçlarını indirip Excel veri setine birleştirir."""
    excel_path, season_label, season_code = _detect_latest_excel_and_code(data_dir)
    if not excel_path or not season_code or not season_label:
        if verbose:
            print("  [!] Güncellenecek all-euro-data-YYYY-YYYY.xlsx dosyası bulunamadı.")
        return {"ok": False, "added_matches": 0, "updated_leagues": 0}

    if verbose:
        print(f"  [*] Hedef sezon dosyası: {os.path.basename(excel_path)} (sezon kodu: {season_code})")

    try:
        existing_sheets = pd.read_excel(excel_path, sheet_name=None)
    except Exception as e:
        if verbose:
            print(f"  [!] Mevcut Excel okuma hatası: {e}")
        return {"ok": False, "added_matches": 0, "updated_leagues": 0}

    total_added = 0
    updated_leagues = 0

    master_url = MASTER_XLSX_TEMPLATE.format(season_code=season_code, season_label=season_label)
    raw_master, err_master = _fetch_bytes(master_url, timeout=25)
    used_master = False
    if raw_master:
        try:
            remote_sheets = pd.read_excel(io.BytesIO(raw_master), sheet_name=None)
            for div, r_df in remote_sheets.items():
                if div not in SUPPORTED_DIVISIONS:
                    continue
                merged, added = _merge_sheet_frames(existing_sheets.get(div, pd.DataFrame()), r_df)
                if added > 0 or div not in existing_sheets:
                    existing_sheets[div] = merged
                    total_added += added
                    updated_leagues += 1
            used_master = True
        except Exception as e:
            if verbose:
                print(f"  [!] Ana XLSX ayrıştırma uyarısı ({e}), CSV moduna geçiliyor...")

    csv_errors = []
    for div in SUPPORTED_DIVISIONS:
        url = SEASON_CSV_TEMPLATE.format(season_code=season_code, div=div)
        raw_csv, err_c = _fetch_bytes(url, timeout=10)
        if not raw_csv:
            if err_c and len(csv_errors) < 2:
                csv_errors.append(f"{div}:{err_c}")
            continue
        new_df = _parse_fd_csv(raw_csv)
        merged, added = _merge_sheet_frames(existing_sheets.get(div, pd.DataFrame()), new_df)
        if added > 0:
            existing_sheets[div] = merged
            total_added += added
            updated_leagues += 1

    if total_added > 0:
        backup_path = os.path.join(data_dir, "squad_cache", os.path.basename(excel_path) + ".bak")
        os.makedirs(os.path.dirname(backup_path), exist_ok=True)
        try:
            shutil.copy2(excel_path, backup_path)
        except OSError:
            pass

        # OneDrive klasörlerinde .tmp.xlsx rename kilidini ([WinError 5]) tamamen önlemek için
        # Excel dosyasını önce RAM'de (BytesIO) oluşturup tek seferde güvenli yazıyoruz.
        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as writer:
            for sheet_name, sheet_df in existing_sheets.items():
                sheet_df.to_excel(writer, sheet_name=sheet_name, index=False)

        stale_tmp = excel_path + ".tmp.xlsx"
        if os.path.exists(stale_tmp):
            try:
                os.remove(stale_tmp)
            except OSError:
                pass

        ok_write, write_err = _safe_write_bytes(excel_path, buf.getvalue())
        if not ok_write:
            if verbose:
                print(
                    f"  [!] Dosya kilitli olduğu için kaydedilemedi ({os.path.basename(excel_path)}).\n"
                    f"      Excel açıksa kapatıp tekrar '99' tuşlayın. (Detay: {write_err})"
                )
            return {"ok": False, "added_matches": 0, "updated_leagues": 0}

        DataLoader.clear_cache()
        if verbose:
            print(f"  [✓] {updated_leagues} ligde toplam +{total_added} yeni maç eklendi!")
    else:
        if verbose:
            if not used_master and csv_errors:
                print(f"  [!] Sunucu erişim uyarısı: {', '.join(csv_errors)} (ana XLSX: {err_master})")
            else:
                print("  [i] Kaynaktaki tüm maçlar zaten yerel Excel dosyanızda mevcut.")

    return {"ok": True, "added_matches": int(total_added), "updated_leagues": int(updated_leagues)}


def run_full_update(data_dir: str = ".", verbose: bool = True) -> dict:
    if verbose:
        print("\n" + "=" * 68)
        print("  VERİ SETİ, CANLI FİKSTÜR/ORAN VE DATAMB GÜNCELLEME MOTORU")
        print("=" * 68)

    season_res = update_season_results(data_dir=data_dir, verbose=verbose)
    fixture_res = update_upcoming_fixtures(data_dir=data_dir, verbose=verbose)

    dmb_ok = DataMBTacticalLoader().refresh()
    if verbose:
        if dmb_ok:
            print("  [✓] DataMB 7 büyük lig taktik/xG verileri güncellendi.")
        else:
            print("  [i] DataMB önbelleği korundu.")
        print("=" * 68)

    return {
        "season_results": season_res,
        "fixtures": fixture_res,
        "datamb_ok": bool(dmb_ok),
    }


if __name__ == "__main__":
    run_full_update(verbose=True)
