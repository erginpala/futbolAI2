import os
from glob import glob

import pandas as pd


class DataLoader:
    RELATED_DIVISIONS = {
        'E0': 'E1',
        'E1': 'E2',
        'E2': 'E3',
        'E3': 'EC',
        'D1': 'D2',
        'I1': 'I2',
        'SP1': 'SP2',
        'F1': 'F2',
        'SC0': 'SC1',
        'SC1': 'SC2',
        'SC2': 'SC3',
    }

    # Aynı süreç içinde büyük Excel dosyalarının tekrar tekrar ZIP'ten açılmasını önleyen paylaşımlı önbellek
    _sheet_cache: dict[tuple[str, float, str], pd.DataFrame] = {}
    _sheet_names_cache: dict[tuple[str, float], list[str]] = {}

    def __init__(self, data_dir=".", n_seasons: int = 7):
        self.data_dir = data_dir
        self.n_seasons = max(1, int(n_seasons)) if n_seasons is not None else 7
        self.refresh_file_list()

    def refresh_file_list(self):
        pattern = os.path.join(self.data_dir, "all-euro-data-????-????.xlsx")
        self.files = [os.path.basename(path) for path in sorted(glob(pattern))]

    @classmethod
    def clear_cache(cls):
        cls._sheet_cache.clear()
        cls._sheet_names_cache.clear()

    @classmethod
    def _read_league_sheet(cls, file_path: str, league_code: str) -> pd.DataFrame | None:
        try:
            mtime = os.path.getmtime(file_path)
        except OSError:
            return None

        key_names = (file_path, mtime)
        sheet_key = (file_path, mtime, league_code)
        if sheet_key in cls._sheet_cache:
            return cls._sheet_cache[sheet_key]

        try:
            if key_names not in cls._sheet_names_cache:
                with pd.ExcelFile(file_path) as xls:
                    cls._sheet_names_cache[key_names] = list(xls.sheet_names)
            sheet_names = cls._sheet_names_cache[key_names]
            if league_code in sheet_names:
                df = pd.read_excel(file_path, sheet_name=league_code)
            elif len(sheet_names) == 1:
                df = pd.read_excel(file_path, sheet_name=sheet_names[0])
            else:
                return None
            cls._sheet_cache[sheet_key] = df
            return df
        except Exception as e:
            print(f"Error loading {file_path}: {e}")
            return None

    def load_league_data(self, league_code):
        self.refresh_file_list()
        df_list = []
        files_to_use = self.files[-self.n_seasons :] if self.n_seasons <= len(self.files) else self.files
        for file in files_to_use:
            file_path = os.path.join(self.data_dir, file)
            if not os.path.exists(file_path):
                continue
            df = self._read_league_sheet(file_path, league_code)
            if df is None or df.empty:
                continue
            if 'Div' in df.columns:
                league_df = df[df['Div'] == league_code].copy()
            else:
                league_df = df.copy()
            if not league_df.empty:
                season_label = file.replace("all-euro-data-", "").replace(".xlsx", "")
                league_df['Season'] = season_label
                df_list.append(league_df)

        if not df_list:
            return pd.DataFrame()

        combined_df = pd.concat(df_list, ignore_index=True)
        if 'Date' in combined_df.columns:
            combined_df['Date'] = pd.to_datetime(combined_df['Date'], errors='coerce')
            combined_df = combined_df.sort_values('Date')

        required_cols = ['HomeTeam', 'AwayTeam', 'FTHG', 'FTAG']
        missing_cols = [col for col in required_cols if col not in combined_df.columns]
        if missing_cols:
            print(f"Warning: Missing required columns: {missing_cols}")
            return pd.DataFrame()

        combined_df['FTHG'] = pd.to_numeric(combined_df['FTHG'], errors='coerce')
        combined_df['FTAG'] = pd.to_numeric(combined_df['FTAG'], errors='coerce')
        combined_df = combined_df.dropna(subset=['Date', 'HomeTeam', 'AwayTeam', 'FTHG', 'FTAG'])

        return combined_df.reset_index(drop=True)

    def load_related_division_data(self, league_code):
        """Yükselen takımlar için aynı ülkenin bir alt lig geçmişini yükler."""
        related_code = self.RELATED_DIVISIONS.get(str(league_code))
        if not related_code:
            return pd.DataFrame()
        return self.load_league_data(related_code)

    def load_upcoming_fixtures(self, league_code: str | None = None) -> pd.DataFrame:
        """İndirilen güncel fikstür ve canlı piyasa oranları bültenini okur."""
        fixtures_path = os.path.join(self.data_dir, "squad_cache", "upcoming_fixtures.csv")
        if not os.path.exists(fixtures_path):
            return pd.DataFrame()
        try:
            df = pd.read_csv(fixtures_path)
            if df.empty or 'HomeTeam' not in df.columns or 'AwayTeam' not in df.columns:
                return pd.DataFrame()
            if league_code and 'Div' in df.columns:
                df = df[df['Div'].astype(str) == str(league_code)].copy()
            return df.reset_index(drop=True)
        except Exception:
            return pd.DataFrame()

    @staticmethod
    def get_latest_season_teams(df):
        if df.empty:
            return []

        if 'Season' in df.columns and df['Season'].notna().any():
            latest_season = sorted(df['Season'].dropna().astype(str).unique())[-1]
            current_df = df[df['Season'].astype(str) == latest_season]
        else:
            current_df = df

        teams = pd.unique(current_df[['HomeTeam', 'AwayTeam']].values.ravel('K'))
        return sorted(team for team in teams if pd.notna(team))

    @staticmethod
    def get_recent_seasons(df, n_seasons=2):
        if df.empty or 'Season' not in df.columns:
            return df.reset_index(drop=True)
        seasons = sorted(df['Season'].dropna().astype(str).unique())
        selected = set(seasons[-max(1, int(n_seasons)) :])
        return df[df['Season'].astype(str).isin(selected)].reset_index(drop=True)
