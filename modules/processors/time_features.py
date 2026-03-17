import pandas as pd
from modules.base_processor import BaseFeatureGroup, Hyperparameters

class TimeFeatures(BaseFeatureGroup):
    def compute(self, df: pd.DataFrame, hp: Hyperparameters) -> pd.DataFrame:
        if 'Date' in df.columns:
            if not pd.api.types.is_datetime64_any_dtype(df['Date']):
                df['Date'] = pd.to_datetime(df['Date'])
            df['weekday'] = df['Date'].dt.weekday / 6.0
            if hp.enable_hour_minute_features:
                df['hour'] = df['Date'].dt.hour / 23.0
                df['minute'] = df['Date'].dt.minute / 59.0
            if hp.enable_second_feature:
                df['second'] = df['Date'].dt.second / 59.0
        return df

    def get_feature_definitions(self, hp: Hyperparameters) -> dict:
        definitions = {
            'weekday': {'source': 'time', 'window': 1}
        }
        if hp.enable_hour_minute_features:
            definitions['hour'] = {'source': 'time', 'window': 1}
            definitions['minute'] = {'source': 'time', 'window': 1}
        if hp.enable_second_feature:
            definitions['second'] = {'source': 'time', 'window': 1}
        return definitions
