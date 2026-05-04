import pandas as pd
import numpy as np
from typing import List

from modules.processors.base_processor import DataProcessorBase, Hyperparameters, BaseFeatureGroup
from modules.processors.core.technical_indicators import TechnicalIndicators
from modules.processors.core.price_features import PriceFeatures
from modules.processors.core.time_features import TimeFeatures
from modules.processors.core.statistical_features import StatisticalFeatures, _calculate_hurst_exponent
from modules.processors.core.volume_features import VolumeFeatures

class RealTimeDataProcessor(DataProcessorBase):
    """
    Main Data Processor acting as a pipeline orchestrator.
    This class is now designed to be a 1-to-1 replacement for the legacy DataProcessor.
    """
    def __init__(self, hp: Hyperparameters = None):
        super().__init__(hp)
        self.feature_groups: List[BaseFeatureGroup] = [
            TechnicalIndicators(),
            PriceFeatures(),
            StatisticalFeatures(),
            TimeFeatures()
            # VolumeFeatures are added dynamically
        ]
        self.feature_columns = []
        self._set_warmup_period()
        self._calculate_num_columns()

    def _calculate_num_columns(self):
        """
        Calculates the number of features to be generated, mimicking the legacy
        DataProcessor's behavior by pre-calculating the number of columns
        before processing. This is crucial for environment initialization.
        """
        all_feature_names = []
        # Gather feature names from each group
        for group in self.feature_groups:
            all_feature_names.extend(group.get_feature_definitions(self.hp))
        
        # Add interaction features defined in this processor
        all_feature_names.extend(self.get_feature_definitions(self.hp))
        
        # The legacy processor's `num_columns` did not account for volume
        # features dynamically. We replicate that here for consistency.
        # Known limitation: if source data has a Volume column, V1's process() adds
        # VolumeFeatures (~8 cols) dynamically but they are uncounted here.
        # The env-side fix (_PRICE_COLS includes 'Volume') drops raw Volume before
        # observation, but V1's derived VolumeFeatures remain uncounted — do NOT use
        # V1 with OHLCV data. V1 is the stable baseline; do not modify its behavior.
        
        # Remove duplicates and set the count
        self.num_columns = len(list(dict.fromkeys(all_feature_names)))

    def get_feature_definitions(self, hp: Hyperparameters) -> list[str]:
        """
        Defines the interaction features that this processor is responsible for.
        """
        # The base features ('Momentum', 'Hurst_100', etc.) are assumed to be
        # defined and calculated by the child feature groups. This processor
        # only defines the interaction features it creates itself.
        return [
            'Momentum_x_Hurst',
            'HL_Gap_x_Hurst',
            'OC_Gap_x_Hurst'
        ]

    def _set_warmup_period(self):
        """
        Calculates the warmup period by mimicking the flawed but consistent logic
        from the legacy DataProcessor.
        """
        # Through debugging, we discovered the legacy processor's warmup period
        # calculation is flawed and always defaults to 20. To be a 1-to-1 
        # replacement, we must replicate this exact behavior.
        self.warmup_period = 20

    def compute(self, df: pd.DataFrame, hp: Hyperparameters) -> pd.DataFrame:
        """
        Implementation of the abstract compute method.
        This method orchestrates the feature engineering process by calling the main `process` method.
        It adheres to the BaseFeatureGroup interface, allowing the processor to be used polymorphically.
        """
        # The process method uses self.hp which is set during initialization.
        # The hp argument is part of the interface from the abstract base class.
        return self.process(df)

    def process(self, df: pd.DataFrame, feature_list: List[str] = None) -> pd.DataFrame:
        df.columns = [col.capitalize() for col in df.columns]
        required_columns = ['Open', 'High', 'Low', 'Close']
        if not all(col in df.columns for col in required_columns):
            raise ValueError(f"DataFrame 必須包含以下列: {required_columns}")

        df_processed = df.copy()

        # Dynamically add VolumeFeatures if volume data is present
        feature_groups = self.feature_groups[:]
        if 'Volume' in df_processed.columns:
            feature_groups.append(VolumeFeatures())

        # Precompute shared indicators, same as the old processor
        self._precompute_shared_indicators(df_processed)

        # Compute features from all groups
        for group in feature_groups:
            df_processed = group.compute(df_processed, self.hp)
            
        # Process interaction features that span across multiple groups
        self._process_interaction_features(df_processed)

        # Normalize all computed features
        df_processed = self._normalize_features(df_processed)

        # Remove warmup data and handle NaNs
        # The warmup_period is now calculated accurately in the constructor.
        df_processed = df_processed.iloc[self.warmup_period:].ffill().fillna(0)
        df_processed.reset_index(drop=True, inplace=True)
        
        # Re-attach Date column
        if 'Date' in df.columns:
            df_processed['Date'] = df['Date'].iloc[self.warmup_period:].reset_index(drop=True)
            cols = df_processed.columns.tolist()
            if 'Date' in cols:
                cols.remove('Date')
            df_processed = df_processed[['Date'] + cols]
        
        # Aggregate feature definitions in the exact order of the legacy processor
        all_feature_names = []

        # 1. Technical, Price, Statistical features
        for group_class in [TechnicalIndicators, PriceFeatures, StatisticalFeatures]:
            group_instance = next((g for g in self.feature_groups if isinstance(g, group_class)), None)
            if group_instance:
                all_feature_names.extend(group_instance.get_feature_definitions(self.hp))
        
        # 2. Interaction features
        all_feature_names.extend(self.get_feature_definitions(self.hp))

        # 3. Volume features (if applicable)
        if 'Volume' in df_processed.columns:
            all_feature_names.extend(VolumeFeatures().get_feature_definitions(self.hp))

        # 4. Time features
        time_group_instance = next((g for g in self.feature_groups if isinstance(g, TimeFeatures)), None)
        if time_group_instance:
            all_feature_names.extend(time_group_instance.get_feature_definitions(self.hp))

        # Remove duplicates while preserving the order of first appearance
        self.feature_columns = list(dict.fromkeys(all_feature_names))

        # Filter the dataframe to match the legacy output exactly
        final_cols_to_keep = ['Date', 'Open', 'High', 'Low', 'Close']
        if 'Volume' in df.columns:
            final_cols_to_keep.append('Volume')
        
        # Add feature columns, ensuring they exist in the processed df
        final_cols_to_keep.extend([col for col in self.feature_columns if col in df_processed.columns])
        
        # Ensure final columns exist and are in the correct order
        ordered_final_cols = [col for col in final_cols_to_keep if col in df_processed.columns]
        
        df_filtered = df_processed[ordered_final_cols]

        return df_filtered

    def _precompute_shared_indicators(self, df: pd.DataFrame):
        """Pre-computes indicators shared across multiple feature calculations."""
        high_low = df['High'] - df['Low']
        high_close = np.abs(df['High'] - df['Close'].shift())
        low_close = np.abs(df['Low'] - df['Close'].shift())
        ranges = pd.concat([high_low, high_close, low_close], axis=1)
        true_range = np.max(ranges, axis=1)
        df['ATR_14'] = true_range.rolling(window=14).mean()
        df['NATR_14'] = (df['ATR_14'] / df['Close']).replace([np.inf, -np.inf], np.nan).ffill()
        df['NATR_14_long_term_mean'] = df['NATR_14'].rolling(window=100, min_periods=1).mean().replace(0, 1e-9)
        df['Returns'] = df['Close'].pct_change()

        # Add SMA, STD, and Bollinger Bands as they are shared by multiple groups
        for window in self.hp.window_sizes:
            df[f'SMA_{window}'] = df['Close'].rolling(window=window).mean()
            df[f'STD_{window}'] = df['Close'].rolling(window=window).std()
            df[f'BB_Upper_{window}'] = df[f'SMA_{window}'] + 2 * df[f'STD_{window}']
            df[f'BB_Lower_{window}'] = df[f'SMA_{window}'] - 2 * df[f'STD_{window}']

    def _process_interaction_features(self, df: pd.DataFrame):
        """Processes features that depend on outputs from multiple groups."""
        if 'Momentum' in df.columns and 'Hurst_100' in df.columns:
            hurst_state = pd.Series(0, index=df.index)
            hurst_state[df['Hurst_100'] > 0.1] = 1
            hurst_state[df['Hurst_100'] < -0.1] = -1
            df['Momentum_x_Hurst'] = df['Momentum'] * hurst_state
        if 'HL_Gap' in df.columns and 'Hurst_100' in df.columns:
            hurst_state = pd.Series(0, index=df.index)
            hurst_state[df['Hurst_100'] > 0.1] = 1
            hurst_state[df['Hurst_100'] < -0.1] = -1
            df['HL_Gap_x_Hurst'] = df['HL_Gap'] * hurst_state
        if 'OC_Gap' in df.columns and 'Hurst_100' in df.columns:
            hurst_state = pd.Series(0, index=df.index)
            hurst_state[df['Hurst_100'] > 0.1] = 1
            hurst_state[df['Hurst_100'] < -0.1] = -1
            df['OC_Gap_x_Hurst'] = df['OC_Gap'] * hurst_state

    def _normalize_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Normalizes features using the method specified in hyperparameters.
        This is a direct port from the legacy DataProcessor.
        """
        price_cols = ['Open', 'High', 'Low', 'Close']
        normalized_cols = {}
        
        for col in price_cols:
            if col in df.columns:
                normalized_cols[col] = df[col]

        for col in df.columns:
            if col in price_cols or col == 'Date' or col == 'Volume':
                continue
            
            # Skip normalization for features that are already scaled (0-1)
            if 'RSI_' in col or 'BB_Position_' in col or 'BB_Width_' in col:
                normalized_cols[col] = df[col]
                continue

            window = max(self.hp.window_sizes) if self.hp.window_sizes else 20
            
            if self.hp.normalize_method == 'zscore':
                mean = df[col].rolling(window=window).mean()
                std = df[col].rolling(window=window).std()
                normalized_series = (df[col] - mean) / (std + 1e-8)
            elif self.hp.normalize_method == 'minmax':
                min_val = df[col].rolling(window=window).min()
                max_val = df[col].rolling(window=window).max()
                normalized_series = (df[col] - min_val) / (max_val - min_val + 1e-8)
            elif self.hp.normalize_method == 'tanh':
                mean = df[col].rolling(window=window).mean()
                std = df[col].rolling(window=window).std()
                normalized_series = np.tanh((df[col] - mean) / (std + 1e-8))
            else: # 'none'
                normalized_series = df[col]

            normalized_cols[col] = np.clip(normalized_series, -3, 3)
            
        df_normalized = pd.DataFrame(normalized_cols, index=df.index)

        if 'Date' in df.columns:
            df_normalized['Date'] = df['Date']
        if 'Volume' in df.columns:
            df_normalized['Volume'] = df['Volume']

        return df_normalized
    
    def get_feature_columns(self) -> List[str]:
        """Gets the list of feature column names."""
        return self.feature_columns

    def get_latest_observation(self, df_processed: pd.DataFrame) -> np.ndarray:
        """
        Returns the most recent feature vector as a numpy array.
        """
        if df_processed.empty:
            return np.array([])
        feature_cols = [c for c in df_processed.columns if c not in ['Date']]
        return df_processed[feature_cols].iloc[-1].values
