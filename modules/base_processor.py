from abc import ABC, abstractmethod
import pandas as pd
import numpy as np
from typing import List, Dict, Any

class Hyperparameters:
    """
    Manages hyperparameters for data processing to ensure configurability.
    """
    def __init__(self, 
                 window_sizes: List[int] = [20, 50, 100], 
                 normalize_method: str = 'zscore',
                 enable_hour_minute_features: bool = True,
                 enable_second_feature: bool = False):
        self.window_sizes = window_sizes
        self.normalize_method = normalize_method
        self.enable_hour_minute_features = enable_hour_minute_features
        self.enable_second_feature = enable_second_feature

class BaseFeatureGroup(ABC):
    """
    Abstract base class for a group of features.
    Encapsulates specific feature calculations to ensure Single Responsibility.
    """
    @abstractmethod
    def compute(self, df: pd.DataFrame, hp: Hyperparameters) -> pd.DataFrame:
        """
        Computes features and adds them to the dataframe.
        """
        pass

    @abstractmethod
    def get_feature_definitions(self, hp: Hyperparameters) -> Dict[str, Any]:
        """
        Returns a dictionary of feature definitions for this group.
        The dictionary should map feature names to their properties, like window size.
        """
        pass

class DataProcessorBase(BaseFeatureGroup, ABC):
    """
    Abstract base class for all data processors, integrating feature computation.
    """
    def __init__(self, hp: Hyperparameters = None):
        self.hp = hp or Hyperparameters()
        self.warmup_period = max(self.hp.window_sizes) if self.hp.window_sizes else 20
    
    @abstractmethod
    def process(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Process the raw dataframe.
        """
        pass

    def get_latest_observation(self, df_processed: pd.DataFrame) -> np.ndarray:
        """
        Returns the most recent feature vector as a numpy array.
        """
        if df_processed.empty:
            return np.array([])
        feature_cols = [c for c in df_processed.columns if c != 'Date']
        return df_processed[feature_cols].iloc[-1].values