import pandas as pd
import numpy as np
import os
import sys

# Add project root to Python path to allow module imports
# This ensures that 'modules' can be found when running scripts from subdirectories like 'tools'
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Assuming these imports are correct based on the project structure
# Adjust paths if necessary based on actual file locations
try:
    from modules.params import Hyperparameters
    from modules.data_augmentation import DataAugmentation
    from modules.arg_parser import parse_args
    from modules.load_data import DataLoader, split_train_valid_test_data, split_df_by_date, split_df_by_rate
    from modules.processors.realtime_dataprocessor import RealTimeDataProcessor as DataProcessor
except ImportError as e:
    print(f"Error importing modules: {e}")
    print("Please ensure modules/params.py, modules/load_data.py, and modules/processors/realtime_dataprocessor.py are accessible.")
    exit(1)

# Define the output directory and file name
OUTPUT_DIR = "tools"
OUTPUT_FILENAME = "feature_stability_analysis_report.csv"
OUTPUT_PATH = os.path.join(OUTPUT_DIR, OUTPUT_FILENAME)

def analyze_feature_stability(hp, mode):
    """
    Analyzes feature stability across train, validation, and test datasets using parameters from Hyperparameters.
    Includes a fallback to dummy data if real data loading fails.
    """
    print(f"Starting feature stability analysis...")

    # 1. Initialize core components using Hyperparameters
    print("Initializing Hyperparameters, DataLoader, and DataProcessor...")
    try:
        loader = DataLoader(hp)
        processor = DataProcessor(hp)
        data_augmentation = DataAugmentation(hp)
    except Exception as e:
        print(f"Error initializing components: {e}")
        exit(1)

    # 2. Data loading and splitting, aligned with modules/train.py
    print(f"Loading data for symbols: {hp.symbols}...")
    # Dictionary to store data for each symbol
    all_symbol_data = {}
    
    for dataframe, symbol in loader.load_stocks(hp.symbols):
        if dataframe.empty:
            print(f"Warning: Data for symbol {symbol} is empty.")
            continue

        for i in range(1):
            df = dataframe.copy()
            # df = data_augmentation.augment_data(df)
            # df = processor.process(df)
            symbol = symbol + str(i)
            # Split data for the current symbol
            split_data = split_df_by_date(df, end=hp.train_end_date, column_name="Date")
            train_data, valid_data = split_df_by_rate(split_data, hp.train_valid_split_rate)
            test_data = split_df_by_date(df, start=hp.test_start_date, column_name="Date")
            all_symbol_data[symbol] = {'Train': train_data, 'Validation': valid_data, 'Test': test_data}

    if mode == "analyze_single":
        analyze_single(all_symbol_data)
    elif mode == "analyze_multi":
        print(len(all_symbol_data))
        analyze_multi(all_symbol_data)
    else:
        ValueError('Incorrect mode.')

def analyze_single(all_symbol_data):
    
    all_stats_list = []

    for symbol, data in all_symbol_data.items(): # Corrected iteration
        train_stats, valid_stats, test_stats = _describe(data['Train'], data['Validation'], data['Test'])
        train_stats.index = pd.MultiIndex.from_product([[symbol], ['Train'], train_stats.index])
        valid_stats.index = pd.MultiIndex.from_product([[symbol], ['Validation'], valid_stats.index])
        test_stats.index = pd.MultiIndex.from_product([[symbol], ['Test'], test_stats.index])

        all_stats_list.append(train_stats)
        all_stats_list.append(valid_stats)
        all_stats_list.append(test_stats)
    
    # Check if any stats were generated before concatenating
    if not all_stats_list:
        print("No statistics generated for analysis.")
        return

    combined_stats = pd.concat(all_stats_list)

    print("Analysis complete. Saving report...")
    # Ensure output directory exists
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    # Save the report
    combined_stats.to_csv(OUTPUT_PATH)
    print(f"Feature stability analysis report saved to: {OUTPUT_PATH}")

def analyze_multi(all_symbol_data):
    """
    Analyzes feature stability by first combining data from all symbols for each dataset type (Train, Validation, Test),
    then calculating descriptive statistics on these combined datasets.
    """
    # Collect all DataFrames for each split across all symbols
    all_train_dfs = []
    all_val_dfs = []
    all_test_dfs = []

    # Iterate through the dictionary of symbol data
    for symbol, data_dict in all_symbol_data.items():
        # Append the DataFrame for each split to the respective list
        if not data_dict['Train'].empty:
            all_train_dfs.append(data_dict['Train'])
        if not data_dict['Validation'].empty:
            all_val_dfs.append(data_dict['Validation'])
        if not data_dict['Test'].empty:
            all_test_dfs.append(data_dict['Test'])

    # Concatenate all DataFrames for each split into a single DataFrame
    # Handle cases where a split might be empty for all symbols
    combined_train_df = pd.concat(all_train_dfs) if all_train_dfs else pd.DataFrame()
    combined_val_df = pd.concat(all_val_dfs) if all_val_dfs else pd.DataFrame()
    combined_test_df = pd.concat(all_test_dfs) if all_test_dfs else pd.DataFrame()

    # Check if any data was loaded for analysis
    if combined_train_df.empty and combined_val_df.empty and combined_test_df.empty:
        print("No data available for analysis across all symbols.")
        return

    # Calculate descriptive statistics for the combined datasets
    # _describe expects single DataFrames and returns their .describe() output
    print("Calculating descriptive statistics for combined datasets...")
    train_stats, valid_stats, test_stats = _describe(combined_train_df, combined_val_df, combined_test_df)

    # Concatenate the statistics DataFrames.
    # Add a level to the index to indicate the dataset type (Train, Validation, Test)
    # This ensures the final report clearly distinguishes statistics for each dataset.
    if not train_stats.empty:
        train_stats.index = pd.MultiIndex.from_product([['Train'], train_stats.index])
    if not valid_stats.empty:
        valid_stats.index = pd.MultiIndex.from_product([['Validation'], valid_stats.index])
    if not test_stats.empty:
        test_stats.index = pd.MultiIndex.from_product([['Test'], test_stats.index])

    # Combine the statistics from Train, Validation, and Test sets
    # Filter out empty stats DataFrames before concatenating
    stats_to_concat = [df for df in [train_stats, valid_stats, test_stats] if not df.empty]
    
    if not stats_to_concat:
        print("No statistics generated for analysis.")
        return

    combined_stats = pd.concat(stats_to_concat)

    print("Analysis complete. Saving report...")
    # Ensure output directory exists
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    # Save the report
    combined_stats.to_csv(OUTPUT_PATH)
    print(f"Feature stability analysis report saved to: {OUTPUT_PATH}")
        
def _describe(train_stats, valid_stats, test_stats):
    # 4. Statistical analysis and comparison across all symbols and datasets
    print("Calculating descriptive statistics for features across all symbols and datasets...")
    
    # Calculate statistics for each dataset
    # Handle cases where input DataFrames might be empty
    train_stats_desc = train_stats.describe() if not train_stats.empty else pd.DataFrame()
    valid_stats_desc = valid_stats.describe() if not valid_stats.empty else pd.DataFrame()
    test_stats_desc = test_stats.describe() if not test_stats.empty else pd.DataFrame()
    
    return train_stats_desc, valid_stats_desc, test_stats_desc

def save_by_symbol(symbol, train_stats, valid_stats, test_stats):
        # This function is defined but not used in the current logic.
        # It appears to be a remnant or intended for a different analysis mode.
        # For now, it's left as is, but not called.
        pass # Placeholder as the function is not used.

if __name__ == "__main__":
    # Call the analyze_feature_stability function without arguments,
    # as it now uses Hyperparameters internally.

    mode = 'analyze_multi' # 'analyze_single' or 'analyze_multi'

    # 1. 解析命令行參數
    args = parse_args()

    # 2. 載入超參數 (從 args 創建 Hyperparameters 實例)
    hp = Hyperparameters.from_args(args)
    print("超參數載入完成。")
    analyze_feature_stability(hp, mode)
