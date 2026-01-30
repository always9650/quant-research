import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
from scipy.stats import norm
import seaborn as sns

def plot_feature_stability(filepath='tools/feature_stability_analysis_report.csv', output_dir='tools/plots'):
    """
    Reads the feature stability report and generates plots for each feature.
    For each feature, it creates a two-row plot:
    - Row 1: A boxplot showing mean, min, max, and quartiles for Train, Validation, and Test sets.
    - Row 2: A distribution plot showing the normal distribution based on mean and std for each set.
    """
    # --- 1. 準備工作 ---
    # 確保輸出目錄存在
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"Created directory: {output_dir}")

    # 讀取 CSV 檔案，並將前兩列設為多層索引
    try:
        df = pd.read_csv(filepath, index_col=[0, 1])
    except FileNotFoundError:
        print(f"Error: The file '{filepath}' was not found.")
        return

    # --- 2. 確定要繪圖的特徵 ---
    # 排除不需繪圖的欄位
    columns_to_exclude = ['date', 'open', 'high', 'low', 'close']
    # 獲取所有可用的特徵欄位
    features = [col for col in df.columns if col not in columns_to_exclude]

    print(f"Found {len(features)} features to plot. Starting process...")

    # --- 3. 遍歷每個特徵並繪圖 ---
    for feature in features:
        print(f"  - Plotting '{feature}'...")
        
        # 創建一個 2x1 的子圖畫布
        fig, axes = plt.subplots(2, 1, figsize=(10, 12))
        fig.suptitle(f'Feature Stability Analysis: {feature}', fontsize=16)

        # --- 子圖 1: 箱形圖 (Boxplot) ---
        stats_list = []
        labels = ['Train', 'Validation', 'Test']
        
        for dataset in labels:
            try:
                # 提取繪製箱形圖所需的統計數據
                stats = {
                    'med': df.loc[(dataset, '50%'), feature],   # 中位數 (50%)
                    'q1': df.loc[(dataset, '25%'), feature],    # 第一四分位數 (25%)
                    'q3': df.loc[(dataset, '75%'), feature],    # 第三四分位數 (75%)
                    'whislo': df.loc[(dataset, 'min'), feature], # 下鬚線 (最小值)
                    'whishi': df.loc[(dataset, 'max'), feature], # 上鬚線 (最大值)
                    'mean': df.loc[(dataset, 'mean'), feature],  # 平均值
                    'fliers': []  # 離群值 (在此情況下為空)
                }
                stats_list.append(stats)
            except KeyError:
                print(f"    - Warning: Missing stats for '{dataset}' in feature '{feature}'. Skipping boxplot for this set.")
                continue
        
        if stats_list:
            ax1 = axes[0]
            # 使用 bxp 直接從統計數據繪製箱形圖
            ax1.bxp(stats_list, showfliers=False, showmeans=True)
            ax1.set_xticklabels(labels)
            ax1.set_title('Boxplot of Pre-computed Statistics')
            ax1.set_ylabel('Value')
            ax1.grid(True, linestyle='--', alpha=0.6)

        # --- 子圖 2: 分佈圖 (Distribution Plot) ---
        ax2 = axes[1]
        colors = sns.color_palette("deep", 3)

        for i, dataset in enumerate(labels):
            try:
                # 提取平均值和標準差
                mean = df.loc[(dataset, 'mean'), feature]
                std = df.loc[(dataset, 'std'), feature]
            except KeyError:
                print(f"    - Warning: Missing mean/std for '{dataset}' in feature '{feature}'. Skipping distribution plot for this set.")
                continue

            # 處理標準差為 0 或 NaN 的情況，避免繪圖錯誤
            if pd.isna(std) or std == 0:
                # 如果標準差為0，畫一條垂直線代表所有值都集中在平均值
                ax2.axvline(mean, color=colors[i], linestyle='--', label=f'{dataset} (std=0)')
                continue

            # 生成用於繪製常態分佈曲線的數據點
            x = np.linspace(mean - 4 * std, mean + 4 * std, 200)
            y = norm.pdf(x, mean, std)
            
            # 繪製分佈曲線
            ax2.plot(x, y, label=f'{dataset} (μ={mean:.2f}, σ={std:.2f})', color=colors[i])
            # 填充曲線下的面積以增強可視性
            ax2.fill_between(x, y, alpha=0.1, color=colors[i])

        ax2.set_title('Normal Distribution based on Mean and Std')
        ax2.set_xlabel('Value')
        ax2.set_ylabel('Probability Density')
        ax2.legend()
        ax2.grid(True, linestyle='--', alpha=0.6)

        # --- 4. 儲存圖像 ---
        # 調整佈局以避免標題和標籤重疊
        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        
        # 儲存圖像
        save_path = os.path.join(output_dir, f"{feature}.png")
        fig.savefig(save_path)
        plt.close(fig)

    print("\nAll plots have been generated and saved successfully.")

if __name__ == '__main__':
    # 執行主函數
    plot_feature_stability()
