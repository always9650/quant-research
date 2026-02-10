import yaml
import os
import json
import optuna
from functools import partial

from modules.arg_parser import parse_args
from modules.params import Hyperparameters
from modules.train import Trainer
from modules.tuning import objective
from modules.load_data import DataLoader


def main():
    
    # 1. 解析命令行參數
    args = parse_args()

    # 2. 載入超參數 (從 args 創建 Hyperparameters 實例)
    hp = Hyperparameters.from_args(args)
    print("超參數載入完成。")

    # 創建目錄 (如果不存在)
    os.makedirs(hp.log_dir, exist_ok=True)
    os.makedirs(hp.tensorboard_log_dir, exist_ok=True)
    os.makedirs(hp.model_dir, exist_ok=True)
    os.makedirs(hp.checkpoint_dir, exist_ok=True)
    
    data_loader = DataLoader(hp)
    datas = data_loader.prepare_all_data(hp.symbols)

    # 載入模型設定檔
    with open('modules/Fit_Model.yaml', 'r') as f:
        fit_model_config = yaml.safe_load(f)
        
    # 根據 hp.fit_model 找到對應的設定
    config = next((item for item in fit_model_config['fit_model'] if item['Design_for'] == hp.fit_model), None)
    if config is None:
        raise ValueError(f"Fit_Model.yaml 中找不到 {hp.fit_model} 的設定")

    if hp.mode == "train":
        trainer = Trainer(hp=hp, args=args, data=datas, config=config)
        trainer.train()
    elif hp.mode == "evaluate":
        trainer = Trainer(hp=hp, args=args, data=datas, config=config)
        trainer.evaluate()
    elif hp.mode == "tune":
        # --- 重構後的超參數優化流程 ---

        # 1. 建立 Pruner 物件
        pruner = optuna.pruners.MedianPruner(n_startup_trials=15, 
                                             n_warmup_steps=int(hp.total_timesteps * 0.3), 
                                             interval_steps=int(hp.total_timesteps * 0.3 * 0.1))
        
        # 2. 建立 Study
        study = optuna.create_study(
            study_name="rl_quant_ppo_tuning",
            direction="maximize",
            pruner=pruner
        )
        
        # 3. 創建一次性的 Trainer 來準備數據和環境
        # 這是關鍵的性能優化：避免在每個 trial 中重複載入數據
        print("正在準備數據和環境，此過程僅執行一次...")
        trainer = Trainer(hp=hp, args=args, data=datas)
        print("數據和環境準備完成。")

        try:
            # 4. 準備 objective 函數的參數
            # 使用 lambda 函數將預先初始化的物件傳遞給 objective
            objective_with_args = lambda trial: objective(
                trial,
                hp=trainer.hp,  # 確保使用的是 trainer 內的 hp 實例
                train_env=trainer.env,
                eval_env=trainer.eval_env,
                performance_metrics=trainer.performance_metrics,
                args=args,
            )

            # 5. 執行優化
            print("開始超參數優化...")
            study.optimize(objective_with_args, n_trials=50) # n_trials 為總試驗次數
        
        finally:
            # 6. 清理資源
            # 無論優化成功與否，都要確保關閉環境
            print("優化結束，正在關閉環境...")
            if trainer.env:
                trainer.env.close()
            if trainer.eval_env:
                trainer.eval_env.close()
            print("環境已關閉。")

        # --- 儲存最佳結果 ---
        print("超參數優化完成。")
        print("最佳試驗:")
        best_trial = study.best_trial
        print(f"  價值 (Value): {best_trial.value}")
        print("  參數 (Params): ")
        for key, value in best_trial.params.items():
            print(f"    {key}: {value}")

        # 將 Top-N 候選參數儲存至 JSON
        top_n = 5
        best_trials = study.best_trials[:top_n]
        
        results_to_save = []
        for t in best_trials:
            results_to_save.append({
                "trial_number": t.number,
                "value": t.value,
                "params": t.params
            })
            
        tuning_log_dir = os.path.join(hp.log_dir, 'tuning')
        os.makedirs(tuning_log_dir, exist_ok=True)  # 確保目錄存在
        save_path = os.path.join(tuning_log_dir, 'best_params.json')
        
        with open(save_path, 'w') as f:
            json.dump(results_to_save, f, indent=4)
            
        print(f"已將排名前 {top_n} 的參數組合儲存至 {save_path}")

    elif hp.mode == "retrain":
        tuning_log_dir = os.path.join(hp.log_dir, 'tuning')
        params_path = os.path.join(tuning_log_dir, 'best_params.json')
        
        if not os.path.exists(params_path):
            raise FileNotFoundError(f"找不到候選參數檔案: {params_path}。請先執行 'tune' 模式。")
            
        with open(params_path, 'r') as f:
            best_trials = json.load(f)
            
        print(f"從 {params_path} 載入了 {len(best_trials)} 組候選參數。")
        
        retrain_results = []
        n_seeds = 10 # 多種子驗證的次數

        # 外層迴圈: 遍歷候選參數
        for i, trial_data in enumerate(best_trials):
            params = trial_data['params']
            print(f"\n--- 正在驗證第 {i+1}/{len(best_trials)} 組參數 ---")
            print(f"參數: {params}")
            
            seed_scores = []
            
            # 內層迴圈: 遍歷種子
            for seed in range(n_seeds):
                print(f"  --- 種子 {seed+1}/{n_seeds} ---")
                
                # 更新超參數
                hp = Hyperparameters.from_args(args)
                hp.learning_rate = params['learning_rate']
                hp.gamma = params['gamma']
                hp.gae_lambda = params['gae_lambda']
                hp.ent_coef = params['ent_coef']
                hp.clip_range = params['clip_range']
                hp.seed = seed # 設定當前的種子

                # 為這次訓練設定獨立的日誌目錄
                hp.tensorboard_log_dir = os.path.join(hp.tensorboard_log_dir, 'retrain', f"params_{i}", f"seed_{seed}")
                if hp.model_dir:
                    hp.model_dir = os.path.join(hp.model_dir, 'retrain', f"params_{i}", f"seed_{seed}")

                # 實例化並執行 Trainer
                try:
                    trainer = Trainer(hp=hp, args=args, data=datas, config=config)
                    trainer.train() # 這裡使用標準的 train 方法
                    
                    # 從 trainer 的 callback 中獲取分數
                    final_score = trainer.eval_callback.best_metric_value if hasattr(trainer, "eval_callback") else -1.0
                    seed_scores.append(final_score)
                    print(f"  種子 {seed+1} 的分數: {final_score:.4f}")

                except Exception as e:
                    print(f"  種子 {seed+1} 的訓練過程中發生錯誤: {e}")
                    seed_scores.append(-1.0) # 發生錯誤時記錄為一個差的分數

            # 計算平均值和標準差
            mean_score = sum(seed_scores) / len(seed_scores)
            std_dev = (sum([(s - mean_score) ** 2 for s in seed_scores]) / len(seed_scores)) ** 0.5
            
            print(f"--- 第 {i+1} 組參數驗證完成 ---")
            print(f"平均分數: {mean_score:.4f}")
            print(f"標準差: {std_dev:.4f}")

            retrain_results.append({
                "params_set": i,
                "params": params,
                "mean_score": mean_score,
                "std_dev": std_dev,
                "individual_scores": seed_scores
            })
            
        # 排序並儲存最終結果
        retrain_results.sort(key=lambda x: x['mean_score'], reverse=True)
        
        os.makedirs(tuning_log_dir, exist_ok=True)  # 確保目錄存在
        results_save_path = os.path.join(tuning_log_dir, 'retrain_results.json')
        with open(results_save_path, 'w') as f:
            json.dump(retrain_results, f, indent=4)
            
        print(f"\n多種子驗證完成。已將結果儲存至 {results_save_path}")
        print("最佳參數組合:")
        best_result = retrain_results[0]
        print(f"  平均分數: {best_result['mean_score']:.4f}")
        print(f"  標準差: {best_result['std_dev']:.4f}")
        print("  參數:")
        for key, value in best_result['params'].items():
            print(f"    {key}: {value}")
    else:
        raise ValueError(f"不支援的模式: {hp.mode}")

if __name__ == "__main__":
    main()
