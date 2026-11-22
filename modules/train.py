import os
import numpy as np
import pandas as pd
from typing import Dict, Any, Optional

from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3 import PPO
from sb3_contrib import MaskablePPO

from modules.device import select_device
from modules.params import Hyperparameters
from modules.load_data import LoadedData
from modules.make_env import make_env
from modules.network import (
    CustomActorCriticPolicy, MultiTargetActorCriticPolicy,
    TransformerFeaturesExtractor, LSTMFeaturesExtractor, Transformer3DFeaturesExtractor,
)
from modules.performance_metrics import PerformanceMetrics
from modules.recoder import Recoder
from modules.callback import build_callbacks, EvalContext
from sb3_contrib.common.maskable.evaluation import evaluate_policy


def _build_model(
    hp: Hyperparameters,
    env,
    tensorboard_log: Optional[str] = None,
    verbose: int = 0,
    aux_oracle_loader=None,
    aux_bar_idx_offset: int = 0,
):
    """依 hp 選擇正確的 policy 與 extractor，建立 MaskablePPO/PPO 模型。

    enable_aux_value_head=True（single 系列）時改用 MaskablePPOWithAux + 記錄 bar_idx 的
    AuxMaskableRolloutBuffer；aux_oracle_loader / aux_bar_idx_offset 由 Trainer 預建並傳入。
    """
    _PPO_MODES = {'multi_long', 'multi_long_leverage'}
    env_mode = hp.env_mode
    is_multi = env_mode.startswith('multi')
    device = select_device(hp.device)
    enable_aux = bool(getattr(hp.network, 'enable_aux_value_head', False))
    if enable_aux and is_multi:
        raise NotImplementedError(
            "enable_aux_value_head 目前僅支援 single 系列（MaskablePPO + 共享 backbone）；"
            "multi-target 的 aux head 待 Phase 4。"
        )

    if is_multi:
        d_model = hp.transformer_hidden_dim
        features_extractor_class = Transformer3DFeaturesExtractor
        features_extractor_kwargs = {
            "num_encoder_layers": hp.transformer_num_layers,
            "d_model": d_model,
            "nhead": hp.transformer_num_heads,
            "dim_feedforward": hp.transformer_dim_feedforward,
            "dropout_rate": hp.transformer_dropout_rate,
            "num_cross_layers": hp.network.transformer_num_cross_layers,
            "pooling_mode": hp.network.pooling_mode,
            "norm_first": hp.network.transformer_norm_first,
        }
        policy_class = MultiTargetActorCriticPolicy
        policy_kwargs = {
            "features_extractor_class": features_extractor_class,
            "features_extractor_kwargs": features_extractor_kwargs,
            "m_target": hp.m_target,
            "d_model": d_model,
        }
        AlgoClass = PPO if env_mode in _PPO_MODES else MaskablePPO
    else:
        if hp.nn_model_type == 'Transformer':
            features_extractor_class = TransformerFeaturesExtractor
            features_extractor_kwargs = {
                "num_encoder_layers": hp.transformer_num_layers,
                "d_model": hp.transformer_hidden_dim,
                "nhead": hp.transformer_num_heads,
                "dim_feedforward": hp.transformer_dim_feedforward,
                "dropout_rate": hp.transformer_dropout_rate,
                "pooling_mode": hp.network.pooling_mode,
                "norm_first": hp.network.transformer_norm_first,
            }
            net_arch = dict(
                pi=[hp.mlp_head_hidden_dim] * hp.mlp_head_layers,
                vf=[hp.mlp_head_hidden_dim] * hp.mlp_head_layers,
            )
        elif hp.nn_model_type == 'LSTM':
            features_extractor_class = LSTMFeaturesExtractor
            features_extractor_kwargs = {
                "hidden_size": hp.lstm_hidden_size,
                "num_layers": hp.lstm_num_layers,
                "dropout_rate": hp.lstm_dropout_rate,
            }
            net_arch = dict(
                pi=[hp.mlp_head_hidden_dim] * hp.mlp_head_layers,
                vf=[hp.mlp_head_hidden_dim] * hp.mlp_head_layers,
            )
        else:
            raise ValueError(f"不支援的網路模型: {hp.nn_model_type}")
        policy_class = CustomActorCriticPolicy
        policy_kwargs = {
            "features_extractor_class": features_extractor_class,
            "features_extractor_kwargs": features_extractor_kwargs,
            "net_arch": net_arch,
        }
        AlgoClass = MaskablePPO

    # MCTS Oracle Phase 2：single 系列啟用 aux head 時切換到 MaskablePPOWithAux。
    extra_kwargs = {}
    if enable_aux:
        from modules.maskable_ppo_with_aux import MaskablePPOWithAux
        from modules.buffers import AuxMaskableRolloutBuffer
        AlgoClass = MaskablePPOWithAux
        extra_kwargs = {
            "rollout_buffer_class": AuxMaskableRolloutBuffer,
            "aux_hp": hp,
            "aux_oracle_loader": aux_oracle_loader,
            "aux_oracle_signals_path": hp.network.aux_value_oracle_signals_path,
            "aux_value_loss_weight": hp.network.aux_value_loss_weight,
            "aux_value_normalize": hp.network.aux_value_normalize,
            "aux_bar_idx_offset": aux_bar_idx_offset,
        }

    # Stage 2 DQfD（§9-3）：single 系列啟用 demo forcing 時切換到 MaskablePPOWithDemo。
    enable_demo = bool(getattr(hp.network, 'enable_dqfd_demo', False))
    if enable_demo:
        if enable_aux:
            raise NotImplementedError("enable_dqfd_demo 與 enable_aux_value_head 互斥。")
        if is_multi:
            raise NotImplementedError("enable_dqfd_demo 僅支援 single 系列（MaskablePPO）。")
        demo_path = str(getattr(hp.network, 'dqfd_demo_path', '') or '')
        if not demo_path:
            raise ValueError("enable_dqfd_demo=True 需要 network.dqfd_demo_path（s2_make_demo.py 產出）。")
        from modules.maskable_ppo_with_demo import MaskablePPOWithDemo
        AlgoClass = MaskablePPOWithDemo
        extra_kwargs = {
            "demo_path": demo_path,
            "demo_force_window": hp.network.dqfd_force_window,
            "demo_p_start": hp.network.dqfd_p_start,
            "demo_anneal_end_steps": hp.network.dqfd_anneal_end_steps,
        }
        # Stage 4 BC 輔助損失（flag-gated：dqfd_bc_coef>0 才換 buffer / 開 BC train path）
        bc_coef = float(getattr(hp.network, 'dqfd_bc_coef', 0.0))
        if bc_coef > 0.0:
            from modules.buffers import DemoMaskableRolloutBuffer
            extra_kwargs.update({
                "rollout_buffer_class": DemoMaskableRolloutBuffer,
                "bc_coef": bc_coef,
                "bc_coef_end": float(getattr(hp.network, 'dqfd_bc_coef_end', 0.1)),
                "bc_anneal_end_steps": int(getattr(hp.network, 'dqfd_bc_anneal_end_steps',
                                                   1_500_000)),
                "bc_use_weights": bool(getattr(hp.network, 'dqfd_bc_use_weights', False)),
            })

    # Stage 3（PROMPT_stage3 §D）：single 系列啟用 KL 錨時切換到 MaskablePPOWithKL。
    enable_kl = bool(getattr(hp.network, 'enable_kl_anchor', False))
    if enable_kl:
        if enable_aux or enable_demo:
            raise NotImplementedError(
                "enable_kl_anchor 與 enable_aux_value_head / enable_dqfd_demo 互斥。")
        if is_multi:
            raise NotImplementedError("enable_kl_anchor 僅支援 single 系列（MaskablePPO）。")
        kl_init_path = str(getattr(hp.network, 'kl_anchor_init_path', '') or '')
        if not kl_init_path:
            raise ValueError("enable_kl_anchor=True 需要 network.kl_anchor_init_path（s3_distill.py 產出）。")
        kl_beta = float(getattr(hp.network, 'kl_anchor_beta', 0.1))
        if kl_beta < 0.02:
            raise ValueError(f"kl_anchor_beta={kl_beta} 低於預登記下限 0.02（錨失效警報，§D）。")
        from modules.maskable_ppo_with_kl import MaskablePPOWithKL
        AlgoClass = MaskablePPOWithKL
        extra_kwargs = {
            "kl_init_path": kl_init_path,
            "kl_beta": kl_beta,
        }

    return AlgoClass(
        policy_class,
        env,
        learning_rate=hp.learning_rate,
        n_steps=hp.n_steps,
        batch_size=hp.batch_size,
        n_epochs=hp.n_epochs,
        gamma=hp.gamma,
        gae_lambda=hp.gae_lambda,
        clip_range=hp.clip_range,
        ent_coef=hp.ent_coef,
        vf_coef=hp.vf_coef,
        max_grad_norm=hp.max_grad_norm,
        tensorboard_log=tensorboard_log,
        policy_kwargs=policy_kwargs,
        verbose=verbose,
        device=device,
        seed=hp.seed,
        **extra_kwargs,
    )


class Trainer:
    # 定義動作常量
    Sell = 0
    Buy = 1
    Hold = 2
    # 定義交易結果常量
    Fail = 0
    Success = 1
    # 定義持倉狀態常量
    ShortPosition = -1
    NoPosition = 0
    BuyPosition = 1
    
    def __init__(self, hp: Hyperparameters, args: Optional[Dict[str, Any]] = None, data: Optional[LoadedData] = None, config=None):
        self.hp = hp
        self.args = args
        self.recorder = Recoder(self.hp)
        self.config = config

        # --- 1. 資料載入與預處理 ---
        if data is None:
            self.recorder.log_text("未提供外部數據...")
            raise ValueError("未提供外部數據")

        self.recorder.log_text("使用外部傳入的已載入數據。")
        self.train_datas = data.train_datas
        self.valid_datas = data.valid_datas
        self.test_datas  = data.test_datas
        self.npy_train   = data.npy_train
        self.npy_valid   = data.npy_valid
        self.npy_test    = data.npy_test
        self.npy_symbols = data.symbols

        # --- 2. 建立訓練和評估環境 ---
        self.env = DummyVecEnv([make_env(
            datas=self.train_datas,
            mode="train",
            hp=self.hp,
            trainer=self,
            config=self.config,
            Sell=self.Sell,
            Buy=self.Buy,
            Hold=self.Hold,
            Fail=self.Fail,
            Success=self.Success,
            npy_array=self.npy_train,
            symbols=self.npy_symbols,
        )])

        self.eval_env = DummyVecEnv([make_env(
            datas=self.valid_datas,
            mode="valid",
            hp=self.hp,
            trainer=self,
            config=self.config,
            Sell=self.Sell,
            Buy=self.Buy,
            Hold=self.Hold,
            Fail=self.Fail,
            Success=self.Success,
            npy_array=self.npy_valid,
            symbols=self.npy_symbols,
        )])

        # MCTS Oracle Phase 2：啟用 aux head 時，預建 OracleSignalLoader 並以 timestamp
        # 對齊算出 env current_step → oracle 絕對 bar_idx 的 offset（processor warmup 會
        # 讓 cache 與 raw 絕對 index 差固定列數）。loader 預建可避免 model 內重讀 parquet。
        aux_oracle_loader = None
        aux_bar_idx_offset = 0
        if getattr(self.hp.network, 'enable_aux_value_head', False):
            aux_oracle_loader, aux_bar_idx_offset = self._build_aux_oracle()

        # 建立模型（policy / extractor / algo 選擇封裝在 _build_model 中）
        self.model = _build_model(
            self.hp, self.env,
            tensorboard_log=self.hp.tensorboard_log_dir, verbose=0,
            aux_oracle_loader=aux_oracle_loader,
            aux_bar_idx_offset=aux_bar_idx_offset,
        )

        # 如果提供了模型路徑，則載入模型
        # 注意：SB3 的 .load() 是 classmethod，回傳「新」模型實例而非原地載入。
        # 必須將回傳值賦回 self.model（並綁定 env），否則 evaluate 會跑未訓練的初始權重。
        if self.hp.model_path:
            self.model = type(self.model).load(
                self.hp.model_path,
                env=self.env,
                device=select_device(self.hp.device),
            )
            self.recorder.log_text(f"已載入模型: {self.hp.model_path}")
        elif self.hp.mode == "evaluate":
            self.recorder.log_text("警告: 評估模式未提供模型路徑。")

        # 在環境創建後初始化 PerformanceMetrics
        self.performance_metrics = PerformanceMetrics(
            initial_cash=self.hp.initial_balance,
            hyperparameters=self.hp,
            Buy=self.Buy, Sell=self.Sell, Hold=self.Hold,
        )

    def _build_aux_oracle(self):
        """建 OracleSignalLoader 並以 timestamp 對齊算 env current_step → oracle bar_idx offset。

        env（single 系列）實際迭代 train_datas[symbol]，current_step 是該 DataFrame 的 0-based
        index。oracle parquet 的 bar_idx 是 raw 全表絕對 index；兩者因 processor warmup 砍列
        而有固定 offset = oracle.bar_idx_for_ts(train_datas 首筆 ts)。
        """
        from modules.aux_value_head import OracleSignalLoader

        nc = self.hp.network
        loader = OracleSignalLoader(
            parquet_path=nc.aux_value_oracle_signals_path,
            normalize=nc.aux_value_normalize,
        )
        if not self.train_datas:
            raise ValueError("aux head 啟用但 train_datas 為空（single 系列才支援 aux head）。")
        symbol = next(iter(self.train_datas))
        df = self.train_datas[symbol]
        first_ts = df['Date'].iloc[0] if 'Date' in df.columns else df.index[0]
        offset = loader.bar_idx_for_ts(first_ts)
        if offset is None:
            raise ValueError(
                f"[AUX] 無法在 oracle parquet 對齊 env train 首筆 ts={first_ts}"
                f"（symbol={symbol}）；請確認 oracle split 與 train 資料同源。"
            )
        self.recorder.log_text(
            f"[AUX] oracle={len(loader)} bars；train 首筆 ts={first_ts} → bar_idx offset={offset}；"
            f"λ_aux={nc.aux_value_loss_weight}，normalize={nc.aux_value_normalize}"
        )
        return loader, int(offset)

    def _log_expert_rewards(self, expert_rewards: Dict, step_count: int, label: str):
        for rule_name, rule_reward_list in expert_rewards.items():
            if rule_reward_list: # 確保列表不為空
                self.recorder.log_histogram(
                    tag=f"{label}/expert_rewards/{rule_name}",
                    values=np.array(rule_reward_list),
                    global_step=step_count
                )

    def train(self):
        """
        執行訓練循環。
        """
        if self.hp.mode == "evaluate":
            self.evaluate()
            return

        # 在新架構下，數據已在環境中，我們只需調用 learn 一次。
        # 訓練的總時長現在由 hp.total_timesteps 決定。
        total_timesteps = self.hp.total_timesteps

        self.recorder.log_text(f"開始訓練，總時長為 {total_timesteps} steps。")

        trial = self.args.get('trial') if (self.hp.mode == "tune" and self.args) else None
        # 保存 EvalContext：walk-forward 編排需於 train() 後讀回該 fold 的 best_metric。
        self.eval_ctx = EvalContext()
        callback = build_callbacks(
            hp=self.hp,
            eval_env=self.eval_env,
            train_env=self.env,
            performance_metrics=self.performance_metrics,
            trial=trial,
            eval_ctx=self.eval_ctx,
            recorder=self.recorder,
            verbose=1,
        )
        
        self.model.learn(
            total_timesteps=total_timesteps,
            callback=callback,
            log_interval=1,
            tb_log_name="Training",
            reset_num_timesteps=True,
            progress_bar=self.hp.enable_tqdm,
        )

        # reward_dist v2：flag-gated 最終 checkpoint 落盤（避免 L-MO11 式 final 未落盤重建）
        if getattr(self.hp.run, 'save_final_model', False):
            tb_dir = self.model.logger.get_dir() if self.model.logger is not None else None
            tensorboard_name = os.path.basename(tb_dir) if tb_dir else "model"
            run_save_dir = os.path.join(self.hp.model_dir, tensorboard_name)
            os.makedirs(run_save_dir, exist_ok=True)
            final_path = os.path.join(
                run_save_dir, f"Final{tensorboard_name}_timesteps_{self.model.num_timesteps}")
            self.model.save(final_path)
            self.recorder.log_text(f"最終 checkpoint 已保存: {final_path}.zip")

        self.recorder.log_text("訓練完成。")
        self.recorder.close()

    def choose_evaluate_data(self) -> Dict[str, pd.DataFrame]:
        if self.hp.evaluate_data == 'train':
            return self.train_datas
        elif self.hp.evaluate_data == 'validate':
            return self.valid_datas
        elif self.hp.evaluate_data == 'test':
            return self.test_datas
        else:
            raise ValueError(f"不支援的模式: {self.hp.evaluate_data}")

    def _choose_evaluate_npy(self) -> Optional[np.ndarray]:
        if self.hp.evaluate_data == 'train':
            return self.npy_train
        elif self.hp.evaluate_data == 'validate':
            return self.npy_valid
        elif self.hp.evaluate_data == 'test':
            return self.npy_test
        else:
            raise ValueError(f"不支援的模式: {self.hp.evaluate_data}")

    def evaluate(self,) -> Dict[str, float]:
        """
        執行獨立的評估循環，現在使用 evaluate_policy。
        """
        if self.hp.mode != "evaluate":
            self.recorder.log_text("僅在評估模式下執行獨立評估。")
            return {}

        eval_data_dict = self.choose_evaluate_data()
        if not eval_data_dict:
            self.recorder.log_text("沒有可用的測試數據進行評估。")
            return {}

        eval_one_env = DummyVecEnv([make_env(
            datas=eval_data_dict, mode="eval", hp=self.hp, trainer=self,
            config=self.config,
            Sell=self.Sell, Buy=self.Buy, Hold=self.Hold, Fail=self.Fail, Success=self.Success,
            render_mode="human",
            npy_array=self._choose_evaluate_npy(),
            symbols=self.npy_symbols,
        )])

        for episode, symbol in enumerate(eval_data_dict):
            eval_one_env.env_method("set_active_data", symbol)

            evaluate_policy(
                self.model,
                eval_one_env,
                n_eval_episodes=1,
                deterministic=True,
                render=False,
                warn=False,
                use_masking=True,
            )

        self.recorder.log_text("評估完成。")
        self.recorder.close()
        return {}


# ══════════════════════════════════════════════════════════════════════════════
# Top-level entry-point functions (called by main.py dispatch table)
# ══════════════════════════════════════════════════════════════════════════════

def _walkforward_enabled(hp) -> bool:
    """W1：split_mode=walkforward + intraday(<1Day) + single-target 才啟用。
    1Day/1Week 因資料量不足自動 fallback 回 fixed（回傳 False）。"""
    from modules.load_data import is_intraday_freq
    if getattr(hp.data, 'split_mode', 'fixed') != 'walkforward':
        return False
    if hp.env_mode.startswith('multi'):
        return False  # walk-forward 目前僅支援 single-target
    return is_intraday_freq(hp.kline_freq)


def _reconstruct_dev_set(data) -> Dict[str, pd.DataFrame]:
    """從 fixed split 的 train_datas(70%) + valid_datas(30%) 還原「全 pre-2022 開發集」
    （兩者本就是同一開發集的時間順序前後段）。"""
    dev: Dict[str, pd.DataFrame] = {}
    symbols = set(data.train_datas) | set(data.valid_datas)
    for sym in symbols:
        parts = [d for d in (data.train_datas.get(sym), data.valid_datas.get(sym)) if d is not None and not d.empty]
        if not parts:
            continue
        dev[sym] = pd.concat(parts, ignore_index=True).sort_values("Date").reset_index(drop=True)
    return dev


def _run_walkforward(hp, data, config):
    """W1：在開發集上做 Rolling walk-forward RL 訓練。

    每 fold 為一次完整訓練（順序執行，禁止並行）；valid 用整個 fold-valid 窗評估
    （valid_segment_ratio=1.0，確定性 OOS，落實 C4a）。彙總跨 fold 的 best valid metric
    median/IQR。wf_final_on_test=True 時，另用全開發集重訓 final model 並對 test 評估一次。
    """
    import copy
    import numpy as np
    from modules.load_data import generate_walkforward_folds, LoadedData
    from modules.performance_metrics import METRIC_DISPLAY_NAMES

    k = int(getattr(hp.data, 'wf_n_folds', 3))
    rate = float(hp.train_valid_split_rate)
    purge_cfg = int(getattr(hp.data, 'wf_purge_bars', -1))
    purge = max(hp.window_sizes) if purge_cfg < 0 else purge_cfg
    primary_key = METRIC_DISPLAY_NAMES.get(hp.metric_for_best_model, "Sharpe Ratio")

    dev = _reconstruct_dev_set(data)
    if not dev:
        raise ValueError("walk-forward：開發集為空，無法切 fold。")

    # 每個 symbol 各自切 fold（single-target 通常單一 symbol）。
    per_symbol_folds = {
        sym: generate_walkforward_folds(df, k, rate, purge, min_window=hp.slide_window + 1)
        for sym, df in dev.items()
    }
    n_folds = min(len(v) for v in per_symbol_folds.values())

    base_tb = hp.tensorboard_log_dir
    base_model = hp.model_dir
    base_ckpt = hp.checkpoint_dir
    base_log = hp.log_dir

    print(f"[W1] walk-forward 啟動：K={n_folds} folds，train:valid={rate:.0%}:"
          f"{1-rate:.0%}，purge={purge} bars，primary={primary_key}")

    fold_scores = []
    for fi in range(n_folds):
        train_k = {sym: folds[fi][0] for sym, folds in per_symbol_folds.items()}
        valid_k = {sym: folds[fi][1] for sym, folds in per_symbol_folds.items()}
        n_tr = sum(len(d) for d in train_k.values())
        n_va = sum(len(d) for d in valid_k.values())

        hp_k = copy.deepcopy(hp)
        hp_k.data.split_mode = 'fixed'           # 避免遞迴；fold 內走標準訓練
        hp_k.data.valid_segment_ratio = 1.0      # 整個 fold-valid 窗確定性評估（落實 C4a）
        # walk-forward 整窗 eval 成本高 → 用 wf_evaluation_interval（預設 20）取代 fixed 的 10。
        hp_k.run.evaluation_interval = int(getattr(hp.run, 'wf_evaluation_interval', 20))
        hp_k.run.tensorboard_log_dir = os.path.join(base_tb, f"fold_{fi}") if base_tb else base_tb
        if base_model:
            hp_k.run.model_dir = os.path.join(base_model, f"fold_{fi}")
        if base_ckpt:
            hp_k.run.checkpoint_dir = os.path.join(base_ckpt, f"fold_{fi}")
        if base_log:
            hp_k.run.log_dir = os.path.join(base_log, f"fold_{fi}")

        fold_data = LoadedData(train_datas=train_k, valid_datas=valid_k, test_datas={})
        print(f"[W1] === Fold {fi+1}/{n_folds} ===  train={n_tr} bars / valid={n_va} bars")
        trainer = Trainer(hp=hp_k, args=None, data=fold_data, config=config)
        trainer.train()

        best = getattr(getattr(trainer, 'eval_ctx', None), 'best_metric', float('-inf'))
        if np.isfinite(best):
            fold_scores.append(float(best))
            print(f"[W1] Fold {fi+1} best {primary_key} = {best:.4f}")
        else:
            print(f"[W1] Fold {fi+1} 無有效 best metric（跳過聚合）。")

    # ── 跨 fold 聚合 ──
    if fold_scores:
        arr = np.array(fold_scores, dtype=float)
        med = float(np.median(arr))
        q25, q75 = float(np.percentile(arr, 25)), float(np.percentile(arr, 75))
        print(f"\n[W1] ===== walk-forward 彙總（{primary_key}）=====")
        print(f"[W1] folds={len(arr)}  median={med:.4f}  IQR=[{q25:.4f}, {q75:.4f}]  "
              f"mean={arr.mean():.4f}  std={arr.std():.4f}  raw={[round(x,4) for x in fold_scores]}")
        if base_log:
            os.makedirs(base_log, exist_ok=True)
            with open(os.path.join(base_log, 'walkforward_summary.txt'), 'w') as f:
                f.write(f"primary_metric={primary_key}\nn_folds={len(arr)}\n")
                f.write(f"median={med}\nq25={q25}\nq75={q75}\nmean={arr.mean()}\nstd={arr.std()}\n")
                f.write(f"raw_scores={fold_scores}\n")
    else:
        print("[W1] 無任何 fold 產生有效 metric。")

    # ── OPEN-1(i)：可選的 final-on-test（winner 確認用，預設關閉）──
    if getattr(hp.run, 'wf_final_on_test', False):
        _run_walkforward_final_on_test(hp, data, dev, config, base_tb, base_model, base_ckpt, base_log)


def _run_walkforward_final_on_test(hp, data, dev, config, base_tb, base_model, base_ckpt, base_log):
    """OPEN-1(i)：用全開發集重訓 final model，對 test 評估一次（test 僅此處被觸碰）。"""
    import copy
    from modules.load_data import LoadedData

    if not data.test_datas:
        print("[W1] wf_final_on_test=True 但無 test 資料，略過。")
        return

    hp_f = copy.deepcopy(hp)
    hp_f.data.split_mode = 'fixed'
    hp_f.data.valid_segment_ratio = 1.0
    hp_f.run.evaluation_interval = int(getattr(hp.run, 'wf_evaluation_interval', 20))
    hp_f.run.tensorboard_log_dir = os.path.join(base_tb, "final") if base_tb else base_tb
    if base_model:
        hp_f.run.model_dir = os.path.join(base_model, "final")
    if base_ckpt:
        hp_f.run.checkpoint_dir = os.path.join(base_ckpt, "final")
    if base_log:
        hp_f.run.log_dir = os.path.join(base_log, "final")

    # 訓練：train=全開發集；valid 暫用 test 之外的開發集尾段（data.valid_datas，test-pure）僅供監看。
    final_data = LoadedData(
        train_datas=dev,
        valid_datas=data.valid_datas if data.valid_datas else dev,
        test_datas=data.test_datas,
    )
    print("[W1] === FINAL：全開發集重訓 → test 一次性 OOS ===")
    trainer = Trainer(hp=hp_f, args=None, data=final_data, config=config)
    trainer.train()

    # 對 test 評估一次（用訓練後的 in-memory final model）。
    test_metrics = _evaluate_model_on_datas(trainer, hp_f, config, data.test_datas)
    print(f"[W1] FINAL test 一次性 OOS 指標：{test_metrics}")
    if base_log:
        os.makedirs(os.path.join(base_log, "final"), exist_ok=True)
        with open(os.path.join(base_log, "final", "test_oos_metrics.txt"), 'w') as f:
            for kk, vv in test_metrics.items():
                f.write(f"{kk}={vv}\n")


def _evaluate_model_on_datas(trainer, hp, config, test_datas) -> Dict[str, float]:
    """在 test 資料上跑一次 deterministic + masked evaluate，回傳純量指標。"""
    from modules.callback import PerformanceMetricCollector

    test_env = DummyVecEnv([make_env(
        datas=test_datas, mode="valid", hp=hp, trainer=trainer, config=config,
        Sell=trainer.Sell, Buy=trainer.Buy, Hold=trainer.Hold,
        Fail=trainer.Fail, Success=trainer.Success,
        npy_array=None, symbols=None,
    )])
    collector = PerformanceMetricCollector(
        performance_metrics=trainer.performance_metrics, log_expert_rewards=False)

    def _cb(locals_, globals_):
        collector.on_eval_step(locals_, globals_)

    out: Dict[str, float] = {}
    for sym in test_datas:
        test_env.env_method("set_active_data", sym)
        collector.reset()
        evaluate_policy(trainer.model, test_env, n_eval_episodes=1, deterministic=True,
                        render=False, warn=False, use_masking=True, callback=_cb)
        for res in collector.get_results():
            for mk, mv in res["metrics"].items():
                if isinstance(mv, (int, float)):
                    out[mk] = float(mv)
    test_env.close()
    return out


def run_train(hp, data, config, trial=None):
    """Train a model. Pass `trial` for Optuna-pruning support inside tune mode."""
    if _walkforward_enabled(hp):
        _run_walkforward(hp, data, config)
        return
    args = {'trial': trial} if trial is not None else None
    trainer = Trainer(hp=hp, args=args, data=data, config=config)
    trainer.train()


def run_evaluate(hp, data, config):
    """Evaluate a saved model on the eval dataset."""
    trainer = Trainer(hp=hp, data=data, config=config)
    trainer.evaluate()


def run_tune(hp, data, config):
    """Stage-1 hyperparameter search via Optuna. Saves top-N params to JSON."""
    import json, os, optuna
    from modules.tuning import check_trial_reaches_eval, check_tune_search, pruner_warmup

    check_tune_search(hp)
    # 單一 env 的 DummyVecEnv（見 Trainer.__init__）；main.py 已在載入資料前檢查過，這裡是直接呼叫 run_tune 時的防線。
    check_trial_reaches_eval(hp, n_envs=1)
    n_warmup_steps, interval_steps = pruner_warmup(hp)
    pruner = optuna.pruners.MedianPruner(
        n_startup_trials=15,
        n_warmup_steps=n_warmup_steps,
        interval_steps=interval_steps,
    )
    study = optuna.create_study(
        study_name="rl_quant_ppo_tuning", direction="maximize", pruner=pruner
    )

    print("正在準備數據和環境，此過程僅執行一次...")
    trainer = Trainer(hp=hp, data=data, config=config)
    print("數據和環境準備完成。")

    try:
        # A crashed trial is recorded as FAIL (objective logs the traceback and re-raises)
        # and the search continues; it never receives a score.
        study.optimize(
            lambda trial: _tune_objective(trial, trainer),
            n_trials=int(hp.tune_n_trials),
            catch=(Exception,),
        )
    finally:
        print("優化結束，正在關閉環境...")
        if trainer.env:
            trainer.env.close()
        if trainer.eval_env:
            trainer.eval_env.close()
        print("環境已關閉。")

    top_n = 5
    top_trials = _top_completed_trials(study, top_n)
    if not top_trials:
        raise _no_completed_trials_error(study)
    best_trial = top_trials[0]
    print(f"最佳試驗: Value={best_trial.value}  Params={best_trial.params}")

    results_to_save = [
        {"trial_number": t.number, "value": t.value, "params": t.params}
        for t in top_trials
    ]
    tuning_log_dir = os.path.join(hp.log_dir, 'tuning')
    os.makedirs(tuning_log_dir, exist_ok=True)
    save_path = os.path.join(tuning_log_dir, 'best_params.json')
    with open(save_path, 'w') as f:
        json.dump(results_to_save, f, indent=4)
    print(f"已將排名前 {top_n} 的參數組合儲存至 {save_path}")


def _top_completed_trials(study, n: int) -> list:
    """Top-n COMPLETE trials by value (maximize).

    ``study.best_trials`` is the Pareto front -- for a single-objective study that is only the
    best trial, so it cannot supply several candidates for the multi-seed retrain.
    """
    import optuna
    done = study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.COMPLETE,))
    return sorted(done, key=lambda t: t.value, reverse=True)[:n]


_ERROR_SUMMARY_CHARS = 300


def _no_completed_trials_error(study) -> RuntimeError:
    """Explain why tune has no candidates: per-state counts plus the first FAIL's error tail.

    Replaces optuna's bare ``ValueError("No trials are completed yet.")`` from ``study.best_trial``.
    """
    trials = study.get_trials(deepcopy=False)
    counts: dict = {}
    for t in trials:
        counts[t.state.name] = counts.get(t.state.name, 0) + 1
    summary = ", ".join(f"{name}={n}" for name, n in sorted(counts.items()))
    msg = f"tune 沒有任何 COMPLETE trial（共 {len(trials)} 個：{summary}），不寫 best_params.json"
    failed = [t for t in trials if t.state.name == "FAIL"]
    if failed:
        first = failed[0]
        err = str(first.user_attrs.get("error", "（未記錄 error）")).strip()
        msg += f"；第一個失敗 trial {first.number}：{err[-_ERROR_SUMMARY_CHARS:]}"
    return RuntimeError(msg)


def _tune_objective(trial, trainer: "Trainer") -> float:
    """Optuna objective: suggest params, run short training, return best metric."""
    from modules.tuning import objective
    return objective(
        trial,
        hp=trainer.hp,
        train_env=trainer.env,
        eval_env=trainer.eval_env,
        performance_metrics=trainer.performance_metrics,
    )


RETRAIN_N_SEEDS = 10


def _seed_best_metric(trainer: "Trainer") -> Optional[float]:
    """Best validation metric of one finished run, or None when no evaluation produced one."""
    best = getattr(getattr(trainer, 'eval_ctx', None), 'best_metric', float('-inf'))
    return float(best) if np.isfinite(best) else None


def _summarize_seed_scores(params_set: int, params: dict, seed_scores: list,
                           seed_errors: dict) -> dict:
    """Aggregate per-seed metrics of one parameter set.

    Failed seeds are stored as None and excluded from mean/std (never replaced by a
    sentinel score); ``n_failed`` and ``errors`` keep the failure visible.
    """
    ok = [s for s in seed_scores if s is not None]
    return {
        "params_set": params_set, "params": params,
        "mean_score": float(np.mean(ok)) if ok else None,
        "std_dev": float(np.std(ok)) if ok else None,
        "n_ok": len(ok), "n_failed": len(seed_scores) - len(ok),
        "individual_scores": list(seed_scores),
        "errors": dict(seed_errors),
    }


def _rank_retrain_results(results: list) -> list:
    """Rank parameter sets: every seed finished first, then partially failed, then all failed.

    Within a group, higher mean score ranks first. A set whose crashed seeds were dropped is
    never ranked above a set that finished all seeds (that would reward survivorship).
    """
    def key(r):
        mean = r["mean_score"] if r["mean_score"] is not None else float('-inf')
        return (r["n_failed"] == 0, r["n_ok"] > 0, mean)
    return sorted(results, key=key, reverse=True)


def _run_seed(hp_seed, data, config) -> Optional[float]:
    trainer = Trainer(hp=hp_seed, data=data, config=config)
    trainer.train()
    return _seed_best_metric(trainer)


def run_retrain(hp, data, config, n_seeds: int = RETRAIN_N_SEEDS):
    """Stage-2 multi-seed robustness validation. Saves results to JSON.

    Each seed's score is the best validation metric (``hp.metric_for_best_model``) read from
    the trainer's ``EvalContext`` -- the same number SaveBestModelCallback selects on.
    """
    import json
    import traceback

    tuning_log_dir = os.path.join(hp.log_dir, 'tuning')
    params_path = os.path.join(tuning_log_dir, 'best_params.json')
    if not os.path.exists(params_path):
        raise FileNotFoundError(f"找不到候選參數檔案: {params_path}。請先執行 'tune' 模式。")

    with open(params_path, 'r') as f:
        best_trials = json.load(f)
    print(f"從 {params_path} 載入了 {len(best_trials)} 組候選參數。")
    for trial_data in best_trials:  # fail fast on an unknown key, before any training starts
        _params_to_namespace(hp, trial_data['params'], seed=0)

    retrain_results = []
    for i, trial_data in enumerate(best_trials):
        params = trial_data['params']
        print(f"\n--- 正在驗證第 {i+1}/{len(best_trials)} 組參數 ---")
        seed_scores, seed_errors = [], {}

        for seed in range(n_seeds):
            print(f"  --- 種子 {seed+1}/{n_seeds} ---")
            hp_seed = hp.from_args(_params_to_namespace(hp, params, seed))
            hp_seed.tensorboard_log_dir = os.path.join(hp.tensorboard_log_dir, 'retrain', f"params_{i}", f"seed_{seed}")
            if hp.model_dir:
                hp_seed.model_dir = os.path.join(hp.model_dir, 'retrain', f"params_{i}", f"seed_{seed}")
            try:
                score = _run_seed(hp_seed, data, config)
            except Exception:
                tb = traceback.format_exc()
                print(f"  種子 {seed+1} 失敗（不計入平均）:\n{tb}")
                seed_scores.append(None)
                seed_errors[str(seed)] = tb
                continue
            if score is None:
                print(f"  種子 {seed+1} 未產生有效評估指標（不計入平均）")
                seed_errors[str(seed)] = "no finite best_metric (no evaluation completed)"
            else:
                print(f"  種子 {seed+1} 完成：best metric = {score:.4f}")
            seed_scores.append(score)

        summary = _summarize_seed_scores(i, params, seed_scores, seed_errors)
        print(f"--- 第 {i+1} 組參數驗證完成 --- Mean={summary['mean_score']}  "
              f"Std={summary['std_dev']}  ok={summary['n_ok']}  failed={summary['n_failed']}")
        retrain_results.append(summary)

    retrain_results = _rank_retrain_results(retrain_results)
    os.makedirs(tuning_log_dir, exist_ok=True)
    results_save_path = os.path.join(tuning_log_dir, 'retrain_results.json')
    with open(results_save_path, 'w') as f:
        json.dump({"metric": hp.metric_for_best_model, "n_seeds": n_seeds,
                   "results": retrain_results}, f, indent=4)
    print(f"\n多種子驗證完成。結果儲存至 {results_save_path}")


def _tuned_param_dest(key: str) -> str:
    """Map a tuned-param key to its ``{section}__{field}`` dest for ``Hyperparameters.from_args``.

    Accepts ``section.field`` and the bare field names Optuna stores (``trial.suggest_float
    ("learning_rate", ...)``), resolving the bare name to the one section that owns it.
    Unknown or ambiguous keys raise ValueError -- before 1.14.7 the bare names became
    ``learning_rate`` dests that from_args never reads, so retrain silently used the defaults.
    """
    from dataclasses import fields as dc_fields
    from modules.params import SECTION_MAP, field_section

    section, dot, name = key.rpartition('.')
    try:
        if not dot:
            return f"{field_section(key)}__{key}"
        section_cls = dict(SECTION_MAP).get(section)
        if section_cls is None or name not in {f.name for f in dc_fields(section_cls)}:
            raise AttributeError(f"'{section}' 沒有欄位 '{name}'")
        return f"{section}__{name}"
    except AttributeError as e:
        raise ValueError(f"best_params.json 的參數 '{key}' 對不到 Hyperparameters 欄位：{e}") from e


def _params_to_namespace(hp, params: dict, seed: int):
    """Build a namespace that ``Hyperparameters.from_args()`` consumes: current hp + tuned params + seed."""
    import argparse
    from modules.params import SECTION_NAMES

    ns = argparse.Namespace()
    for section in SECTION_NAMES:
        for k, v in vars(getattr(hp, section)).items():
            setattr(ns, f"{section}__{k}", v)
    for key, value in params.items():
        setattr(ns, _tuned_param_dest(key), value)
    # seed is RunConfig.seed (read by _build_model as hp.seed); 'ppo__seed' was never read.
    ns.run__seed = seed
    return ns
