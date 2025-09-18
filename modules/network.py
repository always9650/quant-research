import torch
import torch.nn as nn
import torch.nn.functional as F
from abc import ABC, abstractmethod
from typing import Tuple

class NetworkBase(ABC, nn.Module):
    """
    神經網路的抽象基類。

    所有具體的網路實現（如 ResNet, Transformer）都應繼承此類。
    定義了網路必須實現的核心方法：forward 和 get_policy_value。
    """
    def __init__(self, input_dim: int, num_actions: int):
        """
        初始化 NetworkBase。

        Args:
            input_dim (int): 輸入狀態向量的維度。
            num_actions (int): 可能的動作數量 (例如買入/賣出)。
        """
        super().__init__()
        self.input_dim = input_dim
        self.num_actions = num_actions

    @abstractmethod
    def forward(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向傳播方法。

        Args:
            state (torch.Tensor): 輸入狀態張量。

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: 包含策略 logits 和狀態價值的元組。
        """
        pass

    def get_policy_value(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        獲取策略機率和狀態價值。

        Args:
            state (torch.Tensor): 輸入狀態張量。

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: 包含策略機率 (softmax 輸出) 和狀態價值的元組。
        """
        policy_logits, value = self.forward(state)
        policy_probs = F.softmax(policy_logits, dim=-1)
        return policy_probs, value

class PositionalEncoding(nn.Module):
    """
    為 Transformer 序列輸入添加位置編碼。
    """
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-torch.log(torch.tensor(10000.0)) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0) # (1, max_len, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x (torch.Tensor): 輸入張量 (batch_size, sequence_length, d_model)。
        Returns:
            torch.Tensor: 添加位置編碼後的張量。
        """
        x = x + self.pe[:, :x.size(1)]
        return x

class Transformer(NetworkBase):
    """
    基於 Transformer 架構的神經網路。

    適用於處理序列數據，例如時間序列特徵。
    輸入形狀為 (batch_size, n_step, feature_dim)。
    """
    def __init__(self, n_step: int, feature_dim: int, num_actions: int, num_encoder_layers: int = 6,
                 d_model: int = 256, nhead: int = 8, dim_feedforward: int = 512, dropout_rate: float = 0.1):
        """
        初始化 Transformer 模型。

        Args:
            n_step (int): 時間步長 (序列長度)。
            feature_dim (int): 每個時間步的特徵維度。
            num_actions (int): 可能的動作數量。
            num_encoder_layers (int): Transformer 編碼器層的數量。
            d_model (int): 模型中的特徵維度。
            nhead (int): 多頭注意力機制中的頭數。
            dim_feedforward (int): 前饋網路的隱藏層維度。
            dropout_rate (float): Dropout 層的丟棄機率。
        """
        super().__init__(feature_dim, num_actions) # NetworkBase 的 input_dim 現在是 feature_dim
        self.n_step = n_step
        self.feature_dim = feature_dim
        self.d_model = d_model

        # 將每個時間步的 feature_dim 映射到 d_model
        self.input_projection = nn.Linear(feature_dim, d_model)
        
        # 位置編碼
        self.positional_encoding = PositionalEncoding(d_model, max_len=n_step)

        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward, dropout=dropout_rate, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_encoder_layers)

        # 策略頭
        self.policy_head = nn.Linear(d_model, num_actions)

        # 價值頭
        self.value_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Linear(d_model // 2, 1),
            nn.Tanh()
        )

    def forward(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向傳播。

        Args:
            state (torch.Tensor): 輸入狀態張量 (batch_size, n_step, feature_dim)。

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: 包含策略 logits 和狀態價值的元組。
        """
        # 將 feature_dim 映射到 d_model
        x = self.input_projection(state) # (batch_size, n_step, d_model)
        
        # 添加位置編碼
        x = self.positional_encoding(x) # (batch_size, n_step, d_model)

        # 傳遞給 Transformer 編碼器
        transformer_output = self.transformer_encoder(x) # (batch_size, n_step, d_model)
        
        # 對序列維度進行平均池化，將 (batch_size, n_step, d_model) 轉換為 (batch_size, d_model)
        # 這樣可以匯總所有時間步的資訊
        output_features = transformer_output.mean(dim=1) # (batch_size, d_model)

        policy_logits = self.policy_head(output_features)
        value = self.value_head(output_features)

        return policy_logits, value

# 範例使用
if __name__ == "__main__":
    # 測試 ResNet
    print("--- 測試 ResNet ---")
    n_step = 10 # 假設時間步長為 10
    feature_dim = 5 # 假設每個時間步有 5 個特徵
    num_actions = 3 # 買入/賣出/持有

    # 測試 Transformer
    print("\n--- 測試 Transformer ---")
    # Transformer 現在也處理 (batch, n_step, feature_dim)
    transformer_model = Transformer(n_step=n_step, feature_dim=feature_dim, num_actions=num_actions, 
                                    num_encoder_layers=2, d_model=128, nhead=4, dim_feedforward=256, dropout_rate=0.1)
    dummy_state_transformer = torch.randn(1, n_step, feature_dim) 
    policy_probs_trans, value_trans = transformer_model.get_policy_value(dummy_state_transformer)
    print(f"Transformer 策略機率形狀: {policy_probs_trans.shape}")
    print(f"Transformer 狀態價值形狀: {value_trans.shape}")
    assert policy_probs_trans.shape == (1, num_actions)
    assert value_trans.shape == (1, 1)

    # 測試批次輸入
    print("\n--- 測試批次輸入 ---")
    batch_size = 4
    dummy_batch_state_resnet = torch.randn(batch_size, n_step, feature_dim)
    
    dummy_batch_state_transformer = torch.randn(batch_size, n_step, feature_dim)
    policy_probs_batch_trans, value_batch_trans = transformer_model.get_policy_value(dummy_batch_state_transformer)
    print(f"Transformer 批次策略機率形狀: {policy_probs_batch_trans.shape}")
    print(f"Transformer 批次狀態價值形狀: {value_batch_trans.shape}")
    assert policy_probs_batch_trans.shape == (batch_size, num_actions)
    assert value_batch_trans.shape == (batch_size, 1)
