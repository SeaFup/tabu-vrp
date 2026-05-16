from torch import nn
import math
from graph_encoder import GraphAttentionEncoder

class AttentionModel(nn.Module):

    VEHICLE_CAPACITY = 1.  # (w.l.o.g. vehicle capacity is 1, demands should be scaled)

    def __init__(self,
                 embedding_dim,
                 hidden_dim,
                 n_encode_layers=3,  # 自注意力层数
                 tanh_clipping=10.,  # 用于限制注意力分数的范围
                 normalization='batch',
                 n_heads=1,   # 8
                 fix_norm_factor=False):  # 是否固定归一化因子。
        super(AttentionModel, self).__init__()

        self.embedding_dim = embedding_dim
        self.norm_factor = 1 / math.sqrt(embedding_dim) if fix_norm_factor else math.sqrt(embedding_dim)
        self.hidden_dim = hidden_dim
        self.n_encode_layers = n_encode_layers
        self.decode_type = None
        self.tanh_clipping = tanh_clipping
        self.n_heads = n_heads

        # 前一个节点坐标，自己的坐标，后一个节点的坐标，demand = 2*3+1=7  <-- 论文里的说法，代码见于critic_network.py中_embedding函数
        node_dim = 7

        self.init_embed = nn.Linear(node_dim, embedding_dim)

        self.embedder = GraphAttentionEncoder(
            n_heads=n_heads,
            embed_dim=embedding_dim,
            n_layers=self.n_encode_layers,
            normalization=normalization
        )

    def forward(self, input_info, pos_enc, temperature):
        """
        :param input_info: (batch_size, 100, 7) 每个节点的嵌入信息，先是客户节点再是depot
        :param pos_enc: (batch_size, 100, 128) pos_enc是节点位置编码信息，先是客户节点再是depot
        :param test: 是否为测试模式，train_batch中policy_old输入默认为False
        """
        
        # 维数为(batch_size, 100, 128)
        to_attention = self.init_embed(input_info)+pos_enc

        neighborhood_set = self.embedder(to_attention, temperature)
        return neighborhood_set


