from torch import nn
from graph_encoder import MultiHeadAttentionLayer
import torch
import numpy as np


def position_encoding_init(n_position, emb_dim):  # 100，128
    """
    Init the sinusoid position encoding table
    """

    # keep dim 0 for padding token position encoding zero vector
    # pos与节点在路径中的位置对应，如序号51depot就对应pos=0，j代表是第几个维度，“2*”是哪来的？和原论文不一样
    position_enc = np.array([
        [pos / np.power(10000, 2 * (j // 2) / emb_dim) for j in range(emb_dim)]
        if pos != 0 else np.zeros(emb_dim) for pos in range(n_position)
    ])

    position_enc[1:, 0::2] = np.sin(position_enc[1:, 0::2])  # dim 2i
    position_enc[1:, 1::2] = np.cos(position_enc[1:, 1::2])  # dim 2i+1
    # torch.from_numpy() 是 PyTorch 提供的一个函数，用于将 NumPy 数组转换为 PyTorch 张量。
    # 它会共享内存，即如果修改了原始的 NumPy 数组，转换后的张量也会受到影响。因此，通常需要确保数据不会被意外修改。
    # 返回维数为 torch.Size(n_position, emb_dim)  100, 128
    return torch.from_numpy(position_enc).type(torch.FloatTensor)


class CriticNetwork(nn.Module):
    """
    注意和策略网络GraphAttentionEncoder比较，在论文中和这里在Node embedding及以前是完全一样的，之后的处理才会不一样
    """
    def __init__(
        self,
        input_dim,   # 在run.py中，输入7
        embedding_dim,  # opts.embedding_dim
        hidden_dim,  # opts.hidden_dim
        n_layers,  # opts.n_encode_layers
    ):
        super(CriticNetwork, self).__init__()
        
        self.init_embed = nn.Linear(input_dim, embedding_dim)

        self.project_graph = nn.Linear(embedding_dim, embedding_dim, bias=False)
        
        self.project_node = nn.Linear(embedding_dim, embedding_dim, bias=False)
        
        self.hidden_dim = hidden_dim
        
        self.encoder = nn.Sequential(*(
            MultiHeadAttentionLayer(n_heads=1, embed_dim=embedding_dim)
            for _ in range(n_layers)
        ))
        
        self.value_head = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)  # 对应Fig.3中critic网络的最后一层绿色框
        )

    def forward(self, route, demand, loc, i, p):
        """
        :param route: 传进来张量torch.Size([batch_size, n])
        :param demand: torch.Size([batch_size, N+1])
        :param loc: torch.Size([batch_size, N+1, 2])节点坐标信息
        :param i: 在train.py中，baseline.eval中调用自身属性self.critic(在run.py中定义)默认为None
        :param p: 与i一致，默认为None
        此函数有两个作用，若i（input_info：节点初始嵌入信息），p（pos_enc：节点位置编码信息）都为None的话，则生成节点的初始嵌入信息与节点位置编码信息
        若i,p不为None，则生成其对应的状态价值
        """
        if i is None:       
            input_info, pos_enc = self._emdedding(route, demand, loc)
            return input_info, pos_enc  # (batch_size, 100, 7), (batch_size, 100, 128)

        else:
            input_info, pos_enc = i, p
            
            hb = self.init_embed(input_info)+pos_enc  # +depot_embed[:, None, :].expand(*pos_enc.size())
            
            h = self.encoder(hb)
        
            graph_embed = h.mean(1)

            fixed_context = self.project_graph(graph_embed)[:, None, :]    # batchsize, 1, embed_dim
        
            node_feature = self.project_node(h)  # batch_size, gs, embed_dim
        
            fusion = node_feature + fixed_context.expand_as(node_feature)
        
            # 最终返回值为(batch_size, 1),因为.mean()会使得平均的指定维度消失
            return self.value_head(fusion.mean(dim=1))
    
    def _emdedding(self, route, demand, loc):
        """
        :param route: 传进来张量torch.Size([batch_size, n])
        :param demand: torch.Size([batch_size, N+1])
        :param loc: torch.Size([batch_size, N+1, 2])节点坐标信息
        :return:
        """

        loc_expanded = loc.gather(1, route.unsqueeze(2).repeat(1, 1, 2))
        demand_expanded = demand.gather(1, route)
        batch_size, num_nodes = route.size()

        enc = position_encoding_init(num_nodes, 128).cuda()  # 返回维数为 torch.Size(n_position, emb_dim)  100, 128
        batched_enc = enc.unsqueeze(0).repeat(batch_size, 1, 1)

        # 获取前一个节点和后一个节点的坐标
        prev_loc = torch.roll(loc_expanded, shifts=1, dims=1)  # 前一个节点
        next_loc = torch.roll(loc_expanded, shifts=-1, dims=1)  # 后一个节点

        # 构建 init_embeddings
        # route 的形状为 (batch_size, num_nodes)，表示每个节点的索引
        # 使用 gather 从 demand 中获取当前节点的需求
        current_demand = torch.gather(demand_expanded, 1, route)  # (batch_size, num_nodes)

        # 构建 init_embeddings
        init_embeddings = torch.cat([
            prev_loc,  # (batch_size, num_nodes, 2)
            loc_expanded,  # (batch_size, num_nodes, 2)
            next_loc,  # (batch_size, num_nodes, 2)
            current_demand.unsqueeze(-1)  # (batch_size, num_nodes, 1)
        ], dim=-1)  # (batch_size, num_nodes, 7)

        # (batch_size,100, 7), (batch_size,100, 128)
        return init_embeddings.cuda(), batched_enc

