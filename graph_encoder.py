import torch
import torch.nn.functional as F
import numpy as np
from torch import nn
import math


class SkipConnection(nn.Module):

    def __init__(self, module):
        super(SkipConnection, self).__init__()
        self.module = module

    def forward(self, input):
        return input + self.module(input)

# 与文章完全对应，策略网络中的Self-Attention Layer
class MultiHeadAttention(nn.Module):
    def __init__(
            self,
            n_heads,
            input_dim,
            embed_dim=None,
            val_dim=None,
            key_dim=None
    ):
        super(MultiHeadAttention, self).__init__()

        # 要么val_dim直接提供，要么val_dim = embed_dim // n_heads
        if val_dim is None:
            assert embed_dim is not None, "Provide either embed_dim or val_dim"
            val_dim = embed_dim // n_heads
        # 如果key_dim 没有提供，那么key_dim = val_dim
        if key_dim is None:
            key_dim = val_dim

        self.n_heads = n_heads
        self.input_dim = input_dim
        self.embed_dim = embed_dim
        self.val_dim = val_dim
        self.key_dim = key_dim

        self.norm_factor = 1 / math.sqrt(key_dim)  # See Attention is all you need

        self.W_query = nn.Parameter(torch.Tensor(n_heads, input_dim, key_dim))
        self.W_key = nn.Parameter(torch.Tensor(n_heads, input_dim, key_dim))
        self.W_val = nn.Parameter(torch.Tensor(n_heads, input_dim, val_dim))

        if embed_dim is not None:
            self.W_out = nn.Parameter(torch.Tensor(n_heads, key_dim, embed_dim))

        self.init_parameters()

    def init_parameters(self):
        # self.parameters() 是 torch.nn.Module 的一个方法，用于返回模型的所有可学习参数（即 torch.nn.Parameter 对象）。
        for param in self.parameters():  # 遍历所有可学习参数
            stdv = 1. / math.sqrt(param.size(-1))
            param.data.uniform_(-stdv, stdv)
            # param.data 是 torch.nn.Parameter 中的一个属性，用于直接访问参数的实际张量数据。
            # 它返回一个 torch.Tensor 对象，表示参数的数值内容。
            # 例如，在初始化参数时，可以使用 param.data 来直接修改参数的数值。

    def forward(self, q, h=None, mask=None):
        """

        :param q: queries (batch_size, n_query, input_dim)
        :param h: data (batch_size, graph_size, input_dim)
        :param mask: mask (batch_size, n_query, graph_size) or viewable as that (i.e. can be 2 dim if n_query == 1)
        Mask should contain 1 if attention is not possible (i.e. mask is negative adjacency)
        :return:
        """
        if h is None:
            h = q  # compute self-attention

        # h should be (batch_size, graph_size, input_dim)
        batch_size, graph_size, input_dim = h.size()
        n_query = q.size(1)
        assert q.size(0) == batch_size
        assert q.size(2) == input_dim
        assert input_dim == self.input_dim, "Wrong embedding dimension of input"

        # contiguous() 确保张量在内存中是连续存储的。如果张量在内存中不连续，某些操作（如 view）会失败，因此需要先调用 contiguous()。
        # view 是 PyTorch 中用于重塑张量形状的方法。
        # hflat (batch_size * graph_size, input_dim) flat展平的意思
        # qflat (batch_size * n_query, input_dim)
        hflat = h.contiguous().view(-1, input_dim)  # reshape
        qflat = q.contiguous().view(-1, input_dim)

        # last dimension can be different for keys and values
        shp = (self.n_heads, batch_size, graph_size, -1)
        shp_q = (self.n_heads, batch_size, n_query, -1)

        # 这行起及以下key/val_size就是key/val_dim应该
        # Calculate queries, (n_heads, n_query, graph_size, key/val_size) ???这行是什么鬼
        # Calculate queries, (n_heads, batch_size, n_query, key/val_size) Q是这个
        Q = torch.matmul(qflat, self.W_query).view(shp_q)
        # Calculate keys and values (n_heads, batch_size, graph_size, key/val_size)
        K = torch.matmul(hflat, self.W_key).view(shp)   
        V = torch.matmul(hflat, self.W_val).view(shp)

        # Calculate compatibility (n_heads, batch_size, n_query, graph_size)
        compatibility = self.norm_factor * torch.matmul(Q, K.transpose(2, 3))
            
        

        # Optionally apply mask to prevent attention
        if mask is not None:
            mask = mask.view(1, batch_size, n_query, graph_size).expand_as(compatibility)
            compatibility[mask] = -np.inf

        attn = F.softmax(compatibility, dim=-1)   
        # 使得attn的每一行和为1，n_query, graph_size大概率是相等的，不然不符合论文

        # If there are nodes with no neighbours then softmax returns nan so we fix them to 0
        if mask is not None:
            attnc = attn.clone()
            attnc[mask] = 0
            attn = attnc

        # (n_heads, batch_size, n_query, val_size)
        heads = torch.matmul(attn, V)

        # permute会造成张量存储不连续，所以需要contiguous之后，才能用view，view作用于连续对象
        # (n_heads, batch_size, n_query, val_size)变成(batch_size, n_query, n_heads, val_size)
        # (batch_size * n_query, n_heads * val_size)*(n_heads * key_dim, embed_dim)
        # key_dim若没有提供与val_size一致，然后(batch_size * n_query, embed_dim)
        # 最终变为(batch_size, n_query, embed_dim)
        out = torch.mm(
            heads.permute(1, 2, 0, 3).contiguous().view(-1, self.n_heads * self.val_dim),
            self.W_out.view(-1, self.embed_dim)
        ).view(batch_size, n_query, self.embed_dim)

        return out


"""
这一类是对应Fig.3中Compatibility Layer 和 Masked Softmax Layer
"""
class MultiHeadAttention_to_attn(nn.Module):
    def __init__(
            self,
            n_heads,
            input_dim,  # input_dim和embed_dim输入了相同而的值，都为embed_dim
            embed_dim=None,
            val_dim=None,
            key_dim=None
    ):
        super(MultiHeadAttention_to_attn, self).__init__()

        if val_dim is None:
            assert embed_dim is not None, "Provide either embed_dim or val_dim"
            val_dim = embed_dim // n_heads
        if key_dim is None:
            key_dim = val_dim

        self.n_heads = n_heads
        self.input_dim = input_dim
        self.embed_dim = embed_dim
        self.val_dim = val_dim
        self.key_dim = key_dim

        self.norm_factor = 1 / math.sqrt(key_dim)  # See Attention is all you need

        self.W_query = nn.Parameter(torch.Tensor(n_heads, input_dim, key_dim))
        self.W_key = nn.Parameter(torch.Tensor(n_heads, input_dim, key_dim))
        self.W_val = nn.Parameter(torch.Tensor(n_heads, input_dim, val_dim))

        # 自己定义，最后把100*100变为4*4
        self.relu = nn.ReLU()
        self.linear = nn.Linear(100*100, 4)

        if embed_dim is not None:
            self.W_out = nn.Parameter(torch.Tensor(n_heads, key_dim, embed_dim))

        self.init_parameters()

    def init_parameters(self):
        """
        这行代码的意思是，标准差（stdv）等于 1 除以 param 最后一个维度大小的平方根。
        这种标准差初始化方法是 Xavier 初始化（或者叫做 Glorot 初始化），
        用于均匀分布的权重初始化，目的是让网络在训练开始时，权重值的方差保持适当，避免梯度消失或梯度爆炸。
        """
        for param in self.parameters():
            stdv = 1. / math.sqrt(param.size(-1))
            param.data.uniform_(-stdv, stdv)

    def forward(self, q, h=None):
        """, , che_mask
        :param q: queries (batch_size, n_query, input_dim)
        :param h: data (batch_size, graph_size, input_dim)
        :param mask: mask (batch_size, n_query, graph_size) or viewable as that (i.e. can be 2 dim if n_query == 1)
        Mask should contain 1 if attention is not possible (i.e. mask is negative adjacency)
        :return:

        自己的解释：
        :param q: fusion可以在本页搜索，(batch_size, 100, 128)，对应于Fig.3中Node pair selection中Linear Propagation的输出
        :param exchange: 在本页one_attn中输入，默认为None
        :param che_mask: 检查掩码，布尔张量，torch.Size(batch_size*comb_num,)组合顺序按照如下排列：
                         1的节点与其他客户节点、1与51、1与52...、1与100、2与其他客户节点、...、51与52、51与53、...
        :param h: 未在本页one_attn中输入，默认
        :param mask: 未在本页one_attn中输入，默认
        """

        if h is None:
            h = q  # compute self-attention

        # h should be (batch_size, graph_size, input_dim)
        batch_size, graph_size, input_dim = h.size()  # batch_size, 100, 128
        gs = graph_size//2  # 50
        n_query = q.size(1)  # 100

        assert q.size(0) == batch_size  # 检查h和q中的batch_size是否相等
        assert q.size(2) == input_dim   # 检查h和q中的input_dim是否相等
        assert input_dim == self.input_dim, "Wrong embedding dimension of input"

        hflat = h.contiguous().view(-1, input_dim)  # 都是(batch_size*100, 128)
        qflat = q.contiguous().view(-1, input_dim)

        # last dimension can be different for keys and values
        shp = (self.n_heads, batch_size, graph_size, -1)  # graph_size --> 100
        shp_q = (self.n_heads, batch_size, n_query, -1)  # n_query --> 100

        # Calculate queries, (n_heads, n_query, graph_size, key/val_size)
        Q = torch.matmul(qflat, self.W_query).view(shp_q)
        # Calculate keys and values (n_heads, batch_size, graph_size(100), key/val_dim)
        K = torch.matmul(hflat, self.W_key).view(shp)
        V = torch.matmul(hflat, self.W_val).view(shp)

#                                     1                   100       100
        # Calculate compatibility (n_heads, batch_size, n_query, graph_size)
        compatibility = self.norm_factor * torch.matmul(Q, K.transpose(2, 3))

        compatibility = F.tanh(compatibility) * 10.  #
            
        # (n_heads, batch_size, 100*100)
        im = compatibility.view(self.n_heads, batch_size, -1)

        # (n_heads, batch_size, 100*100)
        im_relu = self.relu(im)
        im_4 = self.linear(im_relu)

        # 两个维数都是 (n_heads, batch_size, 4)
        im_l = F.log_softmax(im_4, dim=-1)                               # for sample
        im_s = F.softmax(im_4, dim=-1)                               # for sample

        return im_l, im_s


class Normalization(nn.Module):

    def __init__(self, embed_dim, normalization='batch'):
        super(Normalization, self).__init__()

        # input dim: (batch_size, seq_len, embed_dim)  输入假设
        # BatchNorm1d 会对每个特征通道在批次维度上进行归一化。每个样本的第一（二、三...）个节点会被放在一起算均值和方差
        # InstanceNorm1d 会对每个样本的每个特征通道单独进行归一化
        normalizer_class = {
            'batch': nn.BatchNorm1d,
            'instance': nn.InstanceNorm1d
        }.get(normalization, None)

        # affine=True，表示启用可学习的缩放（weights）和平移（bias）参数。
        self.normalizer = normalizer_class(embed_dim, affine=True)

        # Normalization by default initializes affine parameters with bias 0 and weight unif(0,1) which is too large!
        # self.init_parameters()

    def init_parameters(self):

        # self.parameters()一个包含所有可学习参数的迭代器（generator），每个元素是一个 torch.nn.Parameter 对象。
        # named_parameters()是一个包含所有可学习参数的迭代器，每个元素是一个元组（name, parameter）
        # name 是参数的名称（字符串）。 parameter 是 torch.nn.Parameter 对象。
        for name, param in self.named_parameters():
            stdv = 1. / math.sqrt(param.size(-1))
            param.data.uniform_(-stdv, stdv)

    def forward(self, input):

        # isinstance检查一个对象是否是指定类（或类型）的实例
        # assert 警告在这屁用没有，因为，self.normalizer的值是只可能是字典里的值，如果normalizer_class是None，
        # 则直接报错 'NoneType' object is not callable
        if isinstance(self.normalizer, nn.BatchNorm1d):
            # input.view(-1, input.size(-1))变为(batch_size * graph_size, embed_dim)，然后再变回去
            return self.normalizer(input.view(-1, input.size(-1))).view(*input.size())

        elif isinstance(self.normalizer, nn.InstanceNorm1d):
            # 这个也是变回来变回去，没看懂，样本正则化是这么用的吗？？？
            return self.normalizer(input.permute(0, 2, 1)).permute(0, 2, 1)

        else:
            assert self.normalizer is None, "Unknown normalizer type"
            return input


class MultiHeadAttentionLayer(nn.Sequential):  # 注意继承的是nn.sequential!所以没有forward方法
    """
    这个类对应Fig.3中Node embedding
    """
    def __init__(
            self,
            n_heads,
            embed_dim,
            feed_forward_hidden=512,
            normalization='batch',
    ):
        #  直接把层放进 super().__init__() 中，等价于直接用 nn.Sequential() 了！
        super(MultiHeadAttentionLayer, self).__init__(
            SkipConnection(
                MultiHeadAttention(
                    n_heads,
                    input_dim=embed_dim,
                    embed_dim=embed_dim
                )
            ),
            Normalization(embed_dim, normalization),
            SkipConnection(
                nn.Sequential(
                    nn.Linear(embed_dim, feed_forward_hidden),
                    nn.ReLU(),
                    nn.Linear(feed_forward_hidden, embed_dim)
                ) if feed_forward_hidden > 0 else nn.Linear(embed_dim, embed_dim)
            ),
            Normalization(embed_dim, normalization)
        )


class AttentionPooling(nn.Module):
    def __init__(self, input_dim=128, output_dim=4):
        super().__init__()
        self.attention = nn.Linear(input_dim, 1)  # 计算注意力权重
        self.fc = nn.Linear(input_dim, output_dim)  # 映射到4维
        self.softmax = nn.Softmax(dim=1)

        # 初始化 fc 层的权重
        nn.init.uniform_(self.fc.weight, -0.1, 0.1)  # 均匀初始化权重
        nn.init.zeros_(self.fc.bias)  # 初始化偏置为0

    def forward(self, x, temperature=1.0):
        """
        x: (batch_size, 100, 128)
        """
        attn_scores = self.attention(x)  # (batch_size, 100, 1)
        attn_weights = torch.softmax(attn_scores / temperature, dim=1)  # 归一化 (batch_size, 100, 1)
        pooled = (x * attn_weights).sum(dim=1)  # 加权求和 (batch_size, 128)
        output = self.fc(pooled)  # (batch_size, 4)
        return self.softmax(output / temperature)


class GraphAttentionEncoder(nn.Module):
    """
    """
    def __init__(
            self,
            n_heads,
            embed_dim,
            n_layers,
            node_dim=None,
            normalization='batch',
            feed_forward_hidden=512
    ):
        super(GraphAttentionEncoder, self).__init__()
        
        self.current_best = nn.Linear(1, embed_dim)
        
        self.rnn = nn.Linear(embed_dim, embed_dim)        
        
        self.project_graph = nn.Linear(embed_dim, embed_dim, bias=False)
        
        self.project_node = nn.Linear(embed_dim, embed_dim, bias=False)

        # 初始化权重
        nn.init.uniform_(self.project_graph.weight, -0.1, 0.1)
        nn.init.uniform_(self.project_node.weight, -0.1, 0.1)

        # * 用于将可迭代对象（如列表、元组、生成器等）解包为多个独立的元素。
        self.layers = nn.Sequential(*(
            # 这个类对应Fig.3中Node embedding
            MultiHeadAttentionLayer(n_heads, embed_dim, feed_forward_hidden, normalization)
            for _ in range(n_layers)
        ))   
        
        self.attentionpooling = AttentionPooling(input_dim=embed_dim, output_dim=4)

        # self.one_attn = MultiHeadAttention_to_attn(n_heads, input_dim=embed_dim, embed_dim=embed_dim)
        
        self.heads = n_heads

    def forward(self, x, temperature):
        """
        :param x: (batch_size, 100, 128)，在attention_model.py中self.embedder，输入的融合了位置编码信息的节点嵌入，客户节点在前，depot在后
        :param test: 在attention_model.py中self.embedder，默认为False
        """

        bs, gs, in_d = x.size()  # batch_size, 100, 128 attention_model.py中self.embedder调用

        h_em = self.layers(x)  # 输出维数(batch_size, 100, 128) 按理来说嵌入完后还是先客户节点再depot，当然这个时候数据就比较抽象了

        # 这个应该对应Fig.3中Node pair selection中的Max pooling，注意到Fig.3中是(3,1,128)的确是沿着1维度池化
        # .max会返回值和索引，[0]代表只取值，索引指的是在那个维度上剩下的索引，可以gpt一下忘了的话
        # 注意！采用.max会变维度！比如(batch_size, graph_size, embed_dim)会变成(batch_size, embed_dim)，所以下面的None用于添加新维度
        graph_embed = h_em.max(1)[0]

        # 这两个应该对应Fig.3中Node pair selection中的两个线性映射
        fixed_context = self.project_graph(graph_embed)[:, None, :]  # batchsize, 1, embed_dim
        node_feature = self.project_node(h_em)  # batchsize, gs(100), embed_dim
        
        # 相加要保持形状一致，fixed_context要扩展，到这一步继续认为客户节点在前，depot在后
        fusion = node_feature + fixed_context.expand_as(node_feature)

        # fusion:batchsize, gs(100), embed_dim
        # att_s:(batch_size, 4)
        att_s = self.attentionpooling(fusion, temperature)

        # att_s.squeeze():(batch_size, 4)
        return att_s.squeeze()


