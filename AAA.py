from attention_model import AttentionModel
import torch

# 初始化模型
model = AttentionModel(
    embedding_dim=128,
    hidden_dim=128,
    n_encode_layers=3,
    tanh_clipping=10.,
    normalization='batch',
    n_heads=1,
    fix_norm_factor=False
).cuda()

# 生成随机输入
input_info = torch.randn(10, 100, 7).cuda()  # batch_size=10, graph_size=100, node_dim=7
pos_enc = torch.randn(10, 100, 128).cuda()   # batch_size=10, graph_size=100, embedding_dim=128

# 获取输出
output = model(input_info, pos_enc, 100)
print(output)  # 检查输出是否接近 [0.25, 0.25, 0.25, 0.25]