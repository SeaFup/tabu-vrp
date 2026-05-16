import torch

"""
# 输入张量
tensor = torch.tensor([ 0.,  4., 47., 37., 46., 0, 26, 11., 42., 40., 24.,  0., 13., 38.,
         7., 34., 12.,  0., 16., 20., 29.,  8., 14.,  0., 21., 48., 28., 10.,
        50., 15.,  0., 32.,  2., 17., 49., 35.,  9.csv.,  5.,  0., 36., 31., 33.,
        27.,  0., 39., 23., 45., 0., 1.,  6.,  18.,  22, 44., 30., 25., 19.,
         3., 43., 41.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,
         0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,
         0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,
         0.,  0.])

length = len(tensor)
a = torch.tensor(2)
print(a)

# 转换为列表
tensor_list = tensor.tolist()

# 初始化一个空的子路径列表
paths = []

# 用来记录每个子路径的临时列表
current_path = []

# 遍历张量中的每个元素
for value in tensor_list:
    if value == 0:  # 如果遇到零
        if current_path:  # 如果当前路径非空
            paths.append(current_path)  # 将当前路径加入到子路径列表
            current_path = []  # 重置当前路径
    else:
        current_path.append(value)  # 否则将节点加入当前路径

# 处理最后一个子路径（如果有）
if current_path:
    paths.append(current_path)

# 打印结果
print(paths)
print(length)
print(tensor[5].clone())
print(tensor[a])
"""
from tqdm import tqdm
import time

a = (4.333, 2.333)
print(round(a, 2))
