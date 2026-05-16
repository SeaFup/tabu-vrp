import random
import time
from tqdm import tqdm
from attention_model import AttentionModel
import torch
from baselines import CriticBaseline
from critic_network import CriticNetwork
from options import get_options
from problem_vrp import VRPDataset
from torch.utils.data import DataLoader
from neighborhoods import node_swap_full_search, node_reverse_full_search, or_opt_full_search, route_crossover
import pandas as pd
import os
from neighborhoods import compute_cost


def tensor_to_nested_list(global_routes):
    """
    将形状为 (batch_size, 100) 的张量转换为嵌套列表。
    每个子列表包含两个 0 之间的非零元素。
    如果 batch_size=1，则返回二维嵌套列表。

    :param global_routes: torch.Tensor, 形状为 (batch_size, 100)
    :return: list[list[list[int]]] 或 list[list[int]], 嵌套列表表示分割后的路径
    """
    batch_size, n = global_routes.shape
    nested_list = []

    for i in range(batch_size):  # 遍历每个样本
        route = global_routes[i].tolist()  # 将当前样本转换为 Python 列表
        sub_routes = []
        start = None

        for j in range(n):  # 遍历路径中的每个元素
            if route[j] == 0:  # 遇到 0
                if start is not None and j > start:  # 如果有有效的起始点
                    sub_routes.append([x for x in route[start:j] if x != 0])  # 提取非零元素
                start = j + 1  # 更新起始点

        # 处理最后一个子路径（如果路径末尾不是 0）
        if start is not None and start < n:
            sub_routes.append([x for x in route[start:] if x != 0])

        nested_list.append(sub_routes)

    # 如果 batch_size=1，返回二维嵌套列表
    return nested_list[0] if batch_size == 1 else nested_list


# file_save_path:应该对应results文件夹路径，instance_name:A-n32-k5
# self.save_path:D:\PycharmProjects\cvrp-tabu-search-master\results\A-n32-k5__t_3_f_0.01_o_0.1_t_3_f_0.001_o_0.5_s_1.csv
def begin_savefile(file_save_path: str, instance_name: str):
    # 确保结果目录存在
    if not os.path.exists(file_save_path):
        os.makedirs(file_save_path, exist_ok=True)
    return f"{file_save_path}/{instance_name}.csv"


def update_savefile(savefile, iteration, current_costs, global_costs, global_routes, time: float):
    savefile = pd.concat(               # 当前距离成本      全局最优解
        [savefile, pd.DataFrame({"local": [current_costs], "global": [global_costs], "time": [time], "solution": [global_routes]})], ignore_index=True
    )
    return savefile

def save(save_path, savefile):
    # 确保保存路径的父目录存在
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    savefile.to_csv(save_path)


def test(opts):
    """
    :param opts: 需要设置测试数据集路径data_filename，策略模型文件路径model_filename，
    :return:
    """
    max_time = opts.max_time if opts.max_time is not None else 300  # 设置最大运行时间
    random.seed(42)
    # 读取测试数据集
    if opts.data_filename is None:
        raise ValueError('filename is not specified')
    else:
        # 加载数据集
        test_dataset = VRPDataset(f"{opts.data_filename}")
        # 在这里使用DataLoader才实现了分批次,10个批次
        test_dataloader = DataLoader(test_dataset, batch_size=1, num_workers=0)

    # 加载策略模型
    if not opts.random_test:
        policy = AttentionModel(embedding_dim=128, hidden_dim=512).cuda()
        checkpoint = torch.load(opts.model_filename)
        model_state_dict = checkpoint['model']
        policy.load_state_dict(model_state_dict)
        # 加载critic模型
        baseline = CriticBaseline(
            CriticNetwork(
                input_dim=7,
                embedding_dim=opts.embedding_dim,
                hidden_dim=opts.hidden_dim,
                n_layers=opts.n_encode_layers).cuda())
        critic_state_dict = checkpoint['baseline']
        baseline.load_state_dict(critic_state_dict)

    print(f"🚀 正在加载{opts.data_filename}文件中的数据集...")
    for idx, batch in enumerate(test_dataloader):
        print(f"🚀 正在计算第{idx+1}个样本")
        t = 0
        batch_size, n = batch['route'].size()
        demand = batch['demand'].clone()
        current_routes = batch['route'].clone()  # batch_size, 100
        loc = batch['loc'].clone()
        current_costs = batch['costs'].clone()
        global_routes = batch['route'].clone()
        global_costs = batch['costs'].clone()

        tabu_tenure = opts.tabu_tenure
        # 转换成嵌套列表以便于记录
        solution = tensor_to_nested_list(current_routes)
        # 记录多久没有改进当前解
        no_progress = 0
        # 记录多久没有改进全局最优解
        no_progress_global = 0
        # 迭代次数
        iteration = 0
        if opts.random_test:
            save_path = begin_savefile(opts.results_tabu_folder, f"{idx}")
        else:
            save_path = begin_savefile(opts.results_folder, f"{idx}")
        save_file = pd.DataFrame(columns=["local", "global", "time", "solution"])
        save_file = update_savefile(save_file, iteration, float(current_costs), float(global_costs), solution, t)
        t_s = time.time()

        tabu_routes = torch.zeros([1, 100, n])
        residual_tenure = torch.zeros([1, 100])

        # 在 while 循环前初始化 tqdm 进度条
        # 如果需要时间限制需要更改：
        # with tqdm(total=max_time, desc="Searching", unit="s") as pbar:
        #   while iteration <= max_time:
        # 如果需要迭代次数限制需要更改：
        # with tqdm(total=10000, desc="Searching", unit="iter") as pbar:
        #   while iteration <= 10000:
        with tqdm(total=10000, desc="Searching", unit="iter") as pbar:
            while iteration <= 10000:
                pbar.set_postfix(
                    {"Current Cost": float(current_costs), "Global Cost": float(global_costs)})  # 显示当前成本和全局成本
                start_time = time.time()

                if not opts.random_test:
                    input_info, pos_enc = baseline.eval(current_routes, demand, loc)  # value

                    # 选出动作(batch_size,4)
                    neighborhood_softmax = policy(input_info, pos_enc, temperature=1).squeeze()

                    # 1. 为每个样本选择算子
                    # torch.Size(batch_size,)
                    if opts.argmax:
                        action = neighborhood_softmax.argmax()
                    else:
                        action = neighborhood_softmax.multinomial(1)
                else:
                    # 定义每个动作的权重
                    action_weights = [0.25, 0.25, 0.25, 0.25]  # 对应动作 0, 1, 2, 3
                    # 使用 random.choices 根据权重随机选择动作
                    action = random.choices([0, 1, 2, 3], weights=action_weights, k=1)[0]

                if action == 0:
                    routes, costs, tabu_routes, residual_tenure = node_swap_full_search(current_routes, demand, loc,
                                                          capacity=opts.test_capacity, tabu_routes=tabu_routes, residual_tenure=residual_tenure, tabu_tenure=tabu_tenure)
                elif action == 1:
                    routes, costs, tabu_routes, residual_tenure  = node_reverse_full_search(current_routes, demand, loc,
                                                             capacity=opts.test_capacity, tabu_routes=tabu_routes, residual_tenure=residual_tenure, tabu_tenure=tabu_tenure)
                elif action == 2:
                    routes, costs, tabu_routes, residual_tenure  = or_opt_full_search(current_routes, demand, loc, capacity=opts.test_capacity,
                                                       tabu_routes=tabu_routes, residual_tenure=residual_tenure, tabu_tenure=tabu_tenure)
                elif action == 3:
                    routes, costs, tabu_routes, residual_tenure  = route_crossover(current_routes, demand, loc, capacity=opts.test_capacity,
                                                    tabu_routes=tabu_routes, residual_tenure=residual_tenure, tabu_tenure=tabu_tenure)
                else:  # 默认情况，避免未赋值
                    routes, costs = current_routes, current_costs

                if costs.squeeze() > current_costs.squeeze():
                    no_progress += 1
                if costs.squeeze() <= current_costs.squeeze():
                    no_progress = 0
                if costs.squeeze() > global_costs:
                    no_progress_global += 1
                if costs.squeeze() <= global_costs:
                    no_progress_global = 0
                if no_progress >= 350:
                    # 1. 找到禁忌表中不全为 0 的路径
                    non_zero_mask = (tabu_routes != 0).any(dim=-1)  # 形状 [batch_size, num_tabu]
                    non_zero_tabu_routes = tabu_routes[non_zero_mask].unsqueeze(0)  # 形状 [batch_size, num_non_zero, n]

                    # 2. 计算这些路径的成本
                    tabu_costs = compute_cost(loc, non_zero_tabu_routes).squeeze()  # 形状 [num_non_zero]

                    # 3. 找到成本最小的路径
                    min_tabu_cost_idx = torch.argmin(tabu_costs)  # 最小成本的索引
                    min_tabu_route = non_zero_tabu_routes.squeeze(0)[min_tabu_cost_idx]  # 最小成本的路径
                    min_tabu_cost = tabu_costs[min_tabu_cost_idx]  # 最小成本

                    # 4. 与当前最优路径的成本进行比较
                    if min_tabu_cost < costs.squeeze():  # 如果禁忌表中的路径成本更低
                        routes = min_tabu_route.unsqueeze(0)  # 更新最优路径
                        costs = min_tabu_cost.unsqueeze(0)
                if no_progress_global >= 700:
                    routes = global_routes
                    costs =global_costs

                current_routes = routes
                current_costs = costs
                if iteration % 100 == 0:
                    print(current_routes)
                    if not opts.random_test:
                        print(neighborhood_softmax)
                if current_costs < global_costs:
                    global_routes = current_routes
                    global_costs = current_costs
                    solution = tensor_to_nested_list(global_routes)

                iteration += 1
                save_file = update_savefile(save_file, iteration,float(current_costs), float(global_costs), solution, time.time() - t_s)
                # pbar.update(time.time() - start_time)
                t += time.time() - start_time
                pbar.update(1)  # 每完成一次迭代，进度条前进 1

        save(save_path, save_file)

if __name__ == '__main__':
    opts = get_options()
    test(opts)



