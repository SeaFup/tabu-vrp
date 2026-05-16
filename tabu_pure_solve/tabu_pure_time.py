from tabu_pure_solve.vrpdataset_gen import get_distance_matrix
import json
import numpy as np
from clarke_wright import clarke_wright
import time
import random
import math
from tqdm import tqdm
from problem import Instance, Solution, Run
from tabu_neighborhoods import shift_neighborhood, intraswap_neighborhood, swap_neighborhood, crossover_neighborhood
import torch
from options import get_options
from problem import Parameters
import os


def get_best_neighbor(structure_list: list, s: Solution, p: Instance, run: Run, accept_all: bool = False):
    # 保存邻域中的最优解                          一开始设定为over_c or over_k，先探索较大的邻域空间，然后等到容量和车辆都满足了，再贪心搜索
    best_solution: Solution = None
    best_solution_movement = None
    best_f: float = math.inf

    # 遍历所有邻域结构
    for f in structure_list:
        for s_, movement in f(s, p, accept_all):
            s_: Solution = s_

            # 给予的路径数量惩罚
            invalid_k_bias = invalid_k_bias = run.b * sum(1 for sublist in s_.s if sublist)

            # 获取解中超出capacity子路径的超出部分总和
            invalid_capacity_bias = s_.get_overcapacity(p.c) * run.a

            # 检查是否为禁忌（即是否在禁忌列表中）。
            if any([i[1] in run.tabu_list[i[0]] for i in movement]):
                # 检查是否满足抱负准则
                if s_.f < run.best_solution.f and (best_f > s_.f + invalid_k_bias + invalid_capacity_bias):
                    best_solution = s_
                    best_solution_movement = movement
                    best_f = s_.f + invalid_k_bias + invalid_capacity_bias

            else:
                # 频率偏差 = 对所有的节点移动次数加和并乘上频率惩罚系数
                common_bias = sum([run.common_movements[i] for i, _ in movement]) * run.params.f

                # 检查它是否是目前为止邻域中的最佳解。
                if best_f > s_.f + invalid_k_bias + common_bias + invalid_capacity_bias:
                    best_solution = s_
                    best_solution_movement = movement
                    best_f = s_.f + invalid_k_bias + common_bias + invalid_capacity_bias

    return best_solution, best_solution_movement


def run_tabu(p: Instance, max_time: int, run: Run, s: Solution, sample: dict, global_average) -> Run:
    t = 0
    it = 0

    pbar = tqdm(total=max_time, desc="Searching", unit="s")

    # 准备一个批次的数据输入baseline计算嵌入和位置编码（实际上就是个样本为了迎合baseline输入）
    depot_demand = torch.tensor([0]).cuda()
    batch = {}
    batch["demand"] = torch.tensor(p.d, dtype=torch.float32).cuda()
    batch["demand"] = torch.cat([depot_demand, batch["demand"]]).unsqueeze(0)

    neighborhood_dict = {
        0: intraswap_neighborhood,
        1: crossover_neighborhood,
        2: swap_neighborhood,
        3: shift_neighborhood
    }

    over_k = len(s) > p.k
    over_c = s.get_overcapacity(p.c) > 0  # s.get_overcapacity(p.c) ->int，表示所有子路径总共超出容量的有多少

    while t <= max_time:
        t_s = time.time()  # 返回当前时间的时间戳（以秒为单位），表示从 1970年1月1日 00:00:00 UTC 到当前时间的秒数。

        # 更新禁忌长度和（Tabu Tenure）
        # 键应该对应节点id，值对应节点已做过的操作，为元组
        for k in run.tabu_list.keys():
            i = len(run.tabu_list[k]) - 1  # 获取某节点最后一个操作的索引
            while i >= 0:
                run.tabu_tenures[k][i] -= 1  # 对所有禁忌长度减1
                if run.tabu_tenures[k][i] == 0:  # 如果禁忌长度等于0，则从禁忌列表中移除该操作
                    run.tabu_list[k].pop(i)
                    run.tabu_tenures[k].pop(i)
                i -= 1

        if over_k:
            # intraswap不能减少多余的路径所以移去
            structures = [shift_neighborhood, swap_neighborhood, crossover_neighborhood]
        else:
            structures = [shift_neighborhood, intraswap_neighborhood, swap_neighborhood, crossover_neighborhood]
            # 切换为使用valid_parameters
            run.reset_values()  # 采用

        s_ = None
        while s_ is None:
            if not structures:
                raise ValueError("No valid neighbor found, structures exhausted")
            # 随机选择一个邻域结构。
            neighbor_method = random.choice(structures)
            # 移除该邻域结构，以避免再次在其中搜索。
            structures.remove(neighbor_method)
            # 找到一个新的解，该解满足禁忌条件或渴望准则。
            s_, movement = get_best_neighbor([neighbor_method], s, p, run, over_c or over_k)
        s = s_

        # 更新移动的频率和禁忌列表。
        for i in movement:
            run.common_movements[i[0]] += 1  # 被操作的节点对应频率加一
            run.tabu_list[i[0]].append(i[1])  # 将被操作的节点路径对中的路径添加到对应节点的禁忌表中
            run.tabu_tenures[i[0]].append(run.params.t)  # 启动对应节点的禁忌长度

        # 如果子路径个数超出，则直接加大run.b来增加invalid_k_bias的惩罚，若没超出，则设置为一个较小的值
        over_k = len(s) > p.k
        run.b = max(100, run.b * (1 + run.params.i)) if over_k else min(0.0001, run.b / (1 + run.params.i))

        over_c = s.get_overcapacity(p.c) > 0
        run.a = max(100, run.a * (1 + run.params.i)) if over_c else min(0.0001, run.a / (1 + run.params.i))

        # 更新全局最优解。
        if not over_c and run.best_solution.f > s.f:
            run.best_solution = s

        diff = time.time() - t_s
        t += diff

        # "Iteration %d" % it 是格式化字符串，表示当前迭代次数为 it。
        # 这行代码的作用是将进度条的描述更新为当前迭代次数，例如："Iteration 1", "Iteration 2" 等。
        pbar.set_description(f"test_sample_{sample['name']} Iteration {it}")
        # pbar.n 是当前进度条已经完成的部分（即已经累计的时间）。
        pbar.update(diff)  # 每完成一次迭代，进度条前进 1

        # 向pd.DataFrame中增加一条记录数据
        run.update_savefile(s_, t, over_c)

        it += 1

    # 将运行记录pd.DataFrame保存为csv文件
    run.save()
    global_average.append(run.best_solution.f)

    return run


def test(opts, global_average):
    """
    :param opts: 需要设置测试数据集路径data_filename，策略模型文件路径model_filename，
    :return:
    """

    max_time = 180  # 设置最大运行时间
    # 文件路径+min_k+min_k[idx]共三处地方需要修改+不同规模对应不同参数也要修改+时间+保存路径是否清空
    data_filename = r"D:\PycharmProjects\TABU\data\vrp_10_30_35.json"
    # 每个样本最小车辆数
    min_k_10_30_35 = [4, 4, 4, 5, 5, 4, 5, 4, 5, 5]
    min_k_10_50_100 = [9, 8, 9, 8, 7, 8, 8, 9, 8, 8]
    min_k_10_60_100 = [9, 9, 9, 9, 10, 10, 10, 10, 10, 9]
    min_k_10_70_100 = [11, 11, 10, 11, 10, 9, 10, 11, 11, 10]

    # 读取测试数据集
    with open(data_filename, 'r') as f:  # 项目已有的json文件中客户点数量50，样本数量200
        DT = json.load(f)  # json文件中是什么，DT就是什么


    print(f"🚀 正在加载{data_filename}文件中的数据集...")
    for idx, instance in enumerate(DT):
        print(f"🚀 正在运行第{idx+1}个实例...")
        current_instance = Instance()
        current_instance.name = f"{idx}"
        current_instance.w = get_distance_matrix(instance)
        current_instance.d = [i["demand"] for i in instance["customers"]]
        current_instance.d.insert(0, 0)
        current_instance.d = np.array(current_instance.d)
        current_instance.c = instance["capacity"]
        current_instance.depot_idx = 0
        current_instance.n = len(current_instance.d)
        solution = clarke_wright(current_instance)

        # 强行设置k为0，防止后面算子运行时需要用到k
        current_instance.k = min_k_10_30_35[idx]

        sample = {}
        sample["name"] = f"{idx}"
        sample["route"] = solution.s
        sample["customer_coordinates"] = [i["position"] for i in instance["customers"]]
        sample["demand"] = [i["demand"] for i in instance["customers"]]
        sample["depot_coordinate"] = instance["depot"]
        sample["distance_matrix"] = get_distance_matrix(instance)
        sample["capacity"] = instance["capacity"]

        # 初始化run，在这里valid_parameters还是invalid已经没用了，都初始化为一个值
        valid_parameters = Parameters(current_instance.n, 3, 0.1, 0.9)
        invalid_parameters = Parameters(current_instance.n, 3, 0.001, 0.9)
        run = Run(s=solution, n=current_instance.n, valid_parameters=valid_parameters, invalid_parameters=invalid_parameters, seed=opts.seed)
        if not os.path.exists(opts.results_folder):
            os.makedirs(opts.results_folder)
        run.begin_savefile(opts.results_folder, f"{idx}")

        # 启动
        run_tabu(current_instance, max_time, run, solution, sample, global_average)

    print(f"🚀 全局平均值为{np.mean(np.array(global_average))}")


if __name__ == '__main__':
    opts = get_options()
    global_average = []
    test(opts, global_average)
