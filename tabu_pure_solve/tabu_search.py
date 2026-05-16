import time
import random
import math
from tqdm import tqdm
from tabu_pure_solve.problem import Instance, Solution, Run
from tabu_neighborhoods import shift_neighborhood, intraswap_neighborhood, swap_neighborhood, crossover_neighborhood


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
            invalid_k_bias = run.b * len(s)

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


def run_tabu(p: Instance, max_time: int, run: Run, s: Solution, invalid: bool = False) -> Run:
    t = 0
    it = 1
    pbar = tqdm(total=max_time)

    over_k = len(s) > p.k
    over_c = s.get_overcapacity(p.c) > 0  # s.get_overcapacity(p.c) ->int，表示所有子路径总共超出容量的有多少

    while t < max_time:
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

        # 收集邻域结构的类型
        if over_k:
            # intraswap不能减少多余的路径所以移去
            structures = [shift_neighborhood, swap_neighborhood, crossover_neighborhood]
        else:
            structures = [shift_neighborhood, intraswap_neighborhood, swap_neighborhood, crossover_neighborhood]
            # 切换为使用valid_parameters
            run.reset_values()

        s_ = None
        while s_ is None:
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
        if not over_k and not over_c and run.best_solution.f > s.f:
            run.best_solution = s

        diff = time.time() - t_s
        t += diff

        # "Iteration %d" % it 是格式化字符串，表示当前迭代次数为 it。
        # 这行代码的作用是将进度条的描述更新为当前迭代次数，例如："Iteration 1", "Iteration 2" 等。
        pbar.set_description("Iteration %d" % it)
        # pbar.n 是当前进度条已经完成的部分（即已经累计的时间）。
        pbar.update(diff if diff + pbar.n < max_time else max_time - pbar.n)

        # 向pd.DataFrame中增加一条记录数据
        run.update_savefile(s_, t, over_k, over_c)

        if invalid and not over_k:
            break

        it += 1

    # 将运行记录pd.DataFrame保存为csv文件
    run.save()

    return run
