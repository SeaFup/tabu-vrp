import vrplib
import numpy as np
import pandas as pd
from math import log10
from tabu_pure_solve.tabu_utils import get_route_demand, objective_function
import os


class Solution:
    def __init__(self,  s: list[list[int]], d: np.ndarray, w: np.ndarray, f: int = None):
        self.s: list[list[int]] = s
        self.d: list[int] = [get_route_demand(r, d) for r in s]
        self.f: int = f if f else objective_function(s, w)

    def get_overcapacity(self, max_c: int):
        return sum([max(0, i - max_c) for i in self.d])

    def __str__(self):
        return str(self.s)

    def __len__(self):
        return ([len(i) > 0 for i in self.s]).count(True)

    def min(self):
        return min([len(i) for i in self.s])


class Instance:
    def __init__(self):
        self.name: str        # 实例名称
        self.w: np.ndarray    # 距离矩阵 (节点间距离)
        self.d: np.ndarray    # 客户需求数组
        self.c: int           # 车辆容量限制
        self.depot_idx: int   # 仓库节点索引
        self.n: int           # 总节点数 (包含仓库)
        self.k: int           # 已知的最少车辆数
        self.solution: dict   # 此实例的最佳解 (vrplib数据中是包含的)


class Parameters:
    # 动态计算禁忌搜索参数，其中禁忌期限与问题规模对数相关，体现自适应特性。
    def __init__(self, n: int, tabu_tenure_multiplier: float, frequency_multiplier: float, invalid_multiplier: float):
        self.tabu_tenure = tabu_tenure_multiplier  # 禁忌长度
        self.t: int = round(tabu_tenure_multiplier * log10(n))   # 禁忌长度与问题规模对数相关
        self.f: float = frequency_multiplier  # 频率惩罚系数
        self.i: float = invalid_multiplier  # 无效解惩罚系数


class Run:
    def __init__(self, s: Solution, n: int, valid_parameters: Parameters, invalid_parameters: Parameters, seed: int = None):
        self.common_movements: dict[int, int] = {i: 0 for i in range(n)}  # 记录节点移动频率
        self.tabu_list = {i: [] for i in range(n)}   # 这个与下面应该对应禁忌解和禁忌长度
        self.tabu_tenures = {i: [] for i in range(n)}

        self.params = invalid_parameters  # 这是干什么的？
        self.valid_parameters = valid_parameters
        self.invalid_parameters = invalid_parameters
        self.invalid_mode = True

        self.a = 1
        self.b = 1

        self.best_solution: Solution = s  # 全局最优解
        self.savefile_suffix = (
            f"t_{valid_parameters.tabu_tenure}_f_{valid_parameters.f}_o_{valid_parameters.i}_s_{seed}.csv"
        )   # 保存文件名的后缀
        self.savefile = pd.DataFrame({"local": [s.f], "global": [s.f], "time": [0.0], "solution": [s.s]})
        self.seed: int = seed
        self.save_path = None

    # file_save_path:应该对应results文件夹路径，instance_name:A-n32-k5
    # self.save_path:D:\PycharmProjects\cvrp-tabu-search-master\results\A-n32-k5__t_3_f_0.01_o_0.1_t_3_f_0.001_o_0.5_s_1.csv
    def begin_savefile(self, file_save_path: str, instance_name: str):
        # 确保结果目录存在
        if not os.path.exists(file_save_path):
            os.makedirs(file_save_path, exist_ok=True)

        self.save_path = f"{file_save_path}/{instance_name}__{self.savefile_suffix}"

    def update_savefile(self, s: Solution, time: float, over_c: bool):
        self.savefile = pd.concat(               # 当前距离成本      全局最优解
            [self.savefile, pd.DataFrame({"local": [s.f], "global": [self.best_solution.f], "time": [time], "solution": [s.s], "over_c": [over_c]})], ignore_index=True
        )

    def save(self):
        # 确保保存路径的父目录存在
        os.makedirs(os.path.dirname(self.save_path), exist_ok=True)
        self.savefile.to_csv(self.save_path)

    # 如果invalid_mode为True，则将valid_parameters赋值给params（那一开始invalid_parameters赋给它干嘛），并将invalid_mode设置为False
    def reset_values(self):
        if self.invalid_mode:
            self.params = self.valid_parameters
            self.invalid_mode = False


def get_instance(path: str) -> Instance:
    # 是一个包含所有解析数据的字典，同时会根据权重计算方式，将坐标信息转化为节点之间的运输权值（成本）--> 'edge_weight'
    instance = vrplib.read_instance(f"{path}.vrp")

    p = Instance()
    p.name = instance["name"]  # 'name': 'A-n32-k5'
    p.w = np.round(instance["edge_weight"])  # array([[0.,...],[34.92849839,0.,...],[77.87810989,60.30754513,0.,...],...])
    p.d = instance["demand"]  # 'demand': array([ 0, 19, 21,  6, 19,  7, 12, 16,  6, 16,  8, 14, 21, 16,  3, 22,...])32个
    p.c = instance["capacity"]  # 'capacity': 100
    p.depot_idx = instance["depot"]  # 'depot': array([0])
    p.n = instance["dimension"]  # 'dimension': 32
    p.k = int(p.name.split("k")[-1])  # 5

    # {'routes': [[21, 31, 19, 17, 13, 7, 26], [12, 1, 16, 30], [27, 24], [29, 18, 8, 9.csv, 22, 15, 10, 25, 5, 20], [14, 28, 11, 4, 23, 3, 2, 6]], 'cost': 784}
    p.solution = vrplib.read_solution(f"{path}.sol")

    return p
