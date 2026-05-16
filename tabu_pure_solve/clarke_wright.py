from copy import deepcopy
from tabu_utils import get_route_demand
from tabu_pure_solve.problem import Solution, Instance


def clarke_wright(p: Instance) -> Solution:
    # 需求点即客户节点
    demand_points = [i for i in range(p.n) if i != p.depot_idx]  # 从1开始
    # 初始化时，将每个客户分配到单独的一条路线中。
    routes = [[i] for i in demand_points]

    # 节约值的意义在于衡量将两个节点合并到同一条路径中可以节省的成本，列表元素为(节约值，[i,j])
    savings = [(p.w[p.depot_idx, i] + p.w[p.depot_idx, j] - p.w[i, j], [i, j]) for i in demand_points for j in demand_points[i + 1:]]
    savings = sorted(savings, key=lambda x: x[0], reverse=True)  # 降序排序

    def fits(r1: list[int], r2: list[int]) -> bool:
        return get_route_demand(r1, p.d) + get_route_demand(r2, p.d) <= p.c

    def get_route(vertex: int) -> list[int]:
        r = routes[vertex]
        while isinstance(r, int):
            r = routes[r]
        return r

    def merge_routes(r1: list, r2: list):
        r1.extend(deepcopy(r2))
        for l in r2:
            routes[l - 1] = routes.index(r1)

    # 对于每条边，检查是否可连接并合并路径
    for k in savings:
        i, j = k[1]
        r1 = get_route(i - 1)
        r2 = get_route(j - 1)

        # 如果已经属于同一条路线
        if r1 == r2:
            continue

        # 如果两者都是外部点且路径有容量，则连接它们
        if fits(r1, r2):
            if i == r1[0] and j == r2[-1]:
                merge_routes(r2, r1)
            elif i == r1[-1] and j == r2[0]:
                merge_routes(r1, r2)
            elif i == r1[-1] and j == r2[-1]:
                r2.reverse()
                merge_routes(r1, r2)
            elif i == r1[0] and j == r2[0]:
                r1.reverse()
                merge_routes(r1, r2)
            
    return Solution([i for i in routes if isinstance(i, list)], p.d, p.w)
