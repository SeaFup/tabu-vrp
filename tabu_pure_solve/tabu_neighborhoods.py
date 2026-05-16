import numpy as np
from copy import deepcopy
from problem import Solution, Instance
from tabu_utils import prev_vertex, next_vertex, get_route_demand



def update_objective_function_intraswap(w: np.ndarray, old_obj: np.int64, i: int, j: int, rv: list[int]):
    new_obj = old_obj
    v = rv[i]
    u = rv[j]
    v0 = prev_vertex(rv, i)  # 返回在原始子路径中v的前一个节点id
    v1 = next_vertex(rv, i)  # 返回在原始子路径中v的后一个节点id
    u0 = prev_vertex(rv, j)  # 返回在原始子路径中u的前一个节点id
    u1 = next_vertex(rv, j)  # 返回在原始子路径中u的后一个节点id

    # 移除 (v0, v) 和 (u, u1) 的成本
    new_obj -= w[v0, v] + w[u, u1]
    # 增加 (v0, u) 和 (v, u1) 的成本
    new_obj += w[v0, u] + w[v, u1]
    # 如果要交换的两个节点不相邻，则还需要再减去v, v1，u0, u的距离
    if i + 1 != j:
        new_obj -= w[v, v1] + w[u0, u]
        new_obj += w[u, v1] + w[u0, v]

    return new_obj


def intraswap_neighborhood(s: Solution, p: Instance, accept_all: bool = False):
    # 此变换操作为对同一子路径中的节点进行交换
    for i in range(len(s.s)):  # 遍历所有子路径
        if len(s.s[i]) == 0:
            continue

        for l, v in enumerate(s.s[i]):  # l:子路径中节点索引 v:节点id
            # 下面则是每调用一次函数则让节点v之后的节点顺序与v交换,第一次调用则v之后第一个节点与v交换，第二次调用则v之后第二个节点与v交换...
            for m, u in enumerate(s.s[i][l + 1:], l + 1):  # 对于l节点之后的所有节点，l+1是起始索引
                # 创建解决方案的副本
                new_s = deepcopy(s)

                # 交换两个节点的位置
                new_s.s[i].insert(l, u)
                new_s.s[i].pop(l + 1)
                new_s.s[i].insert(m, v)
                new_s.s[i].pop(m + 1)

                # 动态更新目标函数值
                new_s.f = update_objective_function_intraswap(p.w, s.f, l, m, s.s[i])
                # yield代替return使得intraswap_neighborhood变成迭代器，每次碰到yield就返回值，并暂停，下次调用时则从上一次yield之后开始执行
                # 可以如此调用，for s, move_info in intraswap_neighborhood(s, p):
                yield new_s, [(v, i), (u, i)]  # 表示在子路径i中交换了节点v和u。


def update_objective_function_crossover(w: np.ndarray, old_obj: np.int64, i: int, j: int, rv: list[int], ru: list[int]):
    new_obj = old_obj
    v = rv[i]  # 得到路径r1左侧部分的末尾节点
    u = ru[j]  # 得到路径r2左侧部分的末尾节点
    v1 = next_vertex(rv, i)  # 得到路径r1右侧部分的开始节点
    u1 = next_vertex(ru, j)  # 得到路径r2右侧部分的开始节点
    # 移除路径r1左右部分之间的连接成本。
    new_obj -= w[v, v1]
    # 添加r1左侧部分与r2右侧部分的新连接成本
    new_obj += w[v, u1]
    # remove o custo da conexão entre as partes esquerda e direita de r2
    new_obj -= w[u, u1]
    # adiciona o custo da nova conexão com a direita de r1
    new_obj += w[u, v1]

    return new_obj


def crossover_neighborhood(s: Solution, p: Instance, accept_all: bool = False):
    # 对两个不同子路径进行交叉操作
    # 两个for循环+三个if判断找出解中长度不为零的两个不同子路径，存在重复的子路径对遍历
    for i in range(len(s.s)):
        if len(s.s[i]) == 0:
            continue

        for j in range(len(s.s)):
            if len(s.s[j]) == 0:
                continue

            if i == j:
                continue

            # l选择择索引为i的子路径中右侧部分的起始索引，m选择索引为j的子路径中右侧部分的起始索引
            for l in range(1, len(s.s[i])):
                # 获取路径 r1 右侧部分的需求
                r1_right_demand = get_route_demand(s.s[i][l:], p.d)

                for m in range(1, len(s.s[j])):
                    # 获取路径 r2 右侧部分的需求
                    r2_right_demand = get_route_demand(s.s[j][m:], p.d)

                    # 计算上面两个遍历到的右侧路径交换后r1, r2的总需求
                    new_r1_demand = s.d[i] - r1_right_demand + r2_right_demand
                    new_r2_demand = s.d[j] + r1_right_demand - r2_right_demand

                    if accept_all or (new_r1_demand <= p.c and new_r2_demand <= p.c):
                        # 创建一个解决方案的副本
                        new_s = deepcopy(s)

                        # 移除 r1 的右侧部分，并将 r2 的右侧部分放置到 r1 中
                        new_r1 = new_s.s[i][:l]
                        new_r1.extend(new_s.s[j][m:])

                        # 移除 r2 的右侧部分，并将 r1 的右侧部分放置到 r2 中
                        new_r2 = new_s.s[j][:m]
                        new_r2.extend(new_s.s[i][l:])

                        # 更新路径
                        new_s.s[i] = new_r1
                        new_s.s[j] = new_r2

                        # 更新总需求
                        new_s.d[i] = new_r1_demand
                        new_s.d[j] = new_r2_demand

                        # atualiza o valor da função objetivo dinamicamente
                        new_s.f = update_objective_function_crossover(p.w, s.f, l - 1, m - 1, s.s[i], s.s[j])
                        # + 是将两个列表拼接起来 [(第i条子路径中右侧第一个节点id, j), (第i条子路径中右侧第二个节点id, j), ...,(第j条子路径中右侧第一个节点id, i),...]
                        yield new_s, [(o, j) for o in s.s[i][l:]] + [(o, i) for o in s.s[j][m:]]


def update_objective_function_swap(w: np.ndarray, old_obj: np.int64, i: int, j: int, rv: list[int], ru: list[int]):
    new_obj = old_obj
    v = rv[i]
    u = ru[j]
    v0 = prev_vertex(rv, i)
    v1 = next_vertex(rv, i)
    u0 = prev_vertex(ru, j)
    u1 = next_vertex(ru, j)
    # remove o custo de (v0, v) e (v, v1)
    new_obj -= w[v0, v] + w[v, v1]
    # adiciona o custo de (v0, u) e (u, v1)
    new_obj += w[v0, u] + w[u, v1]
    # remove o custo de (u0, u) e (u, u1)
    new_obj -= w[u0, u] + w[u, u1]
    # adiciona o custo de (u0, v) e (v, u1)
    new_obj += w[u0, v] + w[v, u1]
    return new_obj


def swap_neighborhood(s: Solution, p: Instance, accept_all: bool = False):
    # 对不同子路径进行节点交换操作
    # 对于每一对组合 r0 和 r1, 其中 r0 的索引小于 r1 的索引。
    for i in range(len(s.s)):
        if len(s.s[i]) == 0:
            continue

        for j in range(i + 1, len(s.s)):
            if len(s.s[j]) == 0:
                continue

            # para cada item da rota pivô, ver se pode ser inserida em todas as posições de todas as outras rotas
            for l, v in enumerate(s.s[i]):
                v_demand = p.d[v]
                for m, u in enumerate(s.s[j]):
                    u_demand = p.d[u]

                    # se os itens podem ser trocados de rota sem estourar a capacidade...
                    new_i_demand = s.d[i] - v_demand + u_demand
                    new_j_demand = s.d[j] + v_demand - u_demand

                    if accept_all or (new_j_demand <= p.c and new_i_demand <= p.c):
                        # cria uma cópia da solução
                        new_s = deepcopy(s)

                        # remove o item da rota 1 e adiciona o item da rota 2
                        new_s.s[i].insert(l, u)
                        new_s.s[i].remove(v)

                        # remove o item da rota 2 e adiciona o item da rota 1
                        new_s.s[j].insert(m, v)
                        new_s.s[j].remove(u)

                        # atualiza o valor das capacidades dinamicamente
                        new_s.d[i] = new_i_demand
                        new_s.d[j] = new_j_demand

                        # atualiza o valor da função objetivo dinamicamente
                        new_s.f = update_objective_function_swap(p.w, s.f, l, m, s.s[i], s.s[j])
                        yield new_s, [(v, j), (u, i)]


def update_objective_function_shift(w: np.ndarray, old_obj: np.int64, i: int, j: int, rv: list[int], rnv: list[int]):
    new_obj = old_obj
    v = rv[i]
    v0 = prev_vertex(rv, i)
    v1 = next_vertex(rv, i)
    u0 = prev_vertex(rnv, j)
    u1 = next_vertex(rnv, j)
    new_obj -= w[v0, v] + w[v, v1]
    # caso a rota seja vazia
    if v0 != v1:
        new_obj += w[v0, v1]
    new_obj += w[u0, v] + w[v, u1]
    new_obj -= w[u0, u1]
    return new_obj


def shift_neighborhood(s: Solution, p: Instance, accept_all: bool = False):
    # 对于每一对不同的子路径组合 ( r0 ) 和 ( r1 )。
    for i in range(len(s.s)):
        if len(s.s[i]) == 0:
            continue

        if len(s.s[i]) == 1 and p.k == len(s):
            continue

        for j in range(len(s.s)):
            if len(s.s[j]) == 0:
                continue

            if i == j:
                continue

            # para cada item da rota pivô, ver se pode ser inserida em todas as posições de todas as outras rotas
            for l, v in enumerate(s.s[i]):
                v_demand = p.d[v]

                # se o item pode ser inserido na rota j sem estourar a capacidade...
                new_j_demand = s.d[j] + v_demand

                if accept_all or new_j_demand <= p.c:
                    # para cada lugar possível de inserir o ponto na rota
                    for k in range(len(s.s[j]) + 1):  # 对于s.s[j]子路径，有len(s.s[j]) + 1个位置可插入
                        # cria uma cópia da solução
                        new_s = deepcopy(s)

                        # remove o item da rota antiga
                        new_s.s[i].remove(v)

                        # cria uma nova solução com o vértice no ponto k da rota
                        new_s.s[j].insert(k, v)

                        # atualiza o valor das capacidades dinamicamente
                        new_s.d[i] -= v_demand
                        new_s.d[j] = new_j_demand

                        # atualiza o valor da função objetivo dinamicamente
                        new_s.f = update_objective_function_shift(p.w, s.f, l, k, s.s[i], new_s.s[j])
                        yield new_s, [(v, j)]
