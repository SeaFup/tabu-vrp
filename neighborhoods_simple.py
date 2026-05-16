import torch
from itertools import combinations


def check_capacity(route, demand, capacity):
    """
    支持多批次的容量检查函数
    :param route: torch.Size([batch_size, num_comb, total_nodes]) 或 torch.Size([num_comb, total_nodes])
    :param demand: torch.Size([batch_size, num_customers+1]) 或 torch.Size([num_customers+1])
    :param capacity: 标量或torch.Size([batch_size])各批次的容量
    :return: feasible: torch.Size([batch_size, num_comb]) 或 torch.Size([num_comb])
    """

    # 处理单批次输入情况(添加虚拟批次维度)
    if route.dim() == 2:
        route = route.unsqueeze(0)
        demand = demand.unsqueeze(0)
        capacity = torch.tensor([capacity], device=route.device)

    batch_size, num_comb, total_nodes = route.size()
    demand_comb = demand.unsqueeze(1).expand(-1, num_comb, -1)

    # 获取各位置的需求,得到需求路径
    # torch.Size([batch_size, num_comb, total_nodes])
    demand_expanded = demand_comb.gather(2, route)

    # torch.Size([batch_size, num_comb, total_nodes])，仓库节点为1，客户节点为0
    depot_mask = (route == 0).int()

    # 计算每个位置的组号(两个仓库节点之间的区域属于同一组)
    depot_mask_cumsum = depot_mask.cumsum(dim=2)

    # 计算每个组的需求总和
    # 首先创建一个掩码，排除仓库节点本身的需求(因为仓库需求为0)
    # torch.Size([batch_size, num_comb, total_nodes])，仓库节点为0，客户节点为1
    group_mask = (depot_mask == 0).float()

    # 为每个组创建唯一标识符 (batch_idx * max_groups + group_id)
    # max_groups表示路径中最大组号加 1
    max_groups = depot_mask_cumsum.max().item()
    # 客户节点保留组号(即如0,1,1,1,0,2,2,0,...)，仓库节点为0
    # group_ids: torch.Size([batch_size, num_comb, total_nodes])
    group_ids = depot_mask_cumsum * group_mask.long()

    # 使用scatter_add计算每个组的总需求
    # 首先创建一个张量来存储每个组合变换中每组(子路径)的总需求(这里的+1应该可以省略吧)
    group_sums = torch.zeros(batch_size, num_comb, max_groups + 1, device=route.device)

    # 展开batch和组号为一维索引
    # 展开batch和组号索引
    batch_idx = torch.arange(batch_size, device=route.device)[:, None, None]
    comb_idx = torch.arange(num_comb, device=route.device)[None, :, None]

    # 使用scatter_add计算各组需求总和
    # 若group_ids = torch.tensor([
    #         [0, 1, 1, 0, 2, 0],
    #         [0, 1, 1, 0, 2, 0],
    #         [0, 1, 1, 0, 2, 0]
    #     ])
    #  demand_expanded = torch.tensor([
    #         [0, 10, 20, 0, 30, 0],
    #         [0, 60, 70, 0, 80, 0],
    #         [0, 110, 120, 0, 130, 0]
    #     ])
    #  group_sums = torch.tensor([
    #         [0., 30., 30., 0.],
    #         [0., 140., 80., 0.],
    #         [0., 230., 130., 0.]
    #     ])
    # torch.Size([batch_size, num_comb, max_groups + 1])
    group_sums.scatter_add_(2,
                            group_ids,
                            (demand_expanded * group_mask))

    # 找出每个batch中最大的组需求(排除仓库节点本身的组0)
    # torch.Size([batch_size, num_comb])
    max_demands = group_sums[:, :, 1:].max(dim=2)[0]  # [1:]排除组0

    # 判断是否超出容量(支持不同批次不同容量)
    if isinstance(capacity, torch.Tensor):
        capacity = capacity.view(-1, 1)
    feasible = (max_demands <= capacity)

    return feasible


def compute_cost(loc, route):
    """
    支持多批次的距离计算函数
    :param loc: torch.Size([batch_size, total_nodes, 2]) 或 torch.Size([total_nodes, 2])
    :param route: torch.Size([batch_size, num_comb, n) 或 torch.Size([num_comb, n])
    :return: cost: torch.Size([batch_size, num_comb]) 或 torch.Size([num_comb])
    """
    # 处理单批次输入情况
    if loc.dim() == 2:
        loc = loc.unsqueeze(0)
    if route.dim() == 2:
        route = route.unsqueeze(0)

    batch_size, num_comb, n = route.size()
    indices = route.unsqueeze(-1).expand(-1, -1, -1, 2)
    loc_expanded = loc.unsqueeze(1).expand(-1, num_comb, -1, -1)
    # 收集了每种组合的坐标路径
    # torch.Size([batch_size, num_comb, n, 2])
    coords = torch.gather(loc_expanded, 2, indices)
    # 将坐标路径进行向左滚动一个位置(-1是这个意思)，使得原来位置上节点的坐标变成下一个节点的坐标
    # torch.Size([batch_size, num_comb, n, 2])
    shifted = coords.roll(-1, dims=2)
    # torch.Size([batch_size, num_comb, n]),
    dist = torch.norm((coords - shifted).float(), p=2, dim=-1)
    # 计算出每种组合的总距离
    # torch.Size([batch_size, num_comb])
    cost = torch.sum(dist, dim=2)
    return cost


def tensor_to_tuple_key(tensor):
    return tuple(tensor.tolist())


def update_tabu_table(tabu_routes, residual_tenure, best_routes, tabu_tenure):
    """
    更新禁忌表：添加新解、更新剩余期限、移除过期解
    Args:
        tabu_routes: torch.Tensor, 形状 [batch_size, num_tabu, n], 当前禁忌表
        residual_tenure: torch.Tensor, 形状 [batch_size, num_tabu], 剩余禁忌期限
        best_routes: torch.Tensor, 形状 [batch_size, n], 要加入禁忌表的新解
        tabu_tenure: int, 新解的初始禁忌期限
    Returns:
        new_tabu_routes: 更新后的禁忌表
        new_residual_tenure: 更新后的剩余期限
    """
    batch_size, num_tabu, n = tabu_routes.shape

    # 1. 对当前禁忌表的剩余期限减1，并标记过期解
    new_residual_tenure = residual_tenure - 1
    expired_mask = (new_residual_tenure <= 0)  # 形状 [batch_size, num_tabu]

    # 2. 移除过期解（用全零填充，后续会被新解覆盖）
    # 将过期解的位置置为无效值（如全0）
    tabu_routes[expired_mask] = 0
    new_residual_tenure[expired_mask] = 0

    # 3. 找到每个批次第一个可用的禁忌表位置（剩余期限为0的位置）
    # 若所有位置都未过期，则覆盖剩余期限最小的解
    # torch.Size([batch_size, num_tabu])布尔张量
    available_slots = (new_residual_tenure == 0)  # 形状 [batch_size, num_tabu]

    # 对每个批次，选择第一个可用位置（若无可用的，选剩余期限最小的位置）
    # 如果某个批次的所有位置都没有剩余禁忌期限为0（即 available_slots=False），
    # 则 torch.where 的结果与 new_residual_tenure 相同。
    # 此时，torch.min 会选择 new_residual_tenure 中剩余禁忌期限最小的位置。
    # 但其实不会出现这种情况，我只要把禁忌列表长度大于禁忌期限就可以了
    _, slot_indices = torch.min(
        torch.where(available_slots,
                    torch.zeros_like(new_residual_tenure),
                    new_residual_tenure),
        dim=1
    )  # 形状 [batch_size]

    # 4. 将新解添加到禁忌表
    # 创建索引张量用于scatter操作
    batch_indices = torch.arange(batch_size, device=tabu_routes.device)
    tabu_routes = tabu_routes.long()
    best_routes = best_routes.long()
    tabu_routes[batch_indices, slot_indices] = best_routes
    new_residual_tenure[batch_indices, slot_indices] = tabu_tenure

    return tabu_routes, new_residual_tenure


def generate_is_tabu(routes, tabu_routes):
    """
    生成表示路径是否禁忌的布尔张量。
    Args:
        routes: torch.Tensor, 形状 [batch_size, num_comb, n]
        tabu_routes: torch.Tensor, 形状 [batch_size, num_tabu, n]
    Returns:
        is_tabu: torch.Tensor, 形状 [batch_size, num_comb], True表示禁忌
    """
    # 添加维度以便广播比较 [batch_size, num_comb, 1, total_nodes]
    routes_expanded = routes.unsqueeze(2)

    # 添加维度以便广播比较 [batch_size, 1, num_tabu, total_nodes]
    tabu_expanded = tabu_routes.unsqueeze(1)

    # 逐元素比较路径是否匹配 [batch_size, num_comb, num_tabu, total_nodes]
    match_matrix = (routes_expanded == tabu_expanded).bool()
    # 检查是否所有节点都匹配 [batch_size, num_comb, num_tabu]
    full_match = torch.all(match_matrix, dim=-1)

    # 检查是否存在任意禁忌路径匹配 [batch_size, num_comb]
    is_tabu = torch.any(full_match, dim=2)

    return is_tabu.squeeze(1)


def node_swap_full_search(route, demand, loc, capacity=100.0, tabu_routes=None, residual_tenure=None, tabu_tenure=None, sample_size=500):
    """
    :param batch:
    :param capacity:
    :param tabu_routes: torch.Size([batch_size, num_tabu, n]),
                        禁忌表的长度num_tabu是固定的，如果每轮只添加一个禁忌解，那么其长度永远也不会超过禁忌期限
                        禁忌表一开始可以随便生成一个全0的禁忌表张量
    :param residual_tenure: torch.Size([batch_size, num_tabu])
    :param tabu_nure:
    :return:
    """

    batch_size, n = route.shape
    swapped_ids = []

    for b in range(batch_size):
        r = route[b]  # [100]
        nonzero_indices = (r != 0).nonzero(as_tuple=True)[0]
        start = 1
        # end为最后一个客户点的索引
        end = nonzero_indices[-1].item()
        # end+1是最后一个客户节点的后一个仓库节点索引，为了使得仓库节点也能进行交换，变为end+2
        # torch.arange(1, 5) = torch.tensor([1, 2, 3, 4])，不包含end + 1
        indices = torch.arange(start, end+2)
        # 每个交换对是一个长度为 2 的元组，对于 indices = torch.tensor([1, 2, 3, 4])
        # pairs = torch.tensor([[1, 2], [1, 3], [1, 4], [2, 3], [2, 4], [3, 4]])
        pairs = torch.combinations(indices, r=2)

        # 1. 生成随机索引
        num_pairs = pairs.size(0)  # pairs 的总数
        if num_pairs > sample_size:
            # 如果 pairs 的总数大于 sample_size，随机抽取 sample_size 个
            sampled_indices = torch.randperm(num_pairs)[:sample_size-1]
        else:
            # 如果 pairs 的总数小于等于 sample_size，直接使用所有 pairs
            sampled_indices = torch.arange(num_pairs)

        # 2. 从 pairs 中抽取对应的交换对
        pairs = pairs[sampled_indices]

        # pairs 中元素的总数，如果 pairs.numel() == 0，说明没有有效的交换对。
        if pairs.numel() == 0:
            continue

        # repeated: (pairs.size(0), n),在第一个维度重复pairs.size(0)次,在第二个维度重复1次
        repeated = r.unsqueeze(0).repeat(pairs.size(0), 1)
        # 对于 pairs = torch.tensor([[1, 2], [1, 3], [1, 4], [2, 3], [2, 4], [3, 4]])
        # i = torch.tensor([1, 1, 1, 2, 2, 3]) 要交换的第一个节点的索引
        # j = torch.tensor([2, 3, 4, 3, 4, 4]) 要交换的第二个节点的索引
        i, j = pairs[:, 0], pairs[:, 1]
        swapped = repeated.clone()
        # 组合变换后的路径,swapped形状为 torch.Size([pairs.size(0), 100])
        swapped[torch.arange(pairs.size(0)), i] = repeated[torch.arange(pairs.size(0)), j]
        swapped[torch.arange(pairs.size(0)), j] = repeated[torch.arange(pairs.size(0)), i]
        # -1代表第二个维度保持不变
        # demand_expanded: torch.Size([pairs.size(0), 100])
        r_origin = r.unsqueeze(0)
        swapped_with_r = torch.cat([swapped, r_origin], dim=0)
        swapped_ids.append(swapped_with_r)

    """
    # 补齐每个样本的组合变换种数
    max_moves = max([x.size(0) for x in swapped_ids]) + 1
    for b in range(batch_size):
        pad_size = max_moves - swapped_ids[b].size(0)
        # 使用初始 route[b] 填充
        padding = route[b].unsqueeze(0).repeat(pad_size, 1)
        swapped_ids[b] = torch.cat([swapped_ids[b], padding], dim=0)
    """

    # swapped_all: torch.Size([batch_size, pairs.size(0), 100])
    swapped_all = torch.stack(swapped_ids)
    # print(f"node_swap_full_search{swapped_all.size()}")
    # if swapped_all.dim() != 3:
        # raise RuntimeError(f"swapped_all.dim() != 3{swapped_all.size()}")
    # 直接传demand安全吗？.unsqueeze是非原地操作，返回一个新的张量
    feasible = check_capacity(swapped_all, demand, capacity)

    if tabu_routes is not None:
        # torch.Size([batch_size, num_comb])
        is_tabu = generate_is_tabu(swapped_all, tabu_routes)
        # torch.Size([batch_size, num_comb])
        feasible &= (~is_tabu)

    # 应该是不会出现这么多组合都没有一个是满足容量约束的
    if not feasible.any():
        raise RuntimeError("No feasible and non-tabu solution found")

    # 两个-1代表后两个维度不变
    # torch.Size([batch_size, num_comb])
    costs = compute_cost(loc, swapped_all)
    # ~feasible是不可行路径的布尔掩码，将其转换为浮点值并与 1e9 相乘，使得不可行路径的成本变得非常大。
    # torch.argmin 返回最小值的索引，即最优路径的索引。
    masked_costs = torch.where(
        feasible,
        costs,
        torch.full_like(costs, float('inf')))
    # torch.Size([batch_size])
    best_indices = torch.argmin(masked_costs, dim=1)

    # 不需要判断是否比当前解好，直接输出邻域内非禁忌最优就可以了
    # if costs[best_idx] < best_cost[b]:
    # torch.Size([batch_size])
    best_costs = torch.gather(costs, 1, best_indices.unsqueeze(1)).squeeze(1)
    # torch.Size([batch_size, n(100)])
    best_routes = torch.gather(swapped_all,
                               1,
                               # torch.Size([batch_size, 1, n(100)])
                               best_indices.view(-1, 1, 1).expand(-1, -1, swapped_all.size(-1))).squeeze(1)

    # best_routes, best_costs = node_reverse_full_search(best_routes, demand, loc, capacity=capacity, tabu_routes=None, residual_tenure=None,
    #                          tabu_tenure=None, sample_size=500)

    if tabu_routes is not None:
        tabu_routes, residual_tenure = update_tabu_table(tabu_routes, best_routes, residual_tenure, tabu_tenure)
        return best_routes, best_costs, tabu_routes, residual_tenure
    else:
        return best_routes, best_costs


def node_reverse_full_search(route, demand, loc, capacity=100.0, tabu_routes=None, residual_tenure=None, tabu_tenure=None, sample_size=500):
    """
    反转算子：选择路径中的两个节点，反转这两个节点之间的所有节点（包括这两个节点本身）
    支持多批次处理和禁忌搜索
    :param batch: 包含路径、需求和位置信息的字典
    :param capacity: 车辆容量限制
    :param tabu_routes: 禁忌表，形状为 [batch_size, num_tabu, n]
    :param residual_tenure: 剩余禁忌期限，形状为 [batch_size, num_tabu]
    :param tabu_tenure: 新解的初始禁忌期限
    :return:
        - best_routes: 最优反转后的路径，形状为 [batch_size, n]
        - best_costs: 最优路径的成本，形状为 [batch_size]
        - tabu_routes: 更新后的禁忌表（如果提供了禁忌表）
        - residual_tenure: 更新后的剩余禁忌期限（如果提供了禁忌表）
    """

    batch_size, n = route.shape

    reversed_ids = []

    for b in range(batch_size):
        r = route[b]  # [n]
        nonzero_indices = (r != 0).nonzero(as_tuple=True)[0]
        start = 1
        end = nonzero_indices[-1].item()
        indices = torch.arange(start, end + 2)
        pairs = torch.combinations(indices, r=2)

        # 1. 生成随机索引
        num_pairs = pairs.size(0)  # pairs 的总数
        if num_pairs > sample_size:
            # 如果 pairs 的总数大于 sample_size，随机抽取 sample_size 个
            sampled_indices = torch.randperm(num_pairs)[:sample_size-1]
        else:
            # 如果 pairs 的总数小于等于 sample_size，直接使用所有 pairs
            sampled_indices = torch.arange(num_pairs)

        # 2. 从 pairs 中抽取对应的交换对
        pairs = pairs[sampled_indices]

        if pairs.numel() == 0:
            continue

        # 创建重复的路径矩阵 [num_pairs, n]
        repeated = r.unsqueeze(0).repeat(pairs.size(0), 1)
        # torch.Size([num_pairs])
        i, j = pairs[:, 0], pairs[:, 1]

        # 优化后的反转操作（无for循环）
        # 1. 创建索引网格 [num_pairs, n]
        idx_grid = torch.arange(n, device=route.device).unsqueeze(0).expand(pairs.size(0), -1)

        # 2. 创建反转掩码 [num_pairs, n]
        # torch.Size([num_pairs,n])，生成了一个布尔张量，其中True表示idx_grid大于等于i，小于等于j
        reverse_mask = ((idx_grid >= i.unsqueeze(1)) & (idx_grid <= j.unsqueeze(1))).bool()

        # 3. 计算反转后的索引 [num_pairs, n]
        # torch.Size([num_pairs, n])
        reverse_idx = torch.where(
            reverse_mask,
            (i + j).unsqueeze(1) - idx_grid,  # 反转区域内的新索引，可以自己动手算一下
            idx_grid  # 非反转区域保持原索引
        )

        # 4. 使用gather进行反转
        reversed_routes = torch.gather(repeated, 1, reverse_idx)
        r_origin = r.unsqueeze(0)
        reversed_routes_with_r = torch.cat([reversed_routes, r_origin], dim=0)
        reversed_ids.append(reversed_routes_with_r)

    """
    # 补齐每个样本的组合变换种数
    max_moves = max([x.size(0) for x in reversed_ids]) + 1
    for b in range(batch_size):
        pad_size = max_moves - reversed_ids[b].size(0)
        # 使用初始 route[b] 填充
        padding = route[b].unsqueeze(0).repeat(pad_size, 1)
        reversed_ids[b] = torch.cat([reversed_ids[b], padding], dim=0)
    """

    # 合并所有批次的反转路径 [batch_size * num_pairs, n] -> [batch_size, num_pairs, n]
    reversed_all = torch.stack(reversed_ids).view(batch_size, -1, n)
    # print(f"node_reverse_full_search{reversed_all.size()}")
    # 检查容量约束
    feasible = check_capacity(reversed_all, demand, capacity)

    # 检查禁忌状态
    if tabu_routes is not None:
        is_tabu = generate_is_tabu(reversed_all, tabu_routes)
        feasible &= (~is_tabu)

    if not feasible.any():
        raise RuntimeError("No feasible and non-tabu solution found")

    # 计算成本
    costs = compute_cost(loc, reversed_all)
    masked_costs = torch.where(
        feasible,
        costs,
        torch.full_like(costs, float('inf')))

    # 选择最优解
    best_indices = torch.argmin(masked_costs, dim=1)
    best_costs = torch.gather(costs, 1, best_indices.unsqueeze(1)).squeeze(1)
    best_routes = torch.gather(reversed_all,
                               1,
                               best_indices.view(-1, 1, 1).expand(-1, -1, n)).squeeze(1)

    # 更新禁忌表（如果提供了）
    if tabu_routes is not None:
        tabu_routes, residual_tenure = update_tabu_table(tabu_routes, residual_tenure, best_routes, tabu_tenure)
        return best_routes, best_costs, tabu_routes, residual_tenure
    else:
        return best_routes, best_costs


def or_opt_full_search(route, demand, loc, capacity=100.0, tabu_routes=None, residual_tenure=None, tabu_tenure=None, sample_size=10):
    """
    Or-opt算子：选择路径中的1-3个连续节点，将其移动到路径中的另一个位置
    支持多批次处理和禁忌搜索
    :param batch: 包含路径、需求和位置信息的字典
    :param capacity: 车辆容量限制
    :param tabu_routes: 禁忌表，形状为 [batch_size, num_tabu, n]
    :param residual_tenure: 剩余禁忌期限，形状为 [batch_size, num_tabu]
    :param tabu_tenure: 新解的初始禁忌期限
    :return:
        - best_routes: 最优路径，形状为 [batch_size, n]
        - best_costs: 最优路径的成本，形状为 [batch_size]
        - tabu_routes: 更新后的禁忌表（如果提供了禁忌表）
        - residual_tenure: 更新后的剩余禁忌期限（如果提供了禁忌表）
    """

    batch_size, n = route.shape
    or_opt_all = []

    for b in range(batch_size):
        r = route[b]  # [n]
        nonzero_indices = (r != 0).nonzero(as_tuple=True)[0]
        start = 1
        end = nonzero_indices[-1].item()

        or_opt_one_batch = []

        # 生成所有可能的序列长度(1, 2, 3),时间太长了，改成3吧
        for seq_len in [2, 3]:
            or_opt_ids = []
            # 生成所有可能的序列起始位置
            seq_starts = torch.arange(start, end - (seq_len-1) + 2)    # 改动！
            if seq_starts.numel() > sample_size:
                seq_starts = seq_starts[torch.randperm(seq_starts.numel())[:sample_size]]
            else:
                seq_starts = seq_starts

            # 为每个序列起始位置生成所有可能的插入位置
            # 插入位置不能在被移动序列的内部
            for seq_start in seq_starts:
                seq_end = seq_start + seq_len - 1

                # 生成所有可能的插入位置(排除序列本身的位置)
                insert_positions = torch.cat([
                    torch.arange(start, seq_start),
                    torch.arange(seq_end + 1, end + 2)
                ])

                if seq_end.numel() > sample_size:
                    seq_end = seq_end[torch.randperm(seq_end.numel())[:sample_size]]
                else:
                    seq_end = seq_end

                if insert_positions.numel() == 0:
                    continue

                # 创建重复的路径矩阵 [num_inserts, n]
                num_inserts = insert_positions.size(0)
                repeated = r.unsqueeze(0).repeat(num_inserts, 1)

                # 获取要移动的序列
                seq = r[seq_start:seq_end + 1]

                # 创建新路径:
                # 1. 移除序列
                mask = torch.ones(n, dtype=torch.bool, device=route.device)
                mask[seq_start:seq_end + 1] = False
                # without_seq 的形状为 [num_inserts, n - seq_len]。
                without_seq = repeated[:, mask]

                # 2. 在插入位置插入序列
                # 计算新路径的每个位置应该来自without_seq的哪个索引
                # 如果插入位置在子序列之前，则索引保持不变。
                # 如果插入位置在子序列之后，则索引需要减去子序列的长度 seq_len，以补偿移除子序列导致的索引偏移。
                insert_idx = insert_positions - (insert_positions > seq_end).long() * seq_len

                # 创建索引映射
                idx_map = torch.zeros(num_inserts, n, dtype=torch.long, device=route.device)

                # 填充索引映射
                for i in range(num_inserts):
                    # 插入位置之前的节点
                    # insert_idx[i]代表可插入的第i个位置,填充了0到insert_idx[i]-1
                    idx_map[i, :insert_idx[i]] = torch.arange(insert_idx[i], device=route.device)
                    # 插入的序列,从insert_idx[i]到insert_idx[i] + seq_len-1赋值为特殊值n
                    idx_map[i, insert_idx[i]:insert_idx[i] + seq_len] = torch.arange(n-seq_len, n, device=route.device).unsqueeze(0)
                    # 插入位置之后的节点，insert_idx[i] + seq_len到最后赋值了insert_idx[i]到n - seq_len-1
                    # 最终一行类似于0,1,2,3,n,n,n,4,5,...,96(insert_idx[i]=4)
                    idx_map[i, insert_idx[i] + seq_len:] = torch.arange(insert_idx[i], n - seq_len, device=route.device)

                # 使用gather创建新路径
                # 首先创建一个扩展的without_seq，在末尾添加序列
                # torch.Size([num_inserts, n])
                extended = torch.cat([without_seq, seq.unsqueeze(0).repeat(num_inserts, 1)], dim=1)

                # 收集最终路径
                new_routes = torch.gather(extended, 1, idx_map)
                or_opt_ids.append(new_routes)

            # 一个seq_len收集完成并添加
            or_opt_one_batch.append(torch.cat(or_opt_ids, dim=0))

        # 一个样本的所有seq_len都已经找到，并添加
        or_opt_one_batch = torch.cat(or_opt_one_batch, dim=0)
        r_origin = r.unsqueeze(0)
        or_opt_one_batch = torch.cat([or_opt_one_batch, r_origin], dim=0)
        or_opt_all.append(or_opt_one_batch)

    if not or_opt_all:
        raise RuntimeError("No valid Or-opt moves found")


    # 补齐每个样本的组合变换种数
    max_moves = max([x.size(0) for x in or_opt_all]) + 1
    for b in range(batch_size):
        pad_size = max_moves - or_opt_all[b].size(0)
        # 使用初始 route[b] 填充
        padding = route[b].unsqueeze(0).repeat(pad_size, 1)
        or_opt_all[b] = torch.cat([or_opt_all[b], padding], dim=0)


    # 合并所有Or-opt路径 [batch_size, num_moves, n]
    or_opt_all = torch.stack(or_opt_all, dim=0).view(batch_size, -1, n)
    # print(f"or_opt_full_search{or_opt_all.size()}")
    # 检查容量约束
    feasible = check_capacity(or_opt_all, demand, capacity)

    # 检查禁忌状态
    if tabu_routes is not None:
        is_tabu = generate_is_tabu(or_opt_all, tabu_routes)
        feasible &= (~is_tabu)

    if not feasible.any():
        raise RuntimeError("No feasible and non-tabu solution found")

    # 计算成本
    costs = compute_cost(loc, or_opt_all)
    masked_costs = torch.where(
        feasible,
        costs,
        torch.full_like(costs, float('inf')))

    # 选择最优解
    best_indices = torch.argmin(masked_costs, dim=1)
    best_costs = torch.gather(costs, 1, best_indices.unsqueeze(1)).squeeze(1)
    best_routes = torch.gather(or_opt_all,
                               1,
                               best_indices.view(-1, 1, 1).expand(-1, -1, n)).squeeze(1)

    # best_routes, best_costs = node_reverse_full_search(best_routes, demand, loc, capacity=capacity, tabu_routes=None,
    #                                                    residual_tenure=None, tabu_tenure=None, sample_size=500)

    # 更新禁忌表（如果提供了）
    if tabu_routes is not None:
        tabu_routes, residual_tenure = update_tabu_table(tabu_routes, residual_tenure, best_routes, tabu_tenure)
        return best_routes, best_costs, tabu_routes, residual_tenure
    else:
        return best_routes, best_costs


def route_crossover(route, demand, loc, capacity=100.0, tabu_routes=None, residual_tenure=None, tabu_tenure=None, sample_size=35):

    batch_size, n = route.shape
    device = route.device

    best_routes = []
    best_costs = []
    all_swapped = []

    """
    # 计算所有样本的最大 end
    max_end = 0
    for b in range(batch_size):
        r = route[b]  # [n]
        nonzero_indices = (r != 0).nonzero(as_tuple=True)[0]
        if len(nonzero_indices) >= 3:
            end = nonzero_indices[-1].item()
            max_end = max(max_end, end)
    """

    for b in range(batch_size):
        r = route[b]
        nonzero_indices = (r != 0).nonzero(as_tuple=True)[0]
        if len(nonzero_indices) < 2:
            best_routes.append(r)
            best_costs.append(torch.tensor(float('inf'), device=device))
            continue

        start = 1
        end = nonzero_indices[-1].item()
        swap_routes = []

        for l in [2, 3]:
            starts = torch.arange(start, end - l + 1, device=device)
            if starts.numel() > sample_size:
                starts = starts[torch.randperm(starts.numel())[:sample_size-1]]
            else:
                starts = starts
            ends = starts + l - 1
            segments = list(zip(starts.tolist(), ends.tolist()))

            # 枚举所有非重叠段对
            for (i1, j1), (i2, j2) in combinations(segments, 2):
                if j1 < i2:  # 只允许非重叠片段
                    seg1 = r[i1:j1 + 1]
                    seg2 = r[i2:j2 + 1]

                    new_r = r.clone()

                    # 交换位置
                    new_r[i1:j1 + 1] = seg2
                    new_r[i2:j2 + 1] = seg1

                    swap_routes.append(new_r.unsqueeze(0))

        if not swap_routes:
            best_routes.append(r)
            best_costs.append(torch.tensor(float('inf'), device=device))
            continue

        swap_routes_tensor = torch.cat(swap_routes, dim=0)  # [num_comb, n]
        r_origin = r.unsqueeze(0)
        swap_routes_tensor_with_r = torch.cat([swap_routes_tensor, r_origin], dim=0)
        all_swapped.append(swap_routes_tensor_with_r)

    # 补齐每个样本的组合变换种数
    max_moves = max([x.size(0) for x in all_swapped]) + 1
    for b in range(batch_size):
        pad_size = max_moves - all_swapped[b].size(0)
        # 使用初始 route[b] 填充
        padding = route[b].unsqueeze(0).repeat(pad_size, 1)
        all_swapped[b] = torch.cat([all_swapped[b], padding], dim=0)

    all_swapped = torch.stack(all_swapped, dim=0)
    # print(f"route_crossover{all_swapped.size()}")
    feasible = check_capacity(all_swapped, demand, capacity)

    if tabu_routes is not None:
        is_tabu = generate_is_tabu(all_swapped, tabu_routes)
        feasible &= (~is_tabu)

    if not feasible.any():
        raise RuntimeError("No feasible and non-tabu solution found")

    costs = compute_cost(loc, all_swapped)
    masked_costs = torch.where(feasible, costs, torch.full_like(costs, float('inf')))
    best_indices = torch.argmin(masked_costs, dim=1)
    best_costs = torch.gather(costs, 1, best_indices.unsqueeze(1)).squeeze(1)
    best_routes = torch.gather(all_swapped,
                               1,
                               best_indices.view(-1, 1, 1).expand(-1, -1, n)).squeeze(1)

    # best_routes, best_costs = node_reverse_full_search(best_routes, demand, loc, capacity=capacity, tabu_routes=None,
    #                                                    residual_tenure=None, tabu_tenure=None, sample_size=500)

    # 更新禁忌表（如果提供了）
    if tabu_routes is not None:
        tabu_routes, residual_tenure = update_tabu_table(tabu_routes, residual_tenure, best_routes, tabu_tenure)
        return best_routes, best_costs, tabu_routes, residual_tenure
    else:
        return best_routes, best_costs


if __name__ == '__main__':
    import torch
    import numpy as np

    # 设置随机种子以确保可重复性
    torch.manual_seed(42)
    np.random.seed(42)

    # 定义测试数据
    batch_size = 2  # 批次大小
    n = 10  # 路径长度
    capacity = 100.0  # 车辆容量

    # 生成随机路径 (batch_size, n)
    route = torch.tensor([[0, 1, 2, 3, 0, 4, 5, 6, 0, 7, 8, 9, 0],
                          [0, 1, 2, 5, 0, 3, 6, 4, 0, 8, 7, 9, 0]])  # 随机生成路径，0表示仓库节点，其他表示客户节点

    # 生成随机需求 (batch_size, num_customers+1)
    demand = torch.randint(1, 20, (batch_size, n))  # 随机生成需求，仓库节点需求为0
    demand[:, 0] = 0  # 仓库节点需求为0

    # 生成随机位置 (batch_size, n, 2)
    loc = torch.rand(batch_size, n, 2)  # 随机生成位置坐标

    print("\n========== 测试 Node Swap ==========")
    best_routes, best_costs = node_swap_full_search(route, demand, loc, capacity)
    print("最优路径:")
    print(best_routes)
    print("最优成本:")
    print(best_costs)

    print("\n========== 测试 Node Reverse ==========")
    best_routes, best_costs = node_reverse_full_search(route, demand, loc, capacity)
    print("最优路径:")
    print(best_routes)
    print("最优成本:")
    print(best_costs)

    print("\n========== 测试 Or-opt ==========")
    best_routes, best_costs = or_opt_full_search(route, demand, loc, capacity)
    print("最优路径:")
    print(best_routes)
    print("最优成本:")
    print(best_costs)

    print("\n========== 测试 Route Crossover ==========")
    best_routes, best_costs = route_crossover(route, demand, loc, capacity)
    print("最优路径:")
    print(best_routes)
    print("最优成本:")
    print(best_costs)
