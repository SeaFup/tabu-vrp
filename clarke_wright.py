from torch_geometric.loader import DataLoader
from torch.utils.data import Dataset
import torch


def compute_distance_matrix(locations):
    return torch.cdist(locations, locations, p=2)


def clarke_wright_tensor(data_dict, max_nodes=100):
    customers = data_dict["customers"]
    capacity = data_dict["capacity"]
    depot = torch.tensor(data_dict["depot"], dtype=torch.float32)

    customer_positions = torch.tensor([c["position"] for c in customers], dtype=torch.float32)
    customer_demands = torch.tensor([c["demand"] for c in customers], dtype=torch.float32)
    all_positions = torch.cat([depot.unsqueeze(0), customer_positions], dim=0)  # [N+1, 2]
    all_demands = torch.cat([torch.tensor([0.]), customer_demands], dim=0)      # [N+1]

    dist_matrix = compute_distance_matrix(all_positions)
    num_customers = customer_positions.size(0)

    # 初始每个客户一个路径
    routes = [[i + 1] for i in range(num_customers)]
    savings = [
        (dist_matrix[0, i] + dist_matrix[0, j] - dist_matrix[i, j], i, j)
        for i in range(1, num_customers + 1)
        for j in range(i + 1, num_customers + 1)
    ]
    savings.sort(reverse=True)

    route_indices = {i: idx for idx, r in enumerate(routes) for i in r}

    for _, i, j in savings:
        ri, rj = route_indices.get(i), route_indices.get(j)
        if ri is None or rj is None or ri == rj:
            continue
        r1, r2 = routes[ri], routes[rj]
        total_demand = all_demands[r1].sum() + all_demands[r2].sum()
        if total_demand <= capacity:
            if r1[-1] == i and r2[0] == j:
                merged = r1 + r2
            elif r1[0] == i and r2[-1] == j:
                merged = r2 + r1
            elif r1[0] == i and r2[0] == j:
                merged = list(reversed(r1)) + r2
            elif r1[-1] == i and r2[-1] == j:
                merged = r1 + list(reversed(r2))
            else:
                continue
            routes[ri] = merged
            routes[rj] = None
            for node in merged:
                route_indices[node] = ri

    final_routes = [r for r in routes if r]

    flat_route = [0]
    for r in final_routes:
        flat_route.extend(r + [0])

    # 构造 route，padding 到 max_nodes
    route_tensor = torch.full((max_nodes,), 0, dtype=torch.long)
    for i, node in enumerate(flat_route[:max_nodes]):
        route_tensor[i] = node

    # 计算路径总距离（包括从最后一个节点返回仓库的距离）
    costs = 0.0
    for i in range(len(flat_route) - 1):
        node1 = flat_route[i]
        node2 = flat_route[i + 1]
        costs += dist_matrix[node1, node2]
    # 添加从最后一个节点返回仓库的距离
    costs += dist_matrix[flat_route[-1], flat_route[0]]

    return {
        "loc": all_positions,      # [N+1, 2] 不再补零
        "route": route_tensor,     # [100] 含路径顺序与0-padding
        "demand": all_demands,      # [N+1] 与loc编号一致
        "costs": costs
    }


if __name__ == "__main__":
    import json
    from neighborhoods import node_swap_full_search

    with open("data/example.json", "r") as f:
        data = json.load(f)

    # data_dict = [clarke_wright_tensor(sample) for sample in data]
    # print(data_dict[0]["loc"])
    # print(data_dict[0]["route"])
    # print(data_dict[0]["demand"])


    class VRPDataset(Dataset):  # 继承了Dataset类了
        """
        由于代码写在__init__之中，只要调用此类，就会进行一系列动作，赋值self.data和self.size
        self.data: [{'loc':张量，torch.Size([100, 2]，记录生成的初始可行路径，即每个节点的x,y坐标值，并用depot填充至100,
                     'demand':张量：torch.Size([100])
                     'depot':tensor([x, y])}, {}, ...]  每个字典代表一个样本
        self.size: 总样本数量
        并且VRPDataset能够使用索引和len方法
        """

        # 在train.py中，最终传入size=opts.graph_size, num_samples=opts.epoch_size(默认2560)
        def __init__(self, filename=None, size=50, num_samples=1000000):
            super(VRPDataset, self).__init__()

            # From VRP with RL paper https://arxiv.org/abs/1802.04240
            CAPACITIES = {
                10: 20.,  # 客户节点数：容量
                20: 30.,
                50: 40.,
                100: 50.
            }

            with open(filename, 'r') as f:  # 项目已有的json文件中客户点数量50，样本数量4500
                DT = json.load(f)  # json文件中是什么，DT就是什么

            self.data = [clarke_wright_tensor(sample) for sample in DT]

            self.size = len(self.data)  # num_samples

        def __len__(self):
            return self.size  # 代表VRPDataset中有多少个样本, 在DataLoader中，分批次就是用这个做总数量

        def __getitem__(self, idx):  # 使得 VRPDataset 对象可以像列表一样通过索引访问其元素
            """
            """
            return self.data[idx]  # 访问索引处的样本（字典）

    training_dataset = VRPDataset("data/vrp_50_50_100.json")
    training_dataloader = DataLoader(training_dataset, batch_size=2, num_workers=0)
    for batch_id, batch in enumerate(training_dataloader):
        if batch_id == 0:
            best_route, best_cost, best_demand = node_swap_full_search(batch, capacity=100, tabu_dict=None)
            print(best_route, best_cost, best_demand)
