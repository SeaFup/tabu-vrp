from torch.utils.data import Dataset
import torch
import json
from tabu_pure_solve.problem import Instance
import numpy as np
from clarke_wright import clarke_wright


def get_distance_matrix(data):
    depot_position = np.array(data["depot"])

    # 提取客户节点的位置
    customer_positions = np.array([customer["position"] for customer in data["customers"]])

    # 合并 depot 和客户节点
    all_positions = np.vstack([depot_position, customer_positions])

    # 计算欧几里得距离矩阵
    num_nodes = len(all_positions)
    distance_matrix = np.zeros((num_nodes, num_nodes))

    for i in range(num_nodes):
        for j in range(num_nodes):
            distance_matrix[i, j] = np.linalg.norm(all_positions[i] - all_positions[j])

    return distance_matrix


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
    def __init__(self, filename=None, size=50, num_samples=500):
        super(VRPDataset, self).__init__()

        CAPACITIES = {
            10: 20.,  # 客户节点数：容量
            20: 30.,
            50: 40.,
            100: 50.
        }

        if filename is None:
            raise ValueError('filename is not specified')
        else:
            with open(filename, 'r') as f:  # 项目已有的json文件中客户点数量50，样本数量4500
                    DT = json.load(f)  # json文件中是什么，DT就是什么

        self.data = []

        print(f"🚀 正在加载{filename}文件中的数据集...")
        for idx, instance in enumerate(DT):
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

            sample = {}
            sample["name"] = f"{idx}"
            sample["route"] = solution.s
            sample["customer_coordinates"] = [i["position"] for i in instance["customers"]]
            sample["demand"] = [i["demand"] for i in instance["customers"]]
            sample["depot_coordinate"] = instance["depot"]
            sample["distance_matrix"] = get_distance_matrix(instance)
            sample["capacity"] = instance["capacity"]

            self.data.append(sample)

        print(f"✅ 所有实例已经加载完毕...")

    def __len__(self):
        return len(self.data)  # 代表VRPDataset中有多少个样本, 在DataLoader中，分批次就是用这个做总数量

    def __getitem__(self, idx):  # 使得 VRPDataset 对象可以像列表一样通过索引访问其元素
        data_idx = self.data[idx]
        data_tensor = {}

        data_tensor["customer_coordinates"] = data_idx["customer_coordinates"]
        data_tensor["capacity"] = data_idx["capacity"]
        data_tensor["demand"] = data_idx["demand"]
        data_tensor["demand"].insert(0, 0)
        data_tensor["loc"] = [data_idx["depot_coordinate"]]
        data_tensor["route"] = [0]
        for sub_route in data_idx["route"]:
            for i in sub_route:
                data_tensor["loc"].append(data_idx["customer_coordinates"][i-1])
                data_tensor["route"].append(i)
            data_tensor["loc"].append(data_idx["depot_coordinate"])
            data_tensor["route"].append(0)

        if 100-len(data_tensor["loc"]) < 0:
            raise ValueError(f"第{idx+1}即索引为{idx}的样本数据长度为{len(data_tensor['loc'])}，而非100，请检查数据")

        for j in range(100-len(data_tensor["loc"])):
            data_tensor["loc"].append(data_idx["depot_coordinate"])
            data_tensor["route"].append(0)

        data_tensor["depot_coordinate"] = data_idx["depot_coordinate"]
        data_tensor["distance_matrix"] = data_idx["distance_matrix"]
        # 转换为张量
        for k, v in data_tensor.items():
            if k == "route":
                data_tensor[k] = torch.tensor(v, dtype=torch.int32)  # 指定整数类型
            else:
                data_tensor[k] = torch.tensor(v, dtype=torch.float32)

        return data_tensor  # 访问索引处的样本（字典）


if __name__ == '__main__':
    from tqdm import tqdm
    from torch.utils.data import DataLoader

    train_dataset = VRPDataset(filename=r'/data/example.json')

    """
    for i in range(len(train_dataset)):
        print(f"正在检查第{i+1}个样本的数据长度...")
        if len(train_dataset[i]["loc"]) != 100 or len(train_dataset[i]["demand"]) != 100:
            raise ValueError(f"第{i+1}即索引为{i}的样本数据长度为{len(train_dataset[i]['loc'])}，而非100，请检查数据")
        else:
            print(f"第{i+1}个样本数据长度正常为100")
    """

    train_dataloader = DataLoader(train_dataset, batch_size=1, num_workers=0)
    for batch_id, batch in enumerate(tqdm(train_dataloader, disable=False)):
        print(f"🚀 正在加载第 {batch_id + 1} 个batch...")
        print(batch["demand"][batch_id])
        print(batch["demand"][batch_id].numpy())

