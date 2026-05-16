import json
from pyvrp import Model
from pyvrp.stop import MaxRuntime, MaxIterations


def load_vrp_data(filename):
    with open(filename, 'r') as f:
        data = json.load(f)
    return data


def generate_coords_and_demands(data, sample_index):
    sample = data[sample_index]

    # 缩放因子
    scale_factor = 10000

    # 生成 COORDS
    depot = sample['depot']
    customers = sample['customers']

    COORDS = [(round(depot[0] * scale_factor), round(depot[1] * scale_factor))]
    for customer in customers:
        COORDS.append((round(customer['position'][0] * scale_factor, 4), round(customer['position'][1] * scale_factor,  4)))

    # 生成 DEMANDS
    DEMANDS = [0]  # depot 的 demand 为 0
    for customer in customers:
        DEMANDS.append(customer['demand'])

    return COORDS, DEMANDS


# 使用示例
if __name__ == "__main__":
    max_time = 180
    max_iterations = 10000

    filename = r'D:\PycharmProjects\TABU\data\vrp_10_30_35.json'
    data = load_vrp_data(filename)
    for sample_index in range(len(data)):
        print(f"🚀 正在计算第{sample_index+1}个样本")
        COORDS, DEMANDS = generate_coords_and_demands(data, sample_index)

        m = Model()
        m.add_vehicle_type(100, capacity=data[sample_index]['capacity'])
        depot = m.add_depot(x=COORDS[0][0], y=COORDS[0][1])
        clients = [
            m.add_client(x=COORDS[idx][0], y=COORDS[idx][1], delivery=DEMANDS[idx])
            for idx in range(1, len(COORDS))
        ]

        locations = [depot] + clients
        for frm in locations:
            for to in locations:
                distance = ((frm.x - to.x) ** 2 + (frm.y - to.y) ** 2) ** 0.5  # Manhattan
                m.add_edge(frm, to, distance=distance)

        res = m.solve(stop=MaxIterations(max_iterations), display=False)  # one second
        print(res)

