import json
import gurobipy as gp
from gurobipy import GRB
import math
import time

# 读取 JSON 数据
with open(r"D:\PycharmProjects\TABU\data\vrp_10_50_100.json", "r") as file:
    data = json.load(file)

# 设定求解时间上限 & MIP Gap
TIME_LIMIT = 1200  # 300 秒（5 分钟）
MIP_GAP = 0.01  # 允许 1% 误差
HEURISTIC = 0.5  # 启发式搜索强度

# 计算欧几里得距离
def distance(p1, p2):
    return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)

# 遍历所有实例
all_solutions = []

for instance_id, instance in enumerate(data):
    print(f"🚀 正在求解第 {instance_id + 1} 个实例...")

    customers = instance["customers"]
    capacity = instance["capacity"]
    depot = instance["depot"]

    customer_positions = [tuple(round(c["position"])) for c in customers]
    customer_demands = [c["demand"] for c in customers]
    all_positions = [tuple(depot)] + customer_positions
    num_customers = len(customers)
    num_nodes = num_customers + 1

    dist_matrix = [[distance(all_positions[i], all_positions[j]) for j in range(num_nodes)] for i in range(num_nodes)]

    # 创建 Gurobi 模型
    model = gp.Model(f"CVRP_Instance_{instance_id}")

    # 设置时间和精度
    model.setParam(GRB.Param.TimeLimit, TIME_LIMIT)
    model.setParam(GRB.Param.MIPGap, MIP_GAP)
    model.setParam(GRB.Param.Heuristics, HEURISTIC)

    # 变量
    x = model.addVars(num_nodes, num_nodes, vtype=GRB.BINARY, name="x")
    u = model.addVars(num_nodes, vtype=GRB.CONTINUOUS, lb=0, name="u")

    # 目标函数
    model.setObjective(
        gp.quicksum(dist_matrix[i][j] * x[i, j] for i in range(num_nodes) for j in range(num_nodes)), GRB.MINIMIZE
    )

    # 约束 1: 每个客户点必须被访问一次
    for i in range(1, num_nodes):
        model.addConstr(gp.quicksum(x[i, j] for j in range(num_nodes) if j != i) == 1, name=f"visit_{i}")
        model.addConstr(gp.quicksum(x[j, i] for j in range(num_nodes) if j != i) == 1, name=f"enter_{i}")

    # 约束 2: 车辆进出仓库的次数相等
    model.addConstr(
        gp.quicksum(x[0, j] for j in range(1, num_nodes)) == gp.quicksum(x[i, 0] for i in range(1, num_nodes)),
        name="depot_balance"
    )

    # 约束 3: 容量约束 (MTZ 约束)
    model.addConstr(u[0] == 0, name="u_depot")
    for i in range(1, num_nodes):
        model.addConstr(u[i] >= customer_demands[i - 1])
        model.addConstr(u[i] <= capacity)
        for j in range(1, num_nodes):
            if i != j:
                model.addConstr(
                    u[i] - u[j] + capacity * x[i, j] <= capacity - customer_demands[j - 1], name=f"capacity_{i}_{j}"
                )

    # 求解
    start_time = time.time()
    model.optimize()
    solve_time = time.time() - start_time

    # 解析结果
    solution_data = {
        "instance_id": instance_id,
        "optimal_distance": None,
        "num_routes": None,
        "routes": [],
        "solve_time": solve_time
    }

    if model.status in [GRB.OPTIMAL, GRB.TIME_LIMIT]:  # 允许时间到达时输出解
        solution_data["optimal_distance"] = model.objVal
        routes = []

        for i in range(num_nodes):
            for j in range(num_nodes):
                if x[i, j].X > 0.5:
                    routes.append((i, j))

        # 计算路径
        route_dict = {i: [] for i in range(num_nodes)}
        for i, j in routes:
            route_dict[i].append(j)

        final_routes = []
        for start in route_dict[0]:  # 从仓库出发
            route = []
            current = start
            while current != 0 and current in route_dict:
                route.append(current)
                next_node = route_dict[current].pop(0) if route_dict[current] else 0
                if next_node == 0:
                    break
                current = next_node
            final_routes.append(route)

        solution_data["num_routes"] = len(final_routes)
        solution_data["routes"] = final_routes

        # 🔥 优化的输出
        print(f"✅ 实例 {instance_id + 1}: 最优距离 = {solution_data['optimal_distance']}")
        print(f"✅ 线路数 = {solution_data['num_routes']}")
        print(f"✅ 求解时间 = {solve_time:.2f} 秒")
        for idx, route in enumerate(final_routes, 1):
            print(f"  线路 {idx}: {' -> '.join(map(str, route))}")

    else:
        print(f"❌ 实例 {instance_id + 1} 未找到解 (状态码 {model.status})")

    all_solutions.append(solution_data)

# 保存所有解
with open(f"vrp_solutions_.json", "w") as sol_file:
    json.dump(all_solutions, sol_file, indent=4)

print("✅ 所有实例的解决方案已保存到 `vrp_solutions200_50_40.json`")
