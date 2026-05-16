import json
import VRPSolverEasy as solver


# 加载数据
filename = r"A-n69-k9.json"
with open(filename, 'r') as f:
    data_list = json.load(f)

def compute_euclidean_distance(x1,y1,x2,y2):
    return ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5

# 遍历每个样本
for idx, sample in enumerate(data_list):
    vehicle_capacity = sample['capacity']
    customers = sample['customers']
    depot_coordinates = list(round(coord, 2) for coord in sample['depot'])

    nb_customers = len(customers)
    cust_demands = [customer['demand'] for customer in customers]
    cust_coordinates = [list(round(coord, 2) for coord in customer['position']) for customer in customers]

    # # 打印或保存结果
    # print(f"Sample {idx + 1}:")
    # print(f"vehicle_capacity = {vehicle_capacity}")
    # print(f"nb_customers = {nb_customers}")
    # print(f"cust_demands = {cust_demands}")
    # print(f"cust_coordinates = {cust_coordinates}")
    # print(f"depot_coordinates = {depot_coordinates}")
    # print("-" * 60)

    data = {"vehicle_capacity":vehicle_capacity, "nb_customers":nb_customers, "cust_demands":cust_demands, "cust_coordinates":cust_coordinates, "depot_coordinates":depot_coordinates}

    # create model
    model = solver.Model()

    # add vehicle type
    model.add_vehicle_type(id=1,  # id cannot be less than 1
                           start_point_id=0,
                           end_point_id=0,
                           max_number=data['nb_customers'],
                           capacity=data['vehicle_capacity'],
                           var_cost_dist=1)

    # add depot
    model.add_depot(id=0)

    # add all customers
    for i in range(data['nb_customers']):
        model.add_customer(id=i + 1,
                           demand=data['cust_demands'][i])

    # Compute the links between depot and other points
    for i, cust_i in enumerate(data['cust_coordinates']):
        dist = compute_euclidean_distance(cust_i[0],
                                          cust_i[1],
                                          data['depot_coordinates'][0],
                                          data['depot_coordinates'][1])

        model.add_link(start_point_id=0,
                       end_point_id=i + 1,
                       distance=dist)

    # Compute the links between points
    for i, cust_i in enumerate(data['cust_coordinates']):
        for j in range(i + 1, len(data['cust_coordinates'])):
            dist = compute_euclidean_distance(cust_i[0],
                                              cust_i[1],
                                              data['cust_coordinates'][j][0],
                                              data['cust_coordinates'][j][1])
            model.add_link(start_point_id=i + 1,
                           end_point_id=j + 1,
                           distance=dist)

    # set parameters
    model.set_parameters(
        time_limit=300,
        solver_name="CLP",
    )

    # model.parameters.optimality_gap_tolerance = 0.1
    # model.rel_optimality_gap_tolerance = 0.1

    model.solve()

    if model.solution.is_defined:
        print(f"""Statistics :
        best lower bound : {model.statistics.best_lb}

        solution time : {model.statistics.solution_time}

        number of nodes : {model.statistics.nb_branch_and_bound_nodes}

        solution value : {model.solution.value}

        root lower bound : {model.statistics.root_lb}

        root root time : {model.statistics.root_time}.
        """)
        print(f"Status : {model.status}.\n")
        print(f"Message : {model.message}.\n")
        for route in model.solution.routes:
            print(f"Vehicle Type id : {route.vehicle_type_id}.")
            print(f"Ids : {route.point_ids}.")
            print(f"Load : {route.cap_consumption}.\n")
