import matplotlib.pyplot as plt
import json
import numpy as np

# 加载VRP数据
def load_vrp_data(file_path):
    with open(file_path, 'r') as f:
        data = json.load(f)
    return data


# 绘制路径
def plot_routes(vrp_data, routes, title):
    # 获取第一个样本
    sample = vrp_data[0]
    depot_position = sample['depot']
    customer_positions = [customer['position'] for customer in sample['customers']]
    customer_demands = [customer['demand'] for customer in sample['customers']]

    # 创建绘图窗口
    plt.figure(figsize=(10, 8))

    # 绘制仓库点（保持红色）
    plt.scatter(depot_position[0], depot_position[1], c='red', s=200, label='Depot', zorder=5)

    # 根据实际路径数量生成颜色（例如11条路径）
    num_routes = len(routes)
    colors = [plt.cm.tab20(i) for i in np.linspace(0, 1, num_routes)]

    # 绘制每一条路径及其客户点
    for idx, route in enumerate(routes):
        color = colors[idx % len(colors)]  # 当前路径颜色

        x_coords = [depot_position[0]]
        y_coords = [depot_position[1]]

        for node in route:
            x_coords.append(customer_positions[node - 1][0])
            y_coords.append(customer_positions[node - 1][1])

            # 在路径中绘制客户点，使用当前路径的颜色
            plt.scatter(customer_positions[node - 1][0], customer_positions[node - 1][1],
                        c=color, s=100, zorder=5)  # 点颜色与路径一致

        x_coords.append(depot_position[0])
        y_coords.append(depot_position[1])

        # 绘制路径线
        plt.plot(x_coords, y_coords, linestyle='-', marker='o', color=color, linewidth=2, markersize=6,
                 label=f'Route {idx + 1}')

    # 设置标题与图例
    plt.title(title)
    plt.xlabel('X Coordinate')
    plt.ylabel('Y Coordinate')
    plt.legend(loc='upper right', bbox_to_anchor=(1.2, 1))
    plt.grid(True)
    plt.tight_layout()
    plt.show()


# 主程序入口
if __name__ == '__main__':
    # 文件路径
    file_path = r'data/vrp_10_70_100.json'
    # 示例：最后一行的路径
    final_solution = [[5, 59, 51, 48], [38, 41, 56, 67, 16, 20, 17, 47], [22, 35, 69, 34, 4, 26, 7], [11, 29], [14, 21, 44, 8, 68, 33, 52, 24], [55, 18, 32, 60, 42], [37, 61, 1, 45, 6, 65, 13, 53], [54, 3, 62, 28, 31, 70, 27], [2, 50, 10, 43, 58, 40, 63, 30, 49], [9, 23, 64, 12, 15, 39, 25], [66, 46, 57, 36, 19]]
    title = "vrp_10_70_100"

    # 加载数据
    vrp_data = load_vrp_data(file_path)

    # 调用绘图函数
    plot_routes(vrp_data, final_solution, title)
