import json
import matplotlib.pyplot as plt
import os

# 数据路径
file_path = r"data/vrp_10_70_100.json"

# 加载数据
with open(file_path, 'r') as f:
    data = json.load(f)

# 取第一个样本
sample = data[0]

# 提取 depot 和 customers 的坐标
depot = sample['depot']
customers = [cust['position'] for cust in sample['customers']]

# 分离 x 和 y 坐标
depot_x, depot_y = depot
customer_x = [cust[0] for cust in customers]
customer_y = [cust[1] for cust in customers]

# 创建保存图片的目录（如果不存在）
save_dir = "node_graph"
if not os.path.exists(save_dir):
    os.makedirs(save_dir)

# 图片名称与数据集文件名相同
file_name = os.path.splitext(os.path.basename(file_path))[0] + ".png"
save_path = os.path.join(save_dir, file_name)

# 绘图
plt.figure(figsize=(8, 8))
plt.scatter(customer_x, customer_y, c='red', label='Customers')
plt.scatter(depot_x, depot_y, c='blue', s=100, label='Depot', edgecolors='black')

# 添加编号标签
for i, (x, y) in enumerate(zip(customer_x, customer_y)):
    plt.text(x, y, str(i+1), fontsize=8, ha='right')

# 设置标题与标签
plt.title(f"Dataset: {file_name.split('.')[0]}")
plt.xlabel('X Coordinate')
plt.ylabel('Y Coordinate')
plt.legend()
plt.grid(True)
plt.axis('equal')  # 确保比例一致

# 保存图像并关闭
plt.tight_layout()
plt.savefig(save_path)
plt.close()

print(f"图像已保存至：{save_path}")
