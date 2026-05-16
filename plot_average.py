import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']  # 使用黑体字体
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

def process_folder(folder_path):
    # 获取文件夹中所有csv文件
    files = [f for f in os.listdir(folder_path) if f.endswith('.csv')]
    dfs = []

    # 读取所有文件并设置第一列为索引（假设为迭代次数）
    min_iter = float('inf')
    for file in files:
        file_path = os.path.join(folder_path, file)
        try:
            df = pd.read_csv(file_path)
            # 使用第一列为索引（即迭代次数）
            df.set_index(df.columns[0], inplace=True)
            df.index.name = 'iteration'  # 明确索引名
            dfs.append(df)

            # 更新最小最大迭代次数
            current_max_iter = df.index.max()
            if current_max_iter < min_iter:
                min_iter = current_max_iter
        except Exception as e:
            print(f"读取文件 {file_path} 出错: {e}")

    min_iter = int(min_iter)

    # 初始化数组用于累加global值和计数
    avg_global = np.zeros(min_iter + 1)
    counts = np.zeros(min_iter + 1)

    # 遍历所有文件和每个迭代步，进行累加
    for df in dfs:
        for i in range(min_iter + 1):
            if i in df.index and not pd.isna(df.loc[i, 'global']):
                avg_global[i] += df.loc[i, 'global']
                counts[i] += 1

    # 计算平均值，避免除以零
    avg_global = np.divide(avg_global, counts, out=np.zeros_like(avg_global), where=counts != 0)

    return np.arange(min_iter + 1), avg_global

# 下面两个文件夹和标题名字要改
# 处理两个文件夹
folder1 = 'results/vrp_10_70_100_tabu50/2'
folder2 = 'results_tabu/vrp_10_70_100/1'

x1, y1 = process_folder(folder1)
x2, y2 = process_folder(folder2)

# 绘制图表
plt.figure(figsize=(10, 6))
plt.plot(x1, y1, label='PPO策略优化', color='blue')
plt.plot(x2, y2, label='纯随机', color='orange')

plt.xlabel('迭代次数')
plt.ylabel('平均Global值')
plt.title('vrp_10_70_100——PPO策略优化 vs 纯随机算子 性能比较')
plt.legend()
plt.grid(True)
plt.show()

