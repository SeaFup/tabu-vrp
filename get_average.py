import os
import pandas as pd

# 文件夹路径
folder_path = "results_tabu/vrp_10_70_100/1"

# 获取文件夹中所有的CSV文件（.txt或.csv格式）
file_list = [f for f in os.listdir(folder_path) if f.endswith(".csv") or f.endswith(".txt")]

# 用于存储每个文件中 global 列的最后一个值
last_global_values = []

# 遍历文件列表
for file_name in file_list:
    file_path = os.path.join(folder_path, file_name)

    # 使用pandas读取文件
    df = pd.read_csv(file_path, header=None)

    # 提取global列数据（第三列，索引为2）
    global_col = df.iloc[:, 2]

    # 获取global列的最后一个数据
    last_global_value = global_col.iloc[-1]

    # 将字符串转换为浮点数
    try:
        last_global_value = float(last_global_value)
    except ValueError:
        print(f"Warning: Cannot convert '{last_global_value}' to float in {file_name}. Skipping this value.")
        continue

    # 存储到列表中
    last_global_values.append(last_global_value)

# 计算所有文件中global列的平均值
if len(last_global_values) > 0:
    average_last_global = sum(last_global_values) / len(last_global_values)
    # 输出结果
    print("Average of the last 'global' values:", average_last_global)
else:
    print("No valid numeric data found in 'global' column.")
