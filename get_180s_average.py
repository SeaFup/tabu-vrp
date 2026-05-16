import os
import pandas as pd

# 文件夹路径
folder_path = "results_tabu/vrp_10_70_100/1"

# 获取文件夹中所有的CSV文件（.txt或.csv格式）
file_list = [f for f in os.listdir(folder_path) if f.endswith(".csv") or f.endswith(".txt")]

# 用于存储每个文件中符合条件的第一行的 'global' 值
first_global_values = []

# 遍历文件列表
for file_name in file_list:
    file_path = os.path.join(folder_path, file_name)

    # 使用 pandas 读取文件，自动识别表头（默认第一行为列名）
    df = pd.read_csv(file_path)

    # 确保包含 'time' 列
    if 'time' not in df.columns:
        print(f"Warning: File {file_name} does not have a 'time' column. Skipping.")
        continue

    # 查找第一个 time > 180 的行
    matched_rows = df[df['time'].astype(float) > 180]

    if not matched_rows.empty:
        first_match_row = matched_rows.iloc[0]  # 取第一个满足条件的行
        first_global_value = first_match_row['global']  # 获取 'global' 值

        try:
            first_global_value = float(first_global_value)
        except ValueError:
            print(f"Warning: Cannot convert '{first_global_value}' to float in {file_name}. Skipping.")
            continue

        first_global_values.append(first_global_value)
    else:
        print(f"Warning: No row with time > 180 found in {file_name}. Skipping.")

# 计算平均值
if len(first_global_values) > 0:
    average_global = sum(first_global_values) / len(first_global_values)
    print("Average of the first 'global' values where time > 180:", average_global)
else:
    print("No valid data found where time > 180.")
