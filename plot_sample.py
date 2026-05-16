import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os

def plot_global_comparison(file1_path, file2_path):
    # 读取两个 CSV 文件
    try:
        df1 = pd.read_csv(file1_path)
        df2 = pd.read_csv(file2_path)
    except FileNotFoundError:
        print("错误：文件未找到，请检查文件路径。")
        return
    except Exception as e:
        print(f"错误：读取文件时发生未知错误：{e}")
        return

    # 设置图片清晰度
    plt.rcParams['figure.dpi'] = 300

    # 设置中文字体
    plt.rcParams['font.sans-serif'] = ['SimHei']

    # 设置画布大小
    plt.figure(figsize=(10, 6))

    # 绘制第一个文件的 global 随迭代次数的变化图
    plt.plot(df1['Unnamed: 0'], df1['global'], label='神经网络', color='blue')

    # 绘制第二个文件的 global 随迭代次数的变化图
    plt.plot(df2['Unnamed: 0'], df2['global'], label='纯随机', color='red')

    # 设置图表标题和坐标轴标签
    plt.title('global 随迭代次数的变化比较')
    plt.xlabel('迭代次数')
    plt.xticks(rotation=45)
    plt.ylabel('global 值')

    # 显示图例
    plt.legend()

    # 显示图表
    plt.show()


def calculate_avg_global(folder_path):
    all_data = []
    min_iteration = float('inf')

    # 遍历文件夹中的所有CSV文件
    for filename in os.listdir(folder_path):
        if filename.endswith('.csv'):
            file_path = os.path.join(folder_path, filename)
            try:
                df = pd.read_csv(file_path)
                # 记录最小迭代次数
                current_min = df['Unnamed: 0'].min()
                if current_min < min_iteration:
                    min_iteration = current_min
                all_data.append(df)
            except Exception as e:
                print(f"读取 {file_path} 时出现错误: {e}")

    if not all_data:
        print(f"{folder_path}中没有有效的CSV文件。")
        return None, None

    # 存储每一代的global值
    generation_global = {}
    for df in all_data:
        for index, row in df.iterrows():
            iteration = row['Unnamed: 0']
            global_value = row['global']
            if iteration not in generation_global:
                generation_global[iteration] = []
            generation_global[iteration].append(global_value)

    # 计算每一代的平均值
    avg_global = {}
    for iteration, values in generation_global.items():
        avg_global[iteration] = sum(values) / len(values)

    # 按迭代次数排序
    sorted_avg_global = sorted(avg_global.items())
    iterations = [i[0] for i in sorted_avg_global]
    avg_values = [i[1] for i in sorted_avg_global]

    # 打印检查数据
    print(f"文件夹 {folder_path} 中迭代次数数据: {iterations}")
    print(f"文件夹 {folder_path} 中global平均值数据: {avg_values}")

    return iterations, avg_values


def plot_folder_global_comparison(folder1_path, folder2_path):
    # 计算第一个文件夹的平均值
    iterations_1, avg_values_1 = calculate_avg_global(folder1_path)
    # 计算第二个文件夹的平均值
    iterations_2, avg_values_2 = calculate_avg_global(folder2_path)

    if iterations_1 is None or iterations_2 is None:
        return

    # 设置图片清晰度
    plt.rcParams['figure.dpi'] = 300

    # 设置中文字体，可根据系统情况修改
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False

    # 设置画布大小
    plt.figure(figsize=(10, 6))

    # 绘制第一个文件夹的平均值随迭代次数的变化图
    plt.plot(iterations_1, avg_values_1, label='神经网络', color='blue')
    # 绘制第二个文件夹的平均值随迭代次数的变化图
    plt.plot(iterations_2, avg_values_2, label='纯随机', color='red')

    # 设置图表标题和坐标轴标签
    plt.title('各代global平均值随迭代次数的变化比较')
    plt.xlabel('迭代次数')
    plt.xticks(rotation=45)
    plt.ylabel('global平均值')

    # 显示图例
    plt.legend()

    # 显示图表
    plt.show()


if __name__ == "__main__":
    file1_path = r"results/vrp_10_30_35_tabu20_!=10000/0.csv"
    file2_path = r"tabu_pure_solve/results/vrp_10_30_35/0__t_7.5_f_0.1_o_0.1_s_1234.csv"
    plot_global_comparison(file1_path, file2_path)

