# Copyright (c) Facebook, Inc. and its affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
import os
import numpy as np
import json


def sample_pos(n=2):
    x = np.round(np.random.rand(), n)
    y = np.round(np.random.rand(), n)
    return x, y


def gen(num_samples, num_customers, capacity, max_demand):
	"""
	生成指定数量的样本用，最后保存为json文件，每个sample为一个字典，保存在samples列表中
	"""
	# 设置 NumPy 的随机种子为 None，表示使用系统时间作为种子，确保每次运行时生成不同的随机数。
	np.random.seed(None)
	samples = []
	for _ in range(num_samples):  # 样本数量遍历
		cur_sample = {}
		cur_sample['customers'] = []
		cur_sample['capacity'] = capacity
		cur_sample['depot'] = sample_pos()  # 配送中心坐标
		for i in range(num_customers):  # 客户点数量遍历
			cx, cy = sample_pos()
			demand = np.random.randint(1, max_demand)  # 含1不含10
			cur_sample['customers'].append({'position': [cx, cy], 'demand': demand})
		samples.append(cur_sample)

	filename = f"D:\\PycharmProjects\\TABU\\data\\vrp_{num_samples}_{num_customers}_{capacity}.json"
	if not os.path.exists(filename):
		with open(filename, 'w') as fout_res:
			json.dump(samples, fout_res)
	else:
		raise FileExistsError(f"文件'{filename}'已存在！")


if __name__ == '__main__':
	gen(50, 70, 100, 30)


