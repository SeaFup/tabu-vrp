# Copyright (c) Facebook, Inc. and its affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import numpy as np
import torch
from torch.autograd import Variable
from .utils import *


class VrpNode(object):
	"""
	Class to represent each node for vehicle routing.
	"""
	def __init__(self, x, y, demand, px, py, capacity, dis, embedding=None):
		self.x = x
		self.y = y
		self.demand = demand
		self.px = px  # previous node x
		self.py = py  # previous node y
		self.capacity = capacity  # 依据add_route_node函数，此处capacity为满足前一节点需求的剩余容量，用来归一化本节点占剩余容量的比例
		self.dis = dis
		if embedding is None:
			self.embedding = None
		else:
			self.embedding = embedding.copy()

class SeqManager(object):
	"""
	Base class for sequential input data. Can be used for vehicle routing.
	"""
	def __init__(self):
		self.nodes = []
		self.num_nodes = 0

	def get_node(self, idx):
		return self.nodes[idx]


class VrpManager(SeqManager):
	"""
	The class to maintain the state for vehicle routing.
	用于维护和管理车辆路径问题（VRP）中的状态信息，包括节点、路径、车辆状态等。
	"""
	def __init__(self, capacity):
		super(VrpManager, self).__init__()
		self.capacity = capacity
		self.route = []  # 每使用一次add_route_node，就会添加输入节点的嵌入（标准化后），顺序就是按照parse生成的初始路径，与vehicle_state一致
		self.vehicle_state = []  # vehicle中元素为(节点索引，满足当前节点后需求的剩余容量)
		self.tot_dis = []
		self.encoder_outputs = None

	def clone(self):
		res = VrpManager(self.capacity)
		res.nodes = []
		for i, node in enumerate(self.nodes):
			res.nodes.append(VrpNode(x=node.x, y=node.y, demand=node.demand, px=node.px, py=node.py, capacity=node.capacity, dis=node.dis, embedding=node.embedding))
		res.num_nodes = self.num_nodes
		res.route = self.route[:]
		res.vehicle_state = self.vehicle_state[:]
		res.tot_dis = self.tot_dis[:]
		res.encoder_outputs = self.encoder_outputs.clone()
		return res

	def get_dis(self, node_1, node_2):
		return np.sqrt((node_1.x - node_2.x) ** 2 + (node_1.y - node_2.y) ** 2)

	def get_neighbor_idxes(self, route_idx):
		"""
		:param route_idx:在vehicle_state中，节点的索引
		route_node_idx则是problem中加载的节点顺序来的
		该方法的主要功能是根据当前节点在路径中的位置（route_idx），找到所有符合条件的邻居节点索引，并返回这些索引的列表。
		返回的值为neighbor_idxes = []列表，对应每个元素为节点在vehicle_state中的索引
		"""
		neighbor_idxes = []
		route_node_idx = self.vehicle_state[route_idx][0]
		pre_node_idx, pre_capacity = self.vehicle_state[route_idx - 1]
		for i in range(1, len(self.vehicle_state) - 1):  # 因为首尾都是depot
			cur_node_idx = self.vehicle_state[i][0]  # 遍历首尾之间所有节点索引，除首尾节点
			if route_node_idx == cur_node_idx:  # 目标节点肯定不能是自己的邻居
				continue
			if pre_node_idx == 0 and cur_node_idx == 0:  # 前一个节点已经是depot了，再找的邻居不能再是仓库了
				continue
			cur_node = self.get_node(cur_node_idx)
			# 如果要找邻居的节点是仓库，且cur_node_idx的位置在要找邻居的节点之后，且其需求大于剩余容量，则跳过
			if route_node_idx == 0 and i > route_idx and cur_node.demand > pre_capacity:
				continue
			neighbor_idxes.append(i)
		return neighbor_idxes

	def add_route_node(self, node_idx):
		"""
		:param node_idx:要添加的节点索引
		1.vehicle_state更新，将(本节点索引, 满足本节点需求后的剩余)添加至vehicle_state
		2.tot_dis更新
		3.nodes列表中对应node_idx更新，将VrpNode对象转换为新的embedding列表(已经实验过，类型变了)
		"""
		node = self.get_node(node_idx)

		# 车子还没开：前一个节点为索引为0，在前一节点时容量为capacity
		# 车子已经开：self.vehicle_state[-1]倒数最后一个元素
		if len(self.vehicle_state) == 0:
			pre_node_idx = 0
			pre_capacity = self.capacity
		else:
			pre_node_idx, pre_capacity = self.vehicle_state[-1]

		pre_node = self.get_node(pre_node_idx)

		# 这里就比较明晰了，vehicle中元素为元组(当前节点索引，剩余容量)
		# node_idx若等于0，那就从仓库出发，否则将node_idx客服点加入vehicle_state
		if node_idx > 0:
			self.vehicle_state.append((node_idx, pre_capacity - self.nodes[node_idx].demand))
		else:
			self.vehicle_state.append((node_idx, self.capacity))

		cur_dis = self.get_dis(node, pre_node)

		# tot_dis应该是如此记录的[0,0+a,0+a+b,...]
		if len(self.tot_dis) == 0:
			self.tot_dis.append(cur_dis)
		else:
			self.tot_dis.append(self.tot_dis[-1] + cur_dis)

		new_node = VrpNode(x=node.x, y=node.y, demand=node.demand, px=pre_node.x, py=pre_node.y, capacity=pre_capacity, dis=cur_dis)

		if new_node.capacity == 0:
			new_node.embedding = [new_node.x, new_node.y, new_node.demand * 1.0 / self.capacity, new_node.px, new_node.py, 0.0, new_node.dis]
		else:
			new_node.embedding = [new_node.x, new_node.y, new_node.demand * 1.0 / self.capacity, new_node.px, new_node.py, new_node.demand * 1.0 / new_node.capacity, new_node.dis]

		self.nodes[node_idx] = new_node
		self.route.append(new_node.embedding[:])
