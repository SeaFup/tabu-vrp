import os
import time
from tqdm import tqdm
import torch
import math
from problem_vrp import VRPDataset
from torch.utils.data import DataLoader
from torch.nn import DataParallel
import numpy as np
from torch.utils.data.sampler import BatchSampler, SubsetRandomSampler
from neighborhoods import node_swap_full_search, node_reverse_full_search, or_opt_full_search, route_crossover


def position_encoding_init(n_position, emb_dim):
    ''' Init the sinusoid position encoding table '''

    # keep dim 0 for padding token position encoding zero vector
    position_enc = np.array([
        [pos / np.power(10000, 2 * (j // 2) / emb_dim) for j in range(emb_dim)]
        if pos != 0 else np.zeros(emb_dim) for pos in range(n_position)])

    position_enc[1:, 0::2] = np.sin(position_enc[1:, 0::2]) # dim 2i
    position_enc[1:, 1::2] = np.cos(position_enc[1:, 1::2]) # dim 2i+1
    return torch.from_numpy(position_enc).type(torch.FloatTensor)


def epsilon_greedy(neighborhood_softmax, epsilon):
    """
    ε-greedy 动作选择
    :param neighborhood_softmax: 模型输出的概率分布 (batch_size, 4)
    :param epsilon: 随机选择的概率
    :return: 选择的动作索引 (batch_size,)
    """
    batch_size = neighborhood_softmax.size(0)
    actions = []
    action_probs = []  # 用于存储每个动作对应的概率
    for i in range(batch_size):
        if np.random.rand() < epsilon:  # 以概率 ε 随机选择
            action = np.random.randint(4)  # 随机选择一个动作
            action_prob = neighborhood_softmax[i][action]
        else:  # 以概率 1-ε 根据模型输出的概率选择
            action = torch.multinomial(neighborhood_softmax[i], 1)
            action_prob = neighborhood_softmax[i][action]
        actions.append(action)
        action_probs.append(action_prob)
    return torch.tensor(actions, dtype=torch.long), torch.tensor(action_probs, dtype=torch.float)

def get_inner_model(model):
    """
    检查模型是否是 torch.nn.DataParallel 类型
    如果是 DataParallel 类型：返回 model.module，即提取出 DataParallel 包装下的核心模型对象。
    如果不是 DataParallel 类型,直接返回 model，表示当前模型没有被包装，已经是核心模型。
    """
    return model.module if isinstance(model, DataParallel) else model


def clip_grad_norms(param_groups, max_norm=math.inf):
    """
    Clips the norms for all param groups to max_norm and returns gradient norms before clipping
    :param optimizer:
    :param max_norm:
    :param gradient_norms_log:
    :return: grad_norms, clipped_grad_norms: list with (clipped) gradient norms per group
    """
    grad_norms = [
        torch.nn.utils.clip_grad_norm(
            group['params'],
            max_norm if max_norm > 0 else math.inf,  # Inf so no clipping but still call to calc
            norm_type=2
        )
        for group in param_groups
    ]
    grad_norms_clipped = [min(g_norm, max_norm) for g_norm in grad_norms] if max_norm > 0 else grad_norms
    return grad_norms, grad_norms_clipped


def train_epoch(model, policy_old, optimizer, baseline, lr_scheduler, epoch, opts, n_epochs):
    """
    : param problem:CVRP类
    """
    print("Start train epoch {}, lr={} for run {}".format(epoch+1, optimizer.param_groups[0]['lr'], opts.run_name))
    step = epoch * (opts.epoch_size // opts.batch_size)

    start_time = time.time()
    lr_scheduler.step(epoch)

    # 加载数据集
    training_dataset = VRPDataset(opts.train_data_filename)
    # 在这里使用DataLoader才实现了分批次,10个批次
    training_dataloader = DataLoader(training_dataset, batch_size=10, num_workers=0)

    # Put model in train mode!
    model.train()
    # baseline.train()  # 后来加的，不知道会不会报错

    # 遍历Dataloader返回的仍然是字典
    for batch_id, batch in enumerate(training_dataloader):

        train_batch(
            model,
            policy_old,
            optimizer,
            baseline,
            epoch,
            batch_id,
            step,
            batch,
            opts,
            n_epochs
        )

        step += 1

    epoch_duration = time.time() - start_time
    print("Finished epoch {}, took {} s".format(epoch+1, time.strftime('%H:%M:%S', time.gmtime(epoch_duration))))

    if (opts.checkpoint_epochs != 0 and epoch % opts.checkpoint_epochs == 0) or epoch == opts.n_epochs - 1:
        # 检查 opts.save_dir 是否存在，如果不存在则创建
        if not os.path.exists(opts.save_dir):
            os.makedirs(opts.save_dir, exist_ok=True)

        print('Saving model and state...')
        torch.save(
            {
                'model': get_inner_model(model).state_dict(),
                'optimizer': optimizer.state_dict(),
                'rng_state': torch.get_rng_state(),
                'cuda_rng_state': torch.cuda.get_rng_state_all(),
                'baseline': baseline.state_dict(),
                'policy_old': policy_old.state_dict()
            },
            os.path.join(opts.save_dir, 'epoch-{}.pt'.format(epoch))
        )

    """
    total_cost, return_return, best = validate(baseline, model, val_dataset, dic, cl, opts)

    print('Improving: {} +- {}'.format(
    total_cost.mean().item(), torch.std(total_cost) / math.sqrt(len(total_cost))))

    print('Improving: {} +- {}'.format(
    return_return.mean().item(), torch.std(return_return) / math.sqrt(len(return_return))))

    print('Improving: {} +- {}'.format(
    best.mean().item(), torch.std(best) / math.sqrt(len(best))))
    """


def train_batch(
        model,
        policy_old,
        optimizer,
        baseline,
        epoch,  # 默认从0开始
        batch_id,
        step,
        batch,
        opts,
        n_epochs
):
    temperature = max(1.0, 100 - 99 ** (epoch / (n_epochs/2)))  # 初始温度为 10.0，每轮减少
    epsilon = max(0.1, (0.9 ** epoch*200))

    batch_size, n = batch['route'].size()
    demand = batch['demand'].clone()
    current_routes = batch['route'].clone()  # batch_size, 100
    loc = batch['loc'].clone()
    current_costs = batch['costs'].clone()

    # torch.Size([batch_size, n])
    global_best_routes = batch['route'].clone()
    # torch.Size([batch_size])
    global_best_costs = batch['costs'].clone()

    # Evaluate model, get costs and log probabilities
    I = 1
    Y = 0.996  # 未来奖励的折扣

    # now_best(batch_size,)是初始可行路径的总距离
    now_best = global_best_costs

    for U in range(10):  # 40
        reward_r = []
        like_rec = []
        ret = []
        rec_rec = []
        rec_ii = []
        rec_act = []
        rec_pos = []
        rec_mask = []
        # rollout
        neighborhood_record = None
        tabu_routes = torch.zeros([batch_size, 100, n], dtype=torch.long)
        residual_tenure = torch.zeros([batch_size, 100], dtype=torch.long)

        T_time = time.time()
        rollout = 200
        for T in tqdm(range(rollout), desc=f'第{batch_id+1}批，第{U+1}次rollout模拟'):  # 模拟1次rollout过程，采取10次动作

            # print(f"正在进行第{U+1}次rollout模拟，第{T+1}次采取动作")
            _act = []
            _like = []

            # 注意模型和模型的输入都需要在同一个device上,cpu或gpu否则报错
            # input_info是每个节点的嵌入信息，先是客户节点再是depot，pos_enc是节点位置编码信息，与前面的顺序对应
            # (batch_size, 100, 7), (batch_size, 100, 128)1
            input_info, pos_enc = baseline.eval(current_routes, demand, loc)        # value

            rec_pos.append(pos_enc)
            rec_ii.append(input_info)

            # 选出动作(batch_size,4)
            neighborhood_softmax = policy_old(input_info, pos_enc, temperature)
            neighborhood_record = neighborhood_softmax

            # 1. 为每个样本选择算子
            # 使用 ε-greedy 方法选择动作
            # torch.Size(batch_size,)
            actions, action_probs = epsilon_greedy(neighborhood_softmax, epsilon)

            # 2. 将样本按算子分组
            grouped_indices = {}
            for idx, action in enumerate(actions):
                if action.item() not in grouped_indices:
                    grouped_indices[action.item()] = []
                grouped_indices[action.item()].append(idx)

            # 3. 对每个算子组进行处理

            for action, indices in grouped_indices.items():

                # print(f"current_routes[indices]:{current_routes[indices]}")
                # routes, costs, tabu_routes[indices], residual_tenure[indices] = node_swap_full_search(current_routes[indices], demand[indices], loc[indices], capacity=100.0,
                #                                                          tabu_routes=tabu_routes[indices], residual_tenure=residual_tenure[indices], tabu_tenure=10)
                if action == 0:
                    routes, costs = node_swap_full_search(current_routes[indices], demand[indices], loc[indices], capacity=opts.train_capacity)
                elif action == 1:
                    routes, costs = node_reverse_full_search(current_routes[indices], demand[indices], loc[indices], capacity=opts.train_capacity,)
                elif action == 2:
                    routes, costs = or_opt_full_search(current_routes[indices], demand[indices], loc[indices], capacity=opts.train_capacity,)
                elif action == 3:
                    routes, costs = route_crossover(current_routes[indices], demand[indices], loc[indices], capacity=opts.train_capacity,)
                else:   # 默认情况，避免未赋值
                    routes, costs = current_routes[indices], current_costs[indices]

                current_routes[indices] = routes
                current_costs[indices] = costs

            rec_act.append(actions)
            like_rec.append(action_probs)
            pre_best = now_best.clone()
            # 先拼接成(2,batch_size)，然后找到每个样本中的最小值，返回(batch_size)
            now_best = torch.cat((pre_best[None, :], current_costs[None, :]), 0).min(0)[0]
            # (batch_size,)得到每个样本的奖励值
            # pre_best - now_best
            reward = (pre_best - now_best) * 1.0  # 随着 T 增加，奖励逐渐增  + 0.5 * T / rollout
            reward_r.append(reward.cuda())

        if U == 0:
            print(neighborhood_record)
        # 列表切片操作的一种用法，[::-1] 表示从列表的开头到末尾以步长为-1进行切片，从而实现列表的反转。
        reward_r_r = reward_r[::-1]
        # 重新生成新路径的每个节点的节点嵌入和按照新路径顺序的节点编码嵌入
        # (batch_size, 100, 7), (batch_size, 100, 128)
        input_info, pos_enc = baseline.eval(current_routes, demand, loc, i=None, p=None)
        # 生成对应的状态价值 (batch_size,) 结果已被detach,不会被更新
        next_return, _ = baseline.eval(i=input_info, p=pos_enc)

        for r in range(len(reward_r)):  # reward_r被添加了10次，所以应该循环10次
            # 现在的动作价值，等于下一个状态的状态价值乘折扣因子Y+此时的奖励
            this_return = next_return * Y + reward_r_r[r]
            
            ret.append(this_return)
            
            next_return = this_return

        # 拼接后(batch_size*10,)
        rol_act = torch.cat(rec_act)  # 默认沿第0维拼接
        # print(f"rol_act.size()={rol_act.size()}")   torch.Size([200])
        # 拼接后(batch_size*10, 100, 7)
        rol_input = torch.cat(rec_ii)
        
        rol_pos = torch.cat(rec_pos)
            
        val_tru = torch.cat(ret[::-1])
        # (batch_size*10,), cuda()是为了算目标策略与行为策略比值时统一device
        like_ = torch.cat(like_rec).detach().cuda()
        # print(f"like_.size()={like_.size()}")   torch.Size([200])

        sampler = BatchSampler(
            SubsetRandomSampler(range(len(rol_act))),
            25,
            drop_last=True)

        for k in sampler:
            bl_val, val = baseline.eval(i=rol_input[k], p=rol_pos[k])

            # (batch_size,4)
            like = model(rol_input[k], rol_pos[k], temperature)

            # Finding the ratio (pi_theta / pi_theta__old):
            act = rol_act[k]
            row_indices = torch.arange(like.size(0))
            col_indices = act
            # print(f"act={rol_act[k]},act.shape={rol_act[k].size()}")  torch.Size([50])
            # print(f"like[row_indices, col_indices]={like[row_indices, col_indices]},like[act].shape={like[row_indices, col_indices].size()}")
            # print(f"like_[k]={like_[k]},like_[k].shape={like_[k].size()}")
            ratios = torch.exp(torch.log(like[row_indices, col_indices]) - like_[k])  # torch.Size([50])

            # Finding Surrogate Loss:
            advantages = val_tru[k] - bl_val
            surr1 = ratios * advantages
            surr2 = torch.clamp(ratios, 1-0.2, 1+0.2) * advantages
            loss = -torch.min(surr1, surr2).mean() + 0.5*(val-val_tru[k]).pow(2).mean()

            # optimize
            optimizer.zero_grad() 
            loss.backward()

            grad_norms = clip_grad_norms(optimizer.param_groups, opts.max_grad_norm)
            optimizer.step() 
        policy_old.load_state_dict(model.state_dict())
        print(f"第{epoch + 1}轮，第{batch_id + 1}批数据，第{U+1}次rollout训练完毕,用时{time.strftime('%H:%M:%S', time.gmtime(time.time()-T_time))}")

