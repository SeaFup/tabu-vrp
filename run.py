import os
import torch
from torch.nn import DataParallel
import torch.optim as optim
from tqdm import tqdm

from critic_network import CriticNetwork
from train import train_epoch, get_inner_model
from baselines import CriticBaseline
from attention_model import AttentionModel
from options import get_options


os.environ["CUDA_VISIBLE _DEVICES"] = "0"
os.environ['CUDA_LAUNCH_BLOCKING'] = "1"


def run(opts):

    # Set the random seed
    # 这是 PyTorch 提供的一个函数，用于设置全局的随机种子。
    # 设置随机种子后，所有后续的随机操作（如权重初始化、数据增强等）都将基于这个种子生成相同的随机数序列。
    torch.manual_seed(opts.seed)

    model_class = AttentionModel
    model = model_class(
            embedding_dim=opts.embedding_dim,
            hidden_dim=opts.hidden_dim,
            n_encode_layers=opts.n_encode_layers,
            normalization=opts.normalization,
            tanh_clipping=opts.tanh_clipping).cuda()

    state_dict_on_gpu = all(tensor.device.type == "cuda" for tensor in model.state_dict().values())
    print(f"model模型的 state_dict 是否在 GPU 上: {state_dict_on_gpu}")

    # Initialize old policy
    model_old = AttentionModel
    policy_old = model_old(
        embedding_dim=opts.embedding_dim,
        hidden_dim=opts.hidden_dim,
        n_encode_layers=opts.n_encode_layers,
        normalization=opts.normalization,
        tanh_clipping=opts.tanh_clipping).cuda()

    policy_old.load_state_dict(model.state_dict())
    state_dict_on_gpu = all(tensor.device.type == "cuda" for tensor in policy_old.state_dict().values())
    print(f"policy_old模型的 state_dict 是否在 GPU 上: {state_dict_on_gpu}")

    # Initialize baseline
    baseline = CriticBaseline(
        CriticNetwork(
            input_dim=7,
            embedding_dim=opts.embedding_dim,
            hidden_dim=opts.hidden_dim,
            n_layers=opts.n_encode_layers).cuda())
    state_dict_on_gpu = all(tensor.device.type == "cuda" for tensor in baseline.critic.state_dict().values())
    print(f"baseline模型的 state_dict 是否在 GPU 上: {state_dict_on_gpu}")

    # Initialize optimizer
    # 这段代码初始化了一个Adam优化器，用于同时优化模型（model）和基线（baseline）的可学习参数，并分别设置不同的学习率：
    lr_model = opts.lr_model
    lr_critic = opts.lr_critic
    optimizer = optim.Adam(
        [{'params': model.parameters(), 'lr': lr_model}]
        + (
            [{'params': baseline.get_learnable_parameters(), 'lr': lr_critic}]
            if len(baseline.get_learnable_parameters()) > 0
            else []
        )
    )

    # Initialize learning rate scheduler, decay by lr_decay once per epoch!
    lr_decay = opts.lr_decay
    lr_scheduler = optim.lr_scheduler.LambdaLR(optimizer, lambda epoch: lr_decay ** epoch)

    for epoch in range(opts.epoch_start, opts.epoch_start + opts.n_epochs):
        train_epoch(
            model,
            policy_old,
            optimizer,
            baseline,
            lr_scheduler,
            epoch,
            opts,
            opts.n_epochs)

if __name__ == "__main__":
    run(get_options())
