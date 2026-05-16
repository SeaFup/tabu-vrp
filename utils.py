import torch
import os
import json
from torch.nn import DataParallel
from attention_model import AttentionModel
from tabu_pure_solve.vrpdataset_gen import CVRP


def load_problem(name):
    problem = {
        'cvrp': CVRP,
    }.get(name, None)  # None为如果键不存在返回的值
    assert problem is not None, "Currently unsupported problem: {}!".format(name)
    return problem  # 返回类


def torch_load_cpu(load_path):
    """
    在 PyTorch 中，storage 是一个底层的数据结构，表示张量（Tensor）的实际数据存储区域。每个张量都有一个对应的 storage 对象，多个张量可以共享同一个 storage。
    tensor1 = torch.tensor([1, 2, 3])
    tensor2 = tensor1[1:]  # tensor2 和 tensor1 共享同一个 storage
    print(tensor1.storage().data_ptr() == tensor2.storage().data_ptr())  # 输出: True
    lambda storage, loc: storage 的作用是忽略原始设备信息（loc），直接返回 storage。
    当你返回 storage 时，PyTorch 默认将其加载到 CPU 上，因为没有指定其他设备。

    torch.load(...)是 PyTorch 提供的一个函数，用于从文件中加载保存的对象（例如模型权重或整个模型）。
    """
    return torch.load(load_path, map_location=lambda storage, loc: storage)  # Load on CPU


def maybe_cuda_model(model, cuda, parallel=True):
    """
    根据条件将模型移动到 GPU 上运行，并支持多 GPU 并行计算
    如果 cuda 参数为 True，调用 model.cuda() 将模型的所有参数和缓冲区移动到 GPU 上。
    torch.cuda.device_count() > 1，表示当前环境中存在多个 GPU
    如果两个条件都满足，则使用 torch.nn.DataParallel 包装模型：
    DataParallel 是 PyTorch 提供的一个模块，用于在多个 GPU 上并行执行模型计算。
    它会自动将输入数据分割到多个 GPU 上，并在前向传播后合并结果。
    """
    if cuda:
        model.cuda()

    if parallel and torch.cuda.device_count() > 1:
        model = DataParallel(model)

    return model


def _load_model_file(load_path, model):
    """Loads the model with parameters from the file and returns optimizer state dict if it is in the file"""

    # Load the model parameters from a saved state
    load_optimizer_state_dict = None
    print('  [*] Loading model from {}'.format(load_path))

    load_data = torch.load(
        os.path.join(
            os.getcwd(),
            load_path
        ), map_location=lambda storage, loc: storage)

    if isinstance(load_data, dict):
        load_optimizer_state_dict = load_data.get('optimizer', None)
        load_model_state_dict = load_data.get('model', load_data)
    else:
        load_model_state_dict = load_data.state_dict()

    state_dict = model.state_dict()

    state_dict.update(load_model_state_dict)

    model.load_state_dict(state_dict)

    return model, load_optimizer_state_dict


def load_model(path, epoch=None):
    if os.path.isfile(path):
        model_filename = path
        path = os.path.dirname(model_filename)
    elif os.path.isdir(path):
        if epoch is None:
            epoch = max(
                int(os.path.splitext(filename)[0].split("-")[1])
                for filename in os.listdir(path)
                if os.path.splitext(filename)[1] == '.pt'
            )
        model_filename = os.path.join(path, 'epoch-{}.pt'.format(epoch))
    else:
        assert False, "{} is not a valid directory or file".format(path)

    with open(os.path.join(path, 'args.json'), 'r') as f:
        args = json.load(f)

    problem = load_problem(args['problem'])

    model_class = {
        'attention': AttentionModel,
        'pointer': PointerNetwork
    }.get(args.get('model', 'attention'), None)
    assert model_class is not None, "Unknown model: {}".format(model_class)

    # assert args['model'] == "attention"
    model = model_class(
        args['embedding_dim'],
        args['hidden_dim'],
        problem,
        n_encode_layers=args['n_encode_layers'],
        mask_inner=True,
        mask_logits=True,
        normalization=args['normalization'],
        tanh_clipping=args['tanh_clipping']
    )

    # Overwrite model parameters by parameters to load
    load_data = torch_load_cpu(model_filename)
    model.load_state_dict({**model.state_dict(), **load_data.get('model', {})})

    model, *_ = _load_model_file(model_filename, model)

    model.eval()  # Put in eval mode

    return model, args
