import os
import time
import argparse
import torch


def get_options(args=None):
    # 创建了一个 ArgumentParser 对象，命名为 parser。ArgumentParser 是 argparse 模块中的一个类，用于解析命令行参数和生成帮助信息。
    parser = argparse.ArgumentParser(
        description="Attention based model for solving the Travelling Salesman Problem with Reinforcement Learning")

    # Data
    parser.add_argument('--problem', default='cvrp', help="The problem to solve, default 'cvrp'")
    parser.add_argument('--graph_size', type=int, default=50, help="The size of the problem graph（客户节点数）")
    parser.add_argument('--batch_size', type=int, default=20, help='Number of instances per batch during training')
    parser.add_argument('--epoch_size', type=int, default=200, help='Number of instances per epoch during training')
    parser.add_argument('--val_size', type=int, default=4500,
                        help='Number of instances used for reporting validation performance')
    parser.add_argument('--val_dataset', type=str, default=None, help='Dataset file to use for validation')

    # training
    # action='store_true'代表在命令行中如果指定则为true，不指定则为false，相对应的有"store_false",如果指定则默认flase
    parser.add_argument('--no_cuda', action='store_true', help='Disable CUDA')
    parser.add_argument('--seed', type=int, default=1234, help='Random seed to use')
    parser.add_argument('--lr_model', type=float, default=1e-4, help="Set the learning rate for the actor network")
    parser.add_argument('--lr_critic', type=float, default=1e-4, help="Set the learning rate for the critic network")
    parser.add_argument('--lr_decay', type=float, default=0.99, help='Learning rate decay per epoch')
    parser.add_argument('--n_epochs', type=int, default=20, help='The number of epochs to train')
    parser.add_argument('--eval_only', action='store_true', help='Set this value to only evaluate model')
    parser.add_argument('--eval_batch_size', type=int, default=500,
                        help="Batch size to use during (baseline) evaluation")
    parser.add_argument('--max_grad_norm', type=float, default=1.0,
                        help='Maximum L2 norm for gradient clipping, default 1.0 (0 to disable clipping)')
    parser.add_argument('--embedding_dim', type=int, default=128, help='Dimension of input embedding')
    parser.add_argument('--hidden_dim', type=int, default=128, help='Dimension of hidden layers in Enc/Dec')
    parser.add_argument('--n_encode_layers', type=int, default=3,
                        help='Number of layers in the encoder/critic network')
    parser.add_argument('--tanh_clipping', type=float, default=10.,
                        help='Clip the parameters to within +- this value using tanh. '
                             'Set to 0 to not perform any clipping.')
    parser.add_argument('--normalization', default='batch', help="Normalization type, 'batch' (default) or 'instance'")
    parser.add_argument('--lambda', type=float, default=0.8,
                        help='decrease future reward')
    parser.add_argument('--baseline', default='critic',
                        help="Baseline to use: 'rollout', 'critic' or 'exponential'. Defaults to no baseline.")
    parser.add_argument('--steps', type=int, default=100, help='Number of steps to swap')
    
    # misc
    parser.add_argument('--no_tensorboard', action='store_true', help='Disable logging TensorBoard files')
    parser.add_argument('--log_dir', default='logs', help='Directory to write TensorBoard information to')
    parser.add_argument('--output_dir', default='outputs', help='Directory to write output models to')
    parser.add_argument('--run_name', default='run', help='Name to identify the run')
    parser.add_argument('--load_path', help='Path to load model parameters and optimizer state from')
    # default='outputs/cvrp_50/run/epoch-63.pt', default='outputs/cvrp_50/run/epoch-180.pt',
    parser.add_argument('--resume', help='Resume from previous checkpoint file')
    parser.add_argument('--epoch_start', type=int, default=0,
                        help='Start at epoch # (relevant for learning rate decay)')
    parser.add_argument('--checkpoint_epochs', type=int, default=5,
                        help='Save checkpoint every n epochs (default 1), 0 to save no checkpoints')
    parser.add_argument('--no_progress_bar', action='store_true', help='Disable progress bar')
    parser.add_argument('--log_step', type=int, default=50, help='Log info every log_step steps')

    # 在训练时使用的参数
    parser.add_argument('--train_capacity', type=int, default=35, help='tabu_tenure')
    parser.add_argument('--train_data_filename', type=str, default=r"data/vrp_50_30_35.json", help='data to test')

    # 在test.py中使用的参数
    # 经常调的参数
    parser.add_argument('--data_filename', type=str, default=r"data/A-n69-k9.json", help='data to test')
    parser.add_argument('--model_filename', type=str, default=r"outputs/cvrp_50/run/vrp_50_70_100/2/epoch-19.pt", help='trained model location')
    parser.add_argument('--test_capacity', type=int, default=100, help='tabu_tenure')
    parser.add_argument('--random_test', type=int, default=False, help='time to run')
    parser.add_argument('--argmax', type=bool, default=False, help='tabu_tenure')
    # 不经常调的参数
    parser.add_argument('--results_folder', type=str, default="results", help='results to save')
    parser.add_argument('--results_tabu_folder', type=str, default="results_tabu", help='results to save')
    parser.add_argument('--max_time', type=int, default=180, help='time to run')
    parser.add_argument('--tabu_tenure', type=int, default=50, help='tabu_tenure')


    # 在tabu_pure.py中使用的参数
    parser.add_argument('--total_nodes', type=int, default=61, help='depot+customers')
    parser.add_argument('--tabu_tenure_multiplier', type=float, default=7.5, help='depot+customers')
    parser.add_argument('--frequency_multiplier', type=float, default=0.1, help='depot+customers')
    parser.add_argument('--invalid_multiplier', type=float, default=0.1, help='depot+customers')
    parser.add_argument('--tabu_pure_data_filename', type=str, default="../data/vrp_10_50_100_tabu50.json", help='depot+customers')
    parser.add_argument('--tabu_pure_results_folder', type=str, default=r"../tabu_pure_solve", help='depot+customers')

    # 调用 ArgumentParser 对象的 parse_args 方法来解析命令行参数。返回一个命名空间对象（Namespace），其中包含所有解析后的参数。
    # 这个对象本质上是一个简单的容器，允许你通过点号（.）访问其属性。
    opts = parser.parse_args(args)

    # 虽然 argparse 只会将命令行参数解析为 Namespace 的属性，但你可以随时向 Namespace 对象动态添加新的属性。这正是 opts.use_cuda 的作用。
    opts.use_cuda = torch.cuda.is_available() and not opts.no_cuda
    opts.save_dir = os.path.join(
        opts.output_dir,
        "{}_{}".format(opts.problem, opts.graph_size),
        opts.run_name
    )
    
    return opts


if __name__ == "__main__":
    opts = get_options()

