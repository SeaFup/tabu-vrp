from torch.utils.data import Dataset
import torch
import json
import models.data_utils.data_utils as data_utils
from clarke_wright import clarke_wright_tensor


class CVRP(object):

    NAME = 'cvrp'  # Capacitated Vehicle Routing Problem

    @staticmethod  # 静态方法可以直接通过类名调用，而不需要创建类的实例。它独立于类，它里面的变量没有self，也即不是类的属性
    def get_costs(dataset, rec, dic, cl, exchange=None):  # exchange instead of pi: n_heads, batch_size, 2
        """
        :param dataset: 1、(batch_size, graph_size, 2) coordinates  (×) 是对Dataloader遍历产生的，每个样本为一个字典，见于train.py中train_batch
                        2、在attention_model.py的forward中调用，输入值同上
        :param exchange: 1、(n_heads, batch_size, 2) meaning exchange two nodes;(×)  在train.py的train_batch调用，默认为None
                         2、在attention_model.py的forward中调用，(bs, 2)，指出了一个样本中，需要操做的节点在rec中的索引
        以下三个值在2、中未变化
        :param rec: torch.Size(batch_size, 100) 类似于这样tensor([51,1,2,3,4,52,5,6,7,53,...],[],...)见于train.py的train_batch中
        :param dic: 根据cl组合数进行翻转（包含选中的两个节点）的张量，torch.Size([4950, 100])，见于run.py
        :param cl: 0到99的两位组合数 tensor([[0, 1], [0, 2], ..., [98, 99]]),见于run.py
        :return: (batch_size) reward: improving of the length
        此函数的作用：
        1、先对生成的初始可行解(此时，exchange=None)进行总距离成本计算、进行组合变换生成可行与不可行的布尔掩码，
        2、然后若是exchange!=None的解，则进行总距离成本计算、生成组合变换后的新的rec、进行组合变换生成可行与不可行的布尔掩码
        """

#         exchange_one_head = exchange  # batch_size, 2

        batch_size, graph_size = dataset['demand'].size()  # (batch_size, 100),所以此graph_size非opts中的graph_size

#         loc_with_depot = torch.cat((dataset['depot'][:, None, :], dataset['loc']), 1)   # batch_size, graph+1, 2
        loc_with_depot = dataset['loc']   # batch_size, graph+1, 2 (×) 应该是(batch_size, 100, 2)
    
        comb_num, g2s = dic.size()  # comb_num为4950，g2s为100

        # length of previous
        if exchange is None:  # 在train.py中的train_batch中调用，默认为None

            pi = rec-1  # (batch_size, 100) 如tensor([50,0,1,2,3,51,4,5,6,52,...,98,99],[],...)

            # 这里是将d赋予了原本batch["loc"]中的顺序，即又将depot重新插了回去，那当初batch['loc']变了干嘛？？？
            # *pi.size()为batch_size, 100, loc_with_depot.size(-1)为2, 传入expand为batch_size, 100, 2
            # pi[..., None]将pi添加最后一个维度，然后pi为(batch_size, 100, 2), 2为复制了两遍的节点序号
            # .gather则是将loc_with_depot的节点顺序按pi来，.expand复制后，代表沿着索引行收集两个数据！最后d维度为(batch_size, 100, 2)
            d = loc_with_depot.gather(1, pi[..., None].expand(*pi.size(), loc_with_depot.size(-1)))

            # 计算L2范数之后，dim=2维度会消失，变为(batch_size, graph_size(100)-1),所以沿着维度1求和,得到每个样本的距离之和,形状为(batch_size,)
            # 后半段计算每个样本中，开始节点和最后一个节点间的距离，最后加和
            length_now = (d[:, 1:] - d[:, :-1]).norm(p=2, dim=2).sum(1) + (d[:, 0] - d[:, -1]).norm(p=2, dim=1)

            rn = rec.clone()

            # rec_repeat(batch_size*comb_num, graph_size100)，本质上是扩充rec，使其准备好接受4950个组合的调整
            rec_rep = rn[:, None, :].expand(batch_size, comb_num, graph_size).reshape(-1, graph_size)

            # 2-opt move in advance
            # repeat中的参数含义为指定每个维度上复制的次数，repeat之后为(batch_size*comb_num, 100)
            # 本质上就是将每种组合应用于rec上，按照dic的顺序收集，最终维数为(batch_size*comb_num, 100)
            mov_set = rec_rep.gather(1, dic.repeat(batch_size, 1))

            # 检查掩码，布尔张量，torch.Size(batch_size*comb_num,),判断是否每个样本每种组合变换是否满足容量约束
            che_mask = CVRP.seq_tensor2(dataset['demand'], mov_set)

            # 收集要调换的两个节点，然后升序排序，并返回排序后的张量(batch_size*comb_num, 2(已排序))
            cor = rec_rep.gather(1, cl.repeat(batch_size, 1)).sort(1)[0]
            # 三种节点对：客户节点与客户节点对，客户节点与depot节点对，depot节点与depot节点对
            # 加和值排序肯定是按照上述顺序来的，类似这样顺序：(rec中对应)1的节点与其他客户节点、1与51、1与52...、1与100、2与其他客户节点、...、51与52、51与53、...
            # 维度为(batch_size, comb_num)
            order = (cor[:, 0]*(g2s*2)+cor[:, 1]).view(batch_size, -1).sort(1)[1]  # 取索引
            # 先将che_mask变为(batch_size, comb_num)，然后将每个样本中的布尔值按照order排序
            # order和che_mask中comb_num维的组合变换顺序都是按照cl来的，所以可以按照上一行的sort索引排序
            # 最终cm被返回是展平了的，所以cm形状为(batch_size*comb_num,)
            cm = che_mask.view(batch_size, -1).gather(1, order)

            # rec原封不动的返回？返回也是用_来代替，无用
            return length_now, rec, cm.flatten()  # 最终cm被返回是展平了的，所以cm形状为(batch_size*comb_num,)

        else:
            # change the record

            rec_new = rec.cpu()  # rec.cpu() 将张量 rec 从 GPU（如果有）移动到 CPU，并返回一个新的张量。
            # (bs,2)对索引进行了排序，对于初始解之后第一次变换是不用排序，但由于之后的变换序号被打乱了所以要排序
            exchange_sort = exchange.sort(1)[0].cpu()
#             for i in range(batch_size):
#                 inter = rec_new[i][exchange_sort[i][0]:exchange_sort[i][1]+1].clone()
#                 rec_new[i][exchange_sort[i][0]:exchange_sort[i][1]+1] = torch.flip(inter,[0])
                
            for i in range(batch_size):  # 对第i个样本来说
                niu = rec_new[i]  # 取第i个样本的序号路径，张量切片操作是返回视图，共享内存！
                cc = exchange_sort[i]  # 取第i个样本要交换的节点索引
                aa = cc[0]  # 取第i个样本要交换的节点索引的第一个
                bb = cc[1]  # 取第i个样本要交换的节点索引的第二个
                inter = niu[aa:bb+1].clone()  # 取第i个样本要交换的节点索引之间的路径，并克隆
                niu[aa:bb+1] = torch.flip(inter, [0])
            rec_new = rec_new.cuda()
        
         
            pi = rec_new-1

            # 代表按照新的交换后的顺序，将depot插入前面的节点中，所以说节点的序号是固定的，就是按照初始解进行排序的
            d = loc_with_depot.gather(1, pi[..., None].expand(*pi.size(), loc_with_depot.size(-1)))

            # 计算总距离成本
            length_now = (d[:, 1:] - d[:, :-1]).norm(p=2, dim=2).sum(1) + (d[:, 0] - d[:, -1]).norm(p=2, dim=1)             
            
            rn = rec_new.clone()            
  
            rec_rep = rn[:, None, :].expand(batch_size, comb_num, graph_size).reshape(-1,graph_size)

            # 2-opt move in advance
            mov_set = rec_rep.gather(1, dic.repeat(batch_size, 1))
          
            che_mask = CVRP.seq_tensor2(dataset['demand'], mov_set)

            cor = rec_rep.gather(1, cl.repeat(batch_size, 1)).sort(1)[0]
            
            order = (cor[:, 0]*(g2s*2)+cor[:, 1]).view(batch_size, -1).sort(1)[1]
            
            cm = che_mask.view(batch_size, -1).gather(1, order)

            return length_now, rec_new, cm.flatten()
        
        
    @staticmethod
    def make_dataset(*args, **kwargs):
        return VRPDataset(*args, **kwargs)  


    @staticmethod
    def seq_tensor2(input, rec):
        """
        :param input: dataset["demand"] (batch_size, 100)，但是是已经客户节点在前，depot在后了
        :param rec: 传入的是(batch_size*comb_num, 100)，每comb_num（4950）行，都对应着一个样本的（get_costs中的）rec对应的4950次变化
        此函数作用为生成每个样本的每种组合变换是否满足容量约束的检查掩码
        """
        bs, g2s = rec.size()  # batch_size*comb_num, 100
        sz = input.size()[0]  # batch_size

        # .expand(batch_size, comb_num, 100)，这里是将需求也按照(batch_size*comb_num, 100)扩展
        inp_dem = input[:, None, :].expand(sz, bs//sz, g2s).reshape(-1, g2s)

        # 到这可以明白为什么在train_batch中要对batch['demand']把客户点放前面，depot放后面了
        # 在rec-1中，rec比如第一行是开头两个交换: 则为0,50,1,2,3,51,....，所以要让索引对齐
        bb = inp_dem.gather(1, rec-1)  # 对需求也进行组合变化
        # 注意注意！depot的需求应该是负的！！
        # .cumsum实现的效果类似于这样，[1,2,3,4,...]变为[1,3,6,10,...]
        # 所以这样可以检查路径中的 depot 分割是否满足容量约束。
        b = bb.cumsum(1)

        # 只取每行中depot的列索引，再转换为(batch_size*comb_num, 50) 50对应depot在每个样本的每个组合变换中的索引
        dep_ins = torch.nonzero(rec > 50)[:, 1]
        dep_insert = dep_ins.reshape(bs, -1)

        # dep_insert_g扩展为(batch_size*comb_num, 51)，多出的1目前是g2s-1=99，因为有可能组合变换后depot并非最后一个节点，所以要强制索引最后一个节点
        dep_insert_g = torch.cat((dep_insert, (g2s-1)*torch.ones(bs, 1).long().cuda()), 1)
        # 收集每个depot位置处的累积需求和最后一个节点处的累积需求，(batch_size*comb_num, 51)
        c = b.gather(1, dep_insert_g)  # select relevant terms
        # 后一个depot的累积需求减去前一个depot的累积需求，得到每两个depot之间路径的总需求
        # c应该是如capacity, 路径1需求+capacity, 路径2需求+capacity, ..., 最后一个节点到上一个depot之间（含最后一个节点）路径的需求
        # -->对于每个样本的每个组合变换，这样就可以判断路径需求约束是否满足条件
        c[:, 1:] = c[:, 1:]-c[:, :-1]
        tr = c
        # 将末尾的节点接上开始的depot，tr的首尾都是也变成了最后一条路径需求+capacity，注意都是归一化后的容量
        tr[:, 0] = tr[:, -1] = tr[:, 0]+tr[:, -1]
        # (tr <= 1.0 + 1e-5)返回一个同形状(batch_size*comb_num, 51)的布尔张量，.all()检查是否张量中所有元素都是True
        # dim指定维度返回一个降低了该维度的新张量，所以变成torch.Size(batch_size*comb_num,),判断每个样本每种组合变换是否可行
        proceed_depot = (tr <= 1.0 + 1e-5).all(dim=1)

        return proceed_depot


class VRPDataset(Dataset):  # 继承了Dataset类了
    """
    由于代码写在__init__之中，只要调用此类，就会进行一系列动作，赋值self.data和self.size
    self.data: [{'loc':张量，torch.Size([100, 2]，记录生成的初始可行路径，即每个节点的x,y坐标值，并用depot填充至100,
                 'demand':张量：torch.Size([100])
                 'depot':tensor([x, y])}, {}, ...]  每个字典代表一个样本
    self.size: 总样本数量
    并且VRPDataset能够使用索引和len方法
    """
    # 在train.py中，最终传入size=opts.graph_size, num_samples=opts.epoch_size(默认2560)
    def __init__(self, filename=None, size=50, num_samples=1000000):
        super(VRPDataset, self).__init__()

        # From VRP with RL paper https://arxiv.org/abs/1802.04240
        CAPACITIES = {
            10: 20.,  # 客户节点数：容量
            20: 30.,
            50: 40.,
            100: 50.
        }

        with open(filename, 'r') as f:  # 项目已有的json文件中客户点数量50，样本数量4500
                DT = json.load(f)  # json文件中是什么，DT就是什么

        # 处理每个样本，四舍五入 position 到两位小数
        for sample in DT:
            sample['depot'] = [round(x, 2) for x in sample['depot']]
            for customer in sample['customers']:
                customer['position'] = [round(x, 2) for x in customer['position']]

        self.data = [clarke_wright_tensor(sample) for sample in DT]

        self.size = len(self.data)  # num_samples

    def __len__(self):
        return self.size  # 代表VRPDataset中有多少个样本, 在DataLoader中，分批次就是用这个做总数量

    def __getitem__(self, idx):  # 使得 VRPDataset 对象可以像列表一样通过索引访问其元素
        """
        """
        return self.data[idx]  # 访问索引处的样本（字典）
