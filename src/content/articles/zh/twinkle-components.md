---
title: "twinkle（1）主旨与主要组件"
date: 2026-05-06
category: 系统
tags: ["twinkle", "LoRA", "训练框架"]
---

本文首发于知乎：<https://zhuanlan.zhihu.com/p/2035422459285999904>

twinkle的初衷是training as a service。业内的开源训练框架可以分成两类：通用型（以llama-factory为代表，给予Transformers和TRL的Trainer开发，深度适配safetensors模型生态）和定制化框架（允许自定义训练逻辑，通常使用ray来完成多模型），简单来说前者代表易用性后者代表灵活性。twinkle想做的就是能够兼顾易用性和灵活性，具备以下的特点：

- 多种运行模式，支持本地一体化训练部署
- 灵活的后端支持，包括transformer/Megatron等训练后端
- 多租户训练服务

受tinker服务化能力的启发，twinkle进一步探索了训练架构的边界：如何在同一套基础模型的部署智商，实现多租户并发LoRA训练

## 系统架构

twinkle最重要的设计理念就是组件化，针对大模型场景，把各个可以独立构建的部分收敛为标准化的模块：

- Dataset
- DataLoader
- Model
- Sampler

infra组件将整体项目串联在一起。在单卡，torchrun多机多卡，ray或者client模式下运行。

在infra之上的server组件，是MultiLoraModel能够运行在机遇FastAPI/Ray-serve技术架构上的服务中，实现多租户公用单基模训练/采样。

twinkle训练服用目前支持的训练种类有：

- PT/SFT：给予LoRA的预训练和微调
- RL：基于自定义的Advantage、Reward、Loss实现的RL

下面根据各个组件来介绍twinkle

## 数据集组件

使用DatasetMeta来表达输入数据格式。包含了数据集名称dataset_id，（一个数据集可能包含了多个子数据集）子数据集名称subset_id，子数据集分片split（如train/test），需要选择的数据范围

使用Dataset来对实际数据集进行浅封装，包含下载、加载、混合、预处理、encode等操作：

- 可以使用dataset_id='my/dataset.jsonl'来传入本地路径
- 可以使用dataset.add_dataset来增加数据集
- 预处理数据集，使用dataset.map来引入预处理函数preprocess_row，这个函数能够处理数据集中的各种数据
```
dataset.map(preprocess_row,dataset_meta=DatasetMeta(dataset_id='ms://xxx/xxx'))
```
- 混合数据集，使用dataset.mix_dataset来混合多个数据集

## 数据加载组件DataLoader

DataLoader 是 PyTorch 中用于加载处理后的数据集，并提供data给model的组件。

工作流程为：传入数据集，构建sampler和batch_sampler，索引数据，调用sampler拿到索引，从dataset中取出一个batch，进行collate_fn操作，吐出数据。

dataloader里面包含__iter__方法，返回一个迭代器出来。在不同训练条件下，由于每个rank取出的数据不同，因此一般sampler有多种实现，较为复杂。twinkle考虑的简化方法是：将DeviceMesh传递给 DataLoader，由于 DeviceMesh 中包含了集群结构，因此 DeviceMesh 可以给出所有 rank 需要的数据分片。

```
dataloader = DataLoader(dataset)
for data in dataloader:
    ...
```

## 任务处理器组件Processor

对于标准 SFT 任务，直接使用InputProcessor。当训练循环涉及 GRPO 或其变体时，使用GRPOLossProcessor。

InputProcessor主要用来承载不同任务的数据准备过程

需要的参数主要有：device_mesh（用于指导processor按照context parallel把一条长序列分给不同的rank），padding_free（是否将多个样本拼接为一个，仅考虑本batch内部的拼接），framework（transformers/megatron）

GRPOProcessor是对InputProcessor的包装，并添加了GRPO特有字段的处理，如advantage、logprob

## 模型组件Model

twinkle主要提供了TransformersModel和MegatronModel，这两个组件都是在TwinkleModel这个基类的基础上进行发展的。

在这两个类的基础上分别能拓展出MultiLoraxxxModel，主要提供了3个额外参数：

- max_loras：最大lora数量
- max_r：最大的lora rank
- max_length：最大的支持训练长度

## 采样器组件

Sampler是twinkle中用于生成模型输出的组件，主要用于rl中样本的生成。提供了两种采样器：vLLMSampler和TorchSampler

vllm使用实例：创建采样器-添加lora-设置采样参数，进行采样

top_k：每一步生成下一个 token 时，只允许模型从概率最高的 top_k 个 token 里选。

top_p：从概率最高的 token 开始往下累加，直到累计概率达到 top_p，只在这些 token 里采样。

```python
from twinkle.sampler import vLLMSampler
from twinkle.data_format import SamplingParams
from twinkle import DeviceMesh

# 创建采样器
sampler = vLLMSampler(
    model_id='ms://Qwen/Qwen3.5-4B',
    device_mesh=DeviceMesh.from_sizes(dp_size=2, tp_size=2),
    remote_group='sampler_group'
)

# 添加 LoRA
sampler.add_adapter_to_model('my_lora', 'path/to/lora')

# 设置采样参数
params = SamplingParams(
    max_tokens=512,
    temperature=0.7,
    top_p=0.9,
    top_k=50
)

# 进行采样
responses = sampler.sample(
    trajectories,
    sampling_params=params,
    adapter_name='my_lora',
    num_samples=4  # 每个 prompt 生成 4 个样本
)
```

torch sampler使用实例：

```python
from twinkle.sampler import TorchSampler
from twinkle import DeviceMesh

sampler = TorchSampler(
    model_id='ms://Qwen/Qwen3.5-4B',
    device_mesh=DeviceMesh.from_sizes(dp_size=1),
)

responses = sampler.sample(trajectories, sampling_params=params)
```

## 奖励组件

Reward用来评估rl中model output的质量，根据trajectory来计算reward，用于指导策略学习

twinkle提供的奖励包括：format reward，math reward，gsm8k reward，olympiad reward

## 优势组件

Advantage用于计算平均水平的优势值。twinkle提供了两种优势函数

GRPO通过减去组内均值来计算优势

RLOO通过减去组内除自己外的均值来计算均值

## 损失组件

交叉熵，reduction的作用是在一个sequence计算完loss之后怎么聚合这些loss，有none，mean和sum三种

```python
class CrossEntropyLoss(Loss):

    def __init__(self, **kwargs):
        self.reduction = kwargs.get('reduction', 'mean')

    def __call__(self, inputs, outputs, **kwargs):
        import torch
        logits = outputs['logits'].view(-1, outputs['logits'].shape[-1])
        labels = inputs['labels'].view(-1)
        return torch.nn.CrossEntropyLoss(reduction=self.reduction)(logits, labels)
```

分块交叉熵，把vocab dim 分成多个chunk来进行计算

```python
from twinkle.loss import ChunkedCrossEntropyLoss

loss_fn = ChunkedCrossEntropyLoss(
    chunk_size=1024,           # 词表分块大小
    reduction='mean',
)

model.set_loss(loss_fn)
```

dpo loss $\mathcal{L}=-\log\sigma\left(\beta\left[(\log\pi_{\theta}(y^{+}\mid x)-\log\pi_{\theta}(y^{-}\mid x))-(\log\pi_{\mathrm{ref}}(y^{+}\mid x)-\log\pi_{\mathrm{ref}}(y^{-}\mid x))\right]\right)+\lambda_{\mathrm{sft}}\mathcal{L}_{\mathrm{sft}}$

```python
from twinkle.loss import DPOLoss

loss_fn = DPOLoss(
    loss_type='sigmoid',  # 'sigmoid', 'hinge', 'ipo', 'kto'
    beta=0.1,
    sft_weight=0.0,       # 可选的 SFT 正则化权重
    reference_free=False,
)

model.set_loss(loss_fn)
```

GKD loss $\mathcal{L}_{\mathrm{GKD}}=\frac{1}{|\mathcal{M}|}\sum_{(b,t)\in\mathcal{M}}\left[(1-\beta)D_{\mathrm{KL}}\left(p_{\theta}^{b,t}\|m^{b,t}\right)+\beta D_{\mathrm{KL}}\left(p_{\mathrm{tea}}^{b,t}\|m^{b,t}\right)\right],\quad m^{b,t}=(1-\beta)p_{\theta}^{b,t}+\beta p_{\mathrm{tea}}^{b,t}$ jsd是一种用来衡量两种概率分布差异的散度， $D_{\mathrm{KL}}(p\|q)=\sum_{v\in\mathcal{V}}p(v)\log\frac{p(v)}{q(v)}$ 不对称，在此基础上进行改进得到： $D_{\mathrm{JSD}}(p\|q) = (1-\beta)D_{\mathrm{KL}}(p\|m) + \beta D_{\mathrm{KL}}(q\|m), \quad m=(1-\beta)p+\beta q$

```python
from twinkle.loss import GKDLoss

loss_fn = GKDLoss(
    teacher_mode='full',  # 'full', 'topk_local', 'topk_remote'
    beta=0.5,             # JSD 的插值权重
    temperature=1.0,
)

model.set_loss(loss_fn)
```

GRPO loss

$A_i=\frac{R_i-\mathrm{mean}(R_1,\ldots,R_G)}{\mathrm{std}(R_1,\ldots,R_G)}$，$r_{i,t}(\theta)=\frac{\pi_{\theta}(y_{i,t}\mid x,y_{i,<t})}{\pi_{\mathrm{old}}(y_{i,t}\mid x,y_{i,<t})} =\exp\left(\log\pi_{\theta}-\log\pi_{\mathrm{old}}\right)$

$$
\mathcal{L}_{\mathrm{GRPO}} = -\frac{1}{G} \sum_{i=1}^{G} \frac{1}{|y_i|} \sum_{t=1}^{|y_i|} \left[ \min\left( r_{i,t}(\theta)A_i, \operatorname{clip}\left(r_{i,t}(\theta),1-\epsilon,1+\epsilon\right)A_i \right) - \beta D_{\mathrm{KL}}\left(\pi_{\theta}\|\pi_{\mathrm{ref}}\right) \right]
$$

```python
from twinkle.loss import GRPOLoss

loss_fn = GRPOLoss(
    clip_range=0.2,
    beta=0.01,        # KL 惩罚系数
)

model.set_loss(loss_fn)
```
