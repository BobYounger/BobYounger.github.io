---
title: "qwen3.5-attention"
date: 2026-11-15
category: 系统
tags: ["Qwen", "Attention", "SGLang"]
---

本文首发于知乎：<https://zhuanlan.zhihu.com/p/2105307928882369046>

最近有个项目是依赖qwen3.5的，需要去调研一下qwen3.5的架构，这边记录一下

qwen3.5我没有查到pdf版本的tech report，所以都是依赖Qwen和源码（主要是sglang: sglang/python/sglang/srt/models/qwen3_5.py at main · sgl-project/sglang 和 huggingface: transformers/src/transformers/models/qwen3_5 at main · huggingface/transformers 的。值得注意的 是qwen3.6，qwen3.7，qwen3.8常规版本也都是沿用的qwen3.5这个架构，分别在coding能力，agentic能力和规模上有所提升。qwen3.8-flash-next有改动，这个之后有机会继续研究。

qwen3.5用的是hybrid attention，45层gated delta net和15层gated attention。15 × [3 × (Gated DeltaNet → MoE) + 1 × (Gated Attention → MoE)]。Qwen3.5-397B-A17B的具体配置如下：

| 组件 | 配置 |
|---|---|
| Hidden Dimension | 4096 |
| Decoder Layers | 60 |
| GDN Layers | 45 |
| Full Attention Layers | 15 |
| GDN QK / V Heads | 16 / 64 |
| GDN Head Dimension | 128 |
| Full Attention Q / KV Heads | 32 / 2 |
| Full Attention Head Dimension | 256 |
| RoPE Dimension | 64 |
| MoE Experts | 512 |
| Routed Experts / Token | 10 |
| Shared Experts / Token | 1 |

这边的moe就是swiglu，感觉moe这一块应该已经定型了基本上已经不太会在架构上面做文章了。我们主要讲讲attention，分别讲讲gdn和gated attention。

## gated delta net

gdn是在linear attention的基础上进行演化的，从linear attention开始说起

### linear attention

Linear attention（线性注意力）的核心，是把历史 token 的信息累积到一个固定大小的状态矩阵里，让注意力的计算量随序列长度线性增长。

标准attention的计算是 $O = \operatorname{softmax}\left(\frac{QK^\top}{\sqrt{d}}\right)V$ ，这样的时间复杂度是O(NNd)，希望先计算KV矩阵，这样能够把计算复杂度降低到O(Ndd)。具体的计算方法如下（假定我们已经有了Q，K，V）

1. 对q，k做特征映射： $\phi(x)=\text{ELU}(x)+1$，这样能够构造一种既能表示相似度、又方便分离 Q 和 K 计算的函数，单token计算复杂度O(d)
2. 讲k，v写入累加状态： $S_t=S_{t-1}+v_t\bar{k}_t^\top;z_t=z_{t-1}+\bar{k}_t$ ，分别表示累积的历史kv（可以理解为表达kv信息的一个矩阵）和累积历史key，计算复杂度O(dd)
3. 用当前q查询状态： $n_t=S_t\bar{q}_t$ ，这样就得到一个d维向量，相当于把当前 query 与所有允许访问的历史 key 的相似度，作用到对应 value 上。计算复杂度O(dd)
4. 计算归一化因子得到输出：归一化因子 $d_t=z_t^\top\phi(q_t)$ ，这是一个标量，表示当前 query 与所有可访问 key 的相似度之和。用它除分子，就能让各个 value 对应的权重之和为 1： $o_t=\frac{n_t}{d_t+\epsilon}$ ，计算复杂度O(d)

最后有一个总的公式：
$$
o_i = \frac{ \phi(q_i)^\top \left(\sum_j \phi(k_j)v_j^\top\right) }{ \phi(q_i)^\top \left(\sum_j \phi(k_j)\right) + \epsilon }
$$

### delta net：每个key有其特定信息

考虑刚刚讲的linear attention的第二步： $S_t=S_{t-1}+v_t\bar{k}_t^\top;z_t=z_{t-1}+\bar{k}_t$，每次写入都是直接加，写入前并不检查这个 key 已经记住了什么，这样的累加很显然会造成每步信息上的缺失。但是从多维空间考虑，如果每个k都是近似正交的(Sk这一步其他k带来的信息权重基本上都是0，保留的只有k本身的信息）那么就能够比较容易地从s中提取出我们所需要的信息。

基于上面的考虑，delta net在更新S的时候是这么做的：

1. 在写入前，先用当前 key 查询已有记忆： $\hat{v}_t=S_{t-1}k_t$
2. 再计算新信息和已有记忆的差： $\delta_t=v_t-\hat{v}_t$
3. 最后只写入这个差值： $S_t = S_{t-1} + \beta_t\left(v_t - S_{t-1}k_t\right)k_t^\top$ 这边这个beta是更新强度 $\beta_t = \operatorname{sigmoid}\left(w_\beta^\top x_t + b_\beta\right)$ ，w和b是可训练参数

### gdn：清理用不到的旧key信息

上面delta net已经能够在更新的时候修改当前key方向的记忆，但是如果进行上下文切换，大量旧信息需要清理的时候，逐次定向更新的清理可能太慢了。GDN 因此增加一个衰减门 $\alpha_t$ ，主要盖顶依然是在更新S的时候：

1. 衰减旧状态 $\tilde S_t = \alpha_t S_{t-1}$
2. 读取衰减后的旧值 $\hat v_t = \tilde S_t k_t$
3. 最后做delta更新 $S_t = \tilde S_t + \beta_t\left(v_t - \tilde S_t k_t\right)k_t^\top$

最后总的更新公式就是： $S_t = \alpha_t S_{t-1}\left(I - \beta_t k_t k_t^\top\right) + \beta_t v_t k_t^\top$

这边的alpha计算公式（qwen3.5）： $\alpha_{t,h} = \exp\left( -\exp(A_{\log,h}) \operatorname{softplus}\left(w_{a,h}^\top x_t+b_h\right) \right)$ ，h表示head，A，w，b都是可学习参数

让ai做了图，来总体上看一下：

![](/images/zhihu/2105307928882369046/01.png)

## gated attention

gated attention比较简单，就是在gqa的基础上做了一个输出门控，从上面那个表里面可以看出来是16个q head共享一组kv

gated attention就是在已经计算完每个head的attention $H_h$ 之后需要concat然后计算output这个阶段，插入一个门
$$
\begin{aligned}
G_h &= \operatorname{sigmoid}(XW_{G,h}) \\
\tilde H_h &= H_h \odot G_h \\
Y &= \operatorname{Concat}(\tilde H_1,\ldots,\tilde H_m)W_O
\end{aligned}
$$
这样的目的是增加额外的非线性表达能力，这种gate其实在现在的attention中还挺常见的，另外一个就是允许attention输出接近关闭，因为确实是有当前head没啥特别有用信息的情况（这两个credit都来自于论文[2505.06708] Gated Attention for Large Language Models: Non-linearity, Sparsity, and Attention-Sink-Free）
