---
title: "RLSD：Self-Distilled RLVR论文阅读"
date: 2026-08-15
category: 后训练
series: paper-notes
part: 3
tags: ["RLSD", "RLVR", "OPD"]
---

本文首发于知乎：<https://zhuanlan.zhihu.com/p/2071970711342691121>

这个是京东在今年（2026年）的一篇论文，主要研究opd和rl结合方法，希望集两者之长。

rl算是后训练里面非常重要的一个方法，去年（2025年）有一系列的文章都在研究这个，grpo，dapo，gspo这些。但是他们还是存在一些问题，如grpo这样的rlvr方法有一个缺陷就是一段轨迹最终的结果只有一个标量信号

opd就弥补了这一点，这个方法强调使用一个强大的teacher model提供token level logits给student model作为学习信号，把trajectory-level的监督信号提升到了token-level

但是opd也不全是优点，它为了提升student model的性能，需要一个非常大的teacher model，并且还要求这两个模型共享一份词表，这个在实际使用中会给可拓展性造成一定影响

opsd能够缓解一下上面提到的一些问题，就是一个模型同时是teacher 和student，不同之处在于teacher模型在生成的时候提示词中会加入privileged information，比如说带着答案去解题这样。opsd同样能够带来很多性能提升，但是经过验证这样的性能提升是不稳定的，opsd方法会让model偏向一个并不可见的reference，从而导致在训练后期逐步走向崩盘。

上面这些发现不禁令人疑问：why does OPD work while OPSD fails

根本原因是opsd的教师模型的prompt不可避免地引入了privileged infomation r ，这样就导致了上面那个“不可见的reference”

针对这些方法等设计有一个比较关键的方法论（key insight）signals需要能够更新direction和magnitude，其中direction可以是稀疏的但是正确与否非常重要，而magnitude必须要尽可能的稠密，

根据上面的方法论，文章提出了RLVR with Self-Distillation (RLSD)

![](/images/zhihu/2071970711342691121/01.png)

![](/images/zhihu/2071970711342691121/02.png)

## Preliminary

GRPO通过同一个group内的归一化对均值的差来描述advantage。目标函数如下：

$$
\mathcal{L}_{\mathrm{GRPO}}(\theta) = \mathbb{E}\left[\frac{1}{G}\sum_{i=1}^{G}\frac{1}{|y^{(i)}|}\sum_{t=1}^{|y^{(i)}|}\min\!\left(\rho_t^{(i)} A^{(i)},\, \mathrm{clip}\!\left(\rho_t^{(i)}, 1-\epsilon, 1+\epsilon\right) A^{(i)}\right)\right]
$$

opd（on-policy distillation）通过让一个teacher model $\pi_{\hat{\theta}}$ 和student model在同样的输入下进行采样并进行token-level supervision。由于每次teacher model都需要使用更大更强劲的model会造成成本过高，一些研究提出了opsd（online-policy self-distillation），就是希望把teacher model换成带有额外信息的student model

最后目标函数如下：

$$
\text{Student:}\quad P_S(\cdot \mid y_{<t}) \triangleq \pi_{\theta}(\cdot \mid x, y_{<t}), \tag{3}
$$

$$
\text{OPD Teacher:}\quad P_T(\cdot \mid y_{<t}) \triangleq \pi_{\hat{\theta}}(\cdot \mid x, y_{<t}), \tag{4}
$$

$$
\text{OPSD Teacher:}\quad P_T(\cdot \mid y_{<t}) \triangleq \pi_{\theta}(\cdot \mid x, r, y_{<t}). \tag{5}
$$

$$
\mathcal{L}_{\mathrm{OP(S)D}}(\theta) = \mathbb{E}_{(x,r)\sim\mathcal{S}}\, \mathbb{E}_{\hat{y}\sim P_S(\cdot \mid x)}\left[\frac{1}{|\hat{y}|}\sum_{t=1}^{|\hat{y}|} D(P_T \parallel P_S)\right]
$$

## Methods

一个关键的证据是 $\frac{P_T(y_t)}{P_S(y_t)}$ ，这个衡量了privileged information是如何改变了模型对于每个token的belief，因为opsd中teacher 和student的差异只在这个方面

在我们的框架中， $P_T$ 和 $P_S$ 之间的 差异被用来做token-level的信用分配信号，privileged information主要影响了每个token的credit assignment的量，而不是哪些tokens需要被增强或抑制（即参数更新的方向）

### credit assignment
第一步：计算 privileged information gain

对于student已经生成的token $y_{t}$ ，分别计算 $P_T(y_t),P_S(y_t)$ ，并且定义 $\Delta_t=sg(\log P_T-\log P_S)$ ，其中sg表示stop gradient。这个值如果大于零则表示看到privileged information之后teacher 更支持这个token，为负则反之

第二步：根据回答正误构造权重，

direction-aware evidence reweighting： $w_t=\exp(sign(A)\cdot \Delta_t)=(\frac{P_T(y_t)}{P_S(y_t)})^{sign(A)}$ 。

这个是非常重要的公式，如果回答正确，A>0，那么teacher的指导是正确的，其强烈支持的token需要予以更多的奖励，teacher不太支持的token获得较少奖励

如果回答错误A<0，在错误回答中teacher不支持的token获得更多惩罚，仍然支持的token获得较轻惩罚

主要是用来确认惩罚/奖励的量的大小

第三步：clipped 信用分配

参考ppo和grpo的clip，对这一块的advantage进行裁剪

$$
\hat{A}_t = A\cdot\mathrm{clip}(w_t,\, 1-\epsilon_w,\, 1+\epsilon_w)
$$

并且得到最后的目标函数

$$
\mathcal{L}_{\mathrm{RLSD}}(\theta) = \mathbb{E}\left\{\frac{1}{G}\sum_{i=1}^{G}\frac{1}{|y^{(i)}|}\sum_{t=1}^{|y^{(i)}|}\min\!\left[w_t A^{(i)},\, \mathrm{clip}(w_t,\, 1-\epsilon_w,\, 1+\epsilon_w)\, A^{(i)}\right]\right\}
$$

## 与其他token-level advantage的方法的对比

GRPO、OPSD 和 RLSD 的参数更新形式其实可以写成同一个 policy gradient 模板，三者真正不同的地方，只是每个 token 的 advantage 怎么定义

GRPO：所有 token 使用同一个序列级 advantage，有信用分配不佳的问题

OPSD：直接用 teacher-student 差异作为 token advantage，更新的方向并不准确

OPSD：直接用 teacher-student 差异作为 token advantage

## Experiments

论文在 Qwen3-VL-8B-Instruct 上训练，使用 MMFineReason-123K，并在五个多模态推理基准上评测。平均准确率如下：

![](/images/zhihu/2071970711342691121/08.png)

![](/images/zhihu/2071970711342691121/09.png)

training dynamics如上所示，RLSD 前期上升比 GRPO 更快； 最终 reward ceiling 高于 GRPO； 没有出现 OPSD 的后期崩溃； RLSD 的 entropy 高于 GRPO；
