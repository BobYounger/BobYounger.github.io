---
title: "SDAR:Self-Distilled Agentic Reinforcement Learning论文阅读"
date: 2026-08-17
category: 后训练
series: paper-notes
part: 4
tags: ["SDAR", "OPD", "GRPO"]
---

本文首发于知乎：<https://zhuanlan.zhihu.com/p/2072346592372380514>

这篇论文是美团龙猫团队的工作,重点是在把opd和rlvr的结合，但是感觉sdar这个名字其实并没有很好地表现出这个方法的特色😂个人认为一些特色在于teacher模型不像传统opd给出特别细粒度的指导，而是提供了一个token-level的门控信号，来判断每个token值得强化多少。（当然这只是我作为小菜鸟的一点拙见）

先讲讲motivation

rl的问题是奖励只在轨迹层面给出, 监督的粒度太粗了,这样就无法准确判断long trajectory里面哪些token是真正有价值的

opsd在多轮agentic rl里面存在的问题就是错误会沿着多轮交互不断放大,随着行动轮次的增加teacher提供的监督蒸馏不再可靠.

为了解决上面的着一些问题文章寄出了sdar,将opsd视作一个gated auxiliary目标, 依然把rl作为主要的optimization backbone. 用门控权重来判断每个token应该收到多强的监督信号

## Introduction

和single-turn reasoning不一样的是，multi-turn agent需要和环境进行交互，并且进行长程任务，每一轮的action还会和环境进行交互，进一步影响下一轮收到的observation

rl提供了task-level optimization（不知道为什么文章里要这么说，一般的说法都是sequence-level吧），opd/opsd提供了token-level guidance

但是opsd因为两个原因并不能很好地迁移到多轮agent training中：multi-turn instability与asymmetric trust in privileged guidance

即：

- 在多轮 Agent 任务中，student 的早期偏差会改变后续环境和上下文，使 teacher 的监督随着轮数增加而越来越不可靠。
- teacher对student对正向和负向背书可能不一致，即每个token鼓励的和反对的应该又不同的奖励权重

一些方法已经注意到了这些，大部分都是将rl作为主要的optimization backbone，把opsd作为辅助的工具

rlsd就是这样，直接使用self-divergence对token-level rl advantage进行更新。然而这种方法只是在训练初期，尤其是teacher和student差距不大的时候效果还可以（参考上右图）

![](/images/zhihu/2072346592372380514/01.png)

sdar就采用了一种不一样的方法：把opsd的loss作为一个直接的loss项加在目标函数上。采用的设计哲学是：让每个token决定其自身监督的强度

## Method
核心就是修改了objective function

![](/images/zhihu/2072346592372380514/02.png)

### problem setup

定义task description x，在第k次turn agent收到的observation是 $o_k$ ，并产生response $a_k$ ，与环境交互后agent在下一轮查看 $o_{k+1}$ 。 $a_k$ 包含的内容包括中间推理token和可执行动作token。一个response如下表述：

$$
y = (y_1,\ldots,y_T) \sim \pi_{\theta}(\cdot \mid x)
$$

在第t个token出的student context 表示为 $s_t=(x,y_{<t})$ ,teacher context表示为 $s_t^+=(x,c^+,y_{<t})$ 其中c+表示提供给teacher 的privileged training-only context，包括reference answers，一些可以使用skills或者其他的辅助信息。这些信息在eval的时候是不提供的

前面定义了 teacher 比 student 多看到一个 privileged context $c^+$ 。接下来要回答的问题就是：这个 $c^+$ 从哪里来？在本文中，它是从 SkillBank 中检索出来的一段 task-relevant skill。

对于每个新任务，系统会从 SkillRL提供的SkillBank $\mathcal{E}=\{e_1,...,e_M\}$ 中检索一段与任务相关的 skill，并将其作为 $c^+$ 加入 self-teacher 的上下文。需要注意，student 在 rollout 时看不到这段 skill，它只用于增强训练阶段的 teacher。一共测试了四种检索策略：UCB Retrieval、Keyword Matching、Full Retrieval 和 Random Retrieval。这四种方法代表不同的检索质量，主要用于研究 SDAR 对 skill retrieval 准确性的依赖程度。

### Optimization Goal

这个算法的目标是在grpo的基础之上添加一种辅助目标，总体的training objective：

$$
\mathcal{L}(\theta)=\mathcal{L}_{GRPO}(\theta)+\lambda_{SDAR}\cdot\mathcal{L}_{SDAR}(\theta)
$$
就是在grpo的基础之上加入on-policy self-distillation objective

下面先给一个grpo模块的计算。令 $m_t$ 为response mask，用于表示token t是否有效。masked token average表示为：
$$
\text{Agg}(z_{1:T})=\frac{\sum_{t=1}^{T}m_tz_t}{m_t}
$$
可以形成grpo模块的目标函数：

$$
\begin{aligned}
\mathcal{L}_{\mathrm{GRPO}}(\theta)
&= -\frac{1}{G}\sum_{i=1}^{G}\mathrm{Agg}\!\left(\min\!\left(r_t^{(i)} A^{(i)},\, \mathrm{clip}(r_t^{(i)}, 1-\epsilon, 1+\epsilon)\, A^{(i)}\right)\right) \\
&\quad + \beta\cdot\frac{1}{G}\sum_{i=1}^{G}\mathrm{Agg}\!\left(D_{\mathrm{KL}}\!\left(\pi_{\theta}(\cdot \mid s_t^{(i)}) \,\middle\|\, \pi_{\mathrm{ref}}(\cdot \mid s_t^{(i)})\right)\right),
\end{aligned}
\tag{2}
$$

下面讲讲opsd optimization。在token position t处，教师模型和学生模型使用conditional token distribution $\pi_T$ 和 $\pi_\theta$ ，每个token 的reverse KL divergence定义为：

$$
D_{\mathrm{RKL}}^{(t)} = D_{\mathrm{KL}}\!\left(\pi_{\theta}(\cdot \mid s_t) \,\middle\|\, \pi_{T}(\cdot \mid s_t^{+})\right) = \sum_{v\in\mathcal{V}}\pi_{\theta}(v \mid s_t)\log\frac{\pi_{\theta}(v \mid s_t)}{\pi_{T}(v \mid s_t^{+})}
$$

### Token-level Gating

key-idea是将privileged teacher guidance转化为一个token-level weight，同时保持rl objective不变。需要引入一个token-level gate $g_t\in [0,1]$ ，它是用来调制每个student-sampled token的opsd信号

令 $\Delta_t$ 表示detached Teacher-Student log-probability gap，即学生模型与教师模型之间的差异

$$
\Delta_t = \mathrm{sg}\!\left(\log\pi_{\theta}^{+}(y_t \mid s_t^{+}) - \log\pi_{\theta}(y_t \mid s_t)\right)
$$

令 $h_t$ 表示位置t处的student entropy

$$
h_t = -\sum_{v\in\mathcal{V}}\pi_{\theta}(v \mid s_t)\log\pi_{\theta}(v \mid s_t)
$$

文章把opsd的原始分数经过一层sigmoid函数，这样每个gate的输出都是平滑、可微、并且在（0，1）范围内。这个是比较重要的。

提供了下面三种gating strategies

1. *Entropy gating:* $g_t=\sigma(\beta h_t)$, targeting high-entropy positions where the student is most uncertain.
2. *Gap gating:* $g_t=\sigma(\beta\Delta_t)$, assigning larger weights to positive-gap tokens endorsed by the privileged teacher while attenuating negative-gap tokens.
3. *Soft-OR gating:* $g_t=\sigma\!\left(\beta[1-(1-h_t)(1-\Delta_t)]\right)$, combining student uncertainty and teacher-student gap as an alternative gating strategy.

选择上面一种gating策略，就得到了token-level loss：

$$
\ell_t^{\mathrm{SDAR}} = g_t\cdot\big(\log\pi_{\theta}^{+}(y_t \mid s_t^{+}) - \log\pi_{\theta}(y_t \mid s_t)\big), \qquad \mathcal{L}_{\mathrm{SDAR}} = \mathrm{Agg}(\ell_t^{\mathrm{SDAR}}).
$$

## Experiments

实验主要讨论几个问题：sdar是否是更强的算法？gating能否解决？高质量的skill检索是否是必须的？

实验用的模型是qwen2.5-3b-instruct、qwen2.5-7b-instruct、qwen3-1.7b-instruct，主要处理三类任务：ALFWorld（文本化具身环境，指标为任务成功率）、Search-QA（多轮调用搜索引擎，指标是答案的准确率）、Webshop（模拟购物网站中搜索、点击选择符合用户要求的商品，指标是任务成功率）。这三个是比较经典的任务数据集。

消融实验如下，主要对比gate信号选择、gate sharpness $\beta$ 、蒸馏系数 $\lambda$ 、distillation objective（rkl、fkl、jensen-shannon divergence）

![](/images/zhihu/2072346592372380514/10.png)

![](/images/zhihu/2072346592372380514/11.png)
