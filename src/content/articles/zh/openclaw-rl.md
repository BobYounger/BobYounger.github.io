---
title: "OpenClaw-RL"
date: 2026-05-04
category: 后训练
series: paper-notes
part: 2
tags: ["OpenClaw", "OPD", "Agent"]
---

本文首发于知乎：<https://zhuanlan.zhihu.com/p/2034404471430697263>

论文核心：使用agent交互中本来被扔掉的next-state信号，回收成在线训练信号

每个agent都生成下一状态（用户response、工具输出、terminal以及gui状态）。但是当前的agentic rl没有将其作为online learning source。因此openclaw-rl被提出来，这是一个来源于简单观察的框架：policy可以从所有的next state中学习。个人对话、终端执行、GUI交互、SWE任务和工具调用跟踪不是独立的训练问题。它们都是可以用来在相同循环中训练相同策略的交互。next state包含两种信息形式：evaluation signal和directive signal（表明action应该如何不同，并通过Hindsight-Guided On-Policy Distillation (OPD)进行恢复）

从next state中提取prompt，构建增强的teacher上下文，提供比标量奖励更加丰富的token-level directional advantage supervision。由于异步设计，模型可以实时处requests，PRM可以实时进行评估，trainer可以实时update

收集到的samples会放进基于asynchronous slime framework的RL server，其中包括：

- 环境服务器
- PRM/Judge
- Megatron（用于policy training）Nvidia-Megatron，其中的关键技术包括tensor parallel，思路是把transformer里面的矩阵乘法按列或者按行切分到多张卡上，每张卡算一部分，再用all-reduce把结果合起来。它巧妙的地方在于通过合理安排切分方式，一个transformer block只需要两次通信，通信开销比较低
- SGLang structured generation language（用于policy serving）

## Introduction

在每个action之后，agent会收到一个next-state $s_{t+1}$ 包括user reply，tool execution result， gui state transition，测试结果。我们认为next-state内含一些比较有价值的东西：对 $a_t$ 的隐式评估。但是现有的agentic rl systems没有将他们视为一种实时的在线学习资源。有两种不同的而且可以加以改进的信号形式：

- waste1：evaluative signals这一步做得好不好 → 用 PRM 抽成 scalar reward。在个人agent中这种信号能够表示user的满意度，在generative agent中这种信号提供了long-horizon task所需要的dense per-step credit。
- waste2：directive signals这一步"本来应该怎么做" → 用 Hindsight-Guided OPD 抽成 token-level advantage。除了评分之外还有指令信息，举例来说详细的swe错误跟踪通常暗示了一个具体的纠正方向。

为了解决上面的问题，提出了openclaw-rl，这是一个基于slime的完全解偶的异步框架，其中policy serving，rollout collection， PRM judging和policy training作为四个独立的循环，彼此互不依赖。

在openclaw-rl中，提供了两个优化选项：binary rl使用prm来把对话作为标量奖励；基于事后知道的在线策略蒸馏从next-state提取文本提示，构建增强的teacher context，并将基于token的定向监督蒸馏回学生模型（distills token-level directional supervision back into the student），提供标量奖励无法获得的训练信号。

### contributions
- next-state作为实时在线的learning source
- 构建openclaw-rl infrastructure
- Two complementary next-state signal recovery methods
- personal和general agent验证

## Problem Setting

每一次交互都可以被建模为一个 MDP：

$(S, A, T, r)$

其中：

- $s_t$ ：状态，表示免浓的完整对话文本环境
- $a_t$ ：action，由 $\pi_\theta$ 生成的一系列 tokens
- transition：给定 $s_t$ 和 $a_t$ 后，环境返回 user reply、reward 或其他 next-state signal
- $\pi$ ：通过 PRM 或重采样得到的 reward

依赖于 next state 的 process reward 相比于标准的 RLVR，包含更加丰富的信号。特别地，当 next state 内含明确的指令性信息时，on-policy distillation 可以将此类指令性信号转换为模型可以使用的 teacher supervision。

## Infrastructure

![](/images/zhihu/2034404471430697263/01.png)

OpenClaw-RL的核心架构原则是完全解偶。policy serving， environment hosting，PRM judging和policy training作为四个完全独立的异步循环运行，他们之间没有依赖关系

个人agent的Session-Aware 的environment server：对于个人agent来说， 运行的环境就是他的设备，这个设备通过一个confidential api连接到我们的RL server

每个api请求被分为两类：main-line turn（primary response与tool execution results）和side turn（auxiliary queries，memory organization与environment transitions）

OpenClaw-RL旨在从single-user personal agent到large-scale multi-enrironment general agents。OpenClaw-RL继承了可扩展的training infrastructure，进一步支持了多智能体设置的cloud-hosted environments，从而实现了可扩展RL训练

支持多种real world scenarios：

logging是在后台县城中进行的fire-and-forget操作，不会影响到正在进行的线程的。

## Learning from next-state Signals

![](/images/zhihu/2034404471430697263/02.png)

![](/images/zhihu/2034404471430697263/03.png)

从interaction stream中提取出next-state signals（包括个人对话，终端交互，GUI交互，SWE任务，tool-call轨迹），并将其转化为策略梯度

### Binary RL for Personal Agent

把next-state signals 评估成一个标量reward

给定response $a_t$ 和next-state $s_{t+1}$ ,一个judge model会来评价 $a_t$ 的质量 $PRM(a_t,s_{t+1})\rightarrow r\in \{+1,-1,0\}$

PRM会根据user response和tool-call results来判断每个action。会进行m次query并进行majority vote $r_{final}=\text{MajorityVote}(r_1,...,r_m)$ 。

把上面的 $r_{final}$ 作为advantage，就可以进行binary rl

$$
O_t = \frac{ \pi_\theta(a_t \mid s_t) }{ \pi_{\theta_{\text{old}}}(a_t \mid s_t) }
$$

$$
\mathcal{L} = \mathcal{L}_{\text{PPO}} + \beta_{\text{KL}}\mathcal{L}_{\text{KL}}
$$
$$
\mathcal{L}_{\text{PPO}}=-\mathbb{E}_t \left[ \min \left( O_t A_t, \text{clip}(O_t, 1-\epsilon, 1+\epsilon)A_t \right) \right]
$$
其中：

- $\epsilon = 0.2$
- $\beta_{\text{high}} = 0.28$
- $\beta_{\text{KL}} = 0.02$

因为这是一个 real-time conversational setting，所以没有像 GRPO 那样可以用于 standardization 的 group structure。

### Hindsight-Guided On-Policy Distillation for Personal Agent

把指令性 next-state signals 转换成 token-level teacher supervision。

在此之前需要先问一个问题：为什么要这样？

主要原因是 Binary RL 一段信息被压缩成 -1, 0, +1。这种评分可能不包含对中间步骤的具体改进信号。因此希望能够把 next-state signal 转换成一个 token-level training signal。

这种信号的主要来源是使用一个 textual hint 来增强 prompt。具体做法如下：

**Step 1: Hint Extraction**

使用一个 judge 模型生成一个 score 和一段 concise actionable hint。

这个 hint 以文本形式存在，score 主要表示这段文本是否足够产生 hint：

- 如果是 +1，则保留
- 如果是 -1，则不保留

**Step 2: Hint Selection and Filtering**

这一步主要就是在生成的 hint 批次中选择最长并且超过 10 个单词的 hint。
通常也是最 informative 的，作为下一步需要使用的 hint。

**Step 3: Enhanced Teacher Prompt**

把上一步选择的 hint 与之前的 user response 拼接起来，形成一个 enhanced prompt：

$$
s_{\text{enhanced}} = s_t + \text{hint}
$$

**Step 4: Token-Level Advantage**

在 OPD 中计算一个 token-level advantage：

$$
A_t = \log \pi_{\text{teacher}}(a_t \mid s_{\text{enhanced}}) - \log \pi_\theta(a_t \mid s_t)
$$

注意这里的 teacher policy 和 $\pi_\theta$ 本质上是同一个 policy 网络。这里的 advantage 不是重新生成一整段 response，而是针对之前的 policy response，判断在不同 prompt 下每个 token 的概率。

给出哪个 token 是合理的、需要被 reinforced，哪些需要被 suppressed。

### Combination of Binary RL and OPD

Binary RL 和 OPD 其实各有千秋，最好是把它们结合起来。

原文表示它们是：

complementary, not competing.

原文的方法是：

- 直接用一个线性加权的综合起来
- 使用 weighted loss function

最终形式如下：

$$
A_t = w_{\text{binary}} r_{\text{final}} + w_{\text{opd}} \left( \log \pi_{\text{teacher}}(a_t \mid s_{\text{enhanced}}) - \log \pi_\theta(a_t \mid s_t) \right)
$$
