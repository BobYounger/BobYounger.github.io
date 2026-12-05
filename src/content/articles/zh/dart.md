---
title: "论文阅读2025.10.15：DART"
date: 2025-10-21
category: 后训练
series: paper-notes
part: 1
tags: ["DART", "LTL", "Diffusion"]
---

本文首发于知乎：<https://zhuanlan.zhihu.com/p/1961841621537632600>

2025 T-MECH文章《A Novel Task-Driven Diffusion-Based Policy With Affordance Learning for Generalizable Manipulation of Articulated Objects》，是中科大阚震老师团队做的工作

文章的核心贡献是提出了DART： Diffusion-based policy with AffoRdance learning and Linear temporal logic(LTL)，去解决的任务是灵巧操作（dexterous manipulation）。具体而言，主要是处理下面的问题：

Example 1：考虑一个移动机械臂，机器人需要到达厕所（目的地），找到马桶并使用灵巧手打开马桶盖

## 1. 建模

我们先把文章中的建模形式写出来，再解释一些数学语言的意义：

Problem 1：根据任务 $\varphi$ 、reward function $R_\varphi(s_0s_1...s_t)$ 给定一个labeled MDP： $\mathcal {M}_e=(S,T,A,p_e,\Pi,L,R,\gamma,\mu,\Omega,O)$ 。目标是根据LTL规范 $\varphi$ 找到一个最优策略 $\pi^*_\varphi$

### 1.1 sc-LTL和LTL progression

关于LTL的基础定义可以看youtube 的lecture：Introduction to LTL. Part 1: Basic Intuition，从中获得对alphabet $\Pi$ ,labeling function等基础概念的直观认识。

下面介绍LTL的一个子类，co-safe LTL，也被称为是sc-LTL（syntactically co-safe Linear Temporal Logic），用来判断在有限horizon下状态轨迹是否满足任务要求。使用word $\mathbf{\sigma}=\sigma_0\sigma_1...\sigma_n$ 来表达一条轨迹中各项子任务的完成状态。其中 $\sigma_i\in 2^{\Pi}$ 。通常来说使用 $\left< \mathbf{\sigma},i\right>\models\varphi$ 来表示在轨迹的第i位初满足sc-LTL规范 $\varphi$ 。简单地说，co-safe LTL就是一种能够根据有限轨迹来判定是否满足规范的一种时序逻辑子类。

在2022年的NIPS "Learning to follow instructions in text-based games"2211.04591中，LTL规范被拆解成一系列的子任务分配（be progressed along a sequence of truth assignment)。也就是使用一个操作符 prog ,其输入是LTL 规范 $\varphi$ 和当前的label $\sigma_i$ , 输出的是下一个需要去做的指令。

上面提到的LTL progression是有开源的MathieuTuli/LTL-GATA: Learning to Follow Instructions in Text-Based Games，我自己还没有复现过。

### 1.2 Labeled MDP

机器人跟环境的交互可以被建模成一个labeled MDP $\mathcal {M}_e=(S,T,A,p_e,\Pi,L,R,\gamma,\mu,\Omega,O)$ ，其中S是状态空间， $T\subseteq S$ 是最终状态， $A$ 是动作空间， $\Pi$ 表示原子命题集， $L:S\rightarrow2^\Pi$ 是labeling function， $R：S\rightarrow \mathbb{R}$ 是reward function， $\gamma\in (0,1]$ 是强化学习中的discount factor， $\mu$ 表示初始状态分布， $O: S\rightarrow\Omega$ 是能够将当前状态映射到观测空间 $\Omega$ 的一个观测函数。

与在强化学习中类似，在t时刻，机器人根据确定性策略 $\pi_e:\Omega\rightarrow A$ ,获得一个当前时刻的action $a \in A$ 。与环境交互之后，获得一个reward $r_t$ 。给定任务 $\varphi$ 之后，机器人的目标就是学习最优策略 $\pi^*(a|o)=\arg max\mathbb{E}\!\left[\sum_{k=0}^{\infty} \gamma^{k} r_{t+k} \,\bigg|\, O_t = o \right]$

### 1.3 Stochastic Differential Equation (SDE) in DM

diffsion model（DM）是 生成式AI中相当基础的部分，我之前关注的内容都是偏传统（即优化）的机器人决策，对DM了解的不太多，这篇文章也是我见过的第一篇把时序逻辑跟DM结合起来的。

前向加噪过程：

$$
dx_t=\mathbf{f}(x_t,t)dt+g(t)d\mathbf{w}_t\tag{1}
$$

这里的w就是一个布朗运动过程

反向去噪过程：

$$
d\bar{x}_t=\left[ \mathbf{f}(\bar{x}_t, t) - g^2(t) \nabla \log p_t(\bar{x}_t) \right] dt + g(t)\, d\bar{w}_t \tag{2}
$$

可以使用 $\varepsilon_\xi(\bar{x}_t,t)$ 作为 $\bar{x}_t$ 分布的评分，来近似 $\log p_t(\bar{x}_t)$ :

$$
d\bar{x}_t = \left[ \mathbf{f}(\bar{x}_t, t) - g^2(t)\,\varepsilon_\xi(\bar{x}_t, t) \right] dt + g(t)\, d\bar{w}_t
$$

## 2. 算法介绍

之前已经把问题建模出来了，下面考虑针对problem 1的解决方法。

这边先给一张文章中的framework图片（a） DART框架，由三个关键模块组成。任务表示模块：采用Transformer编码器架构对LTL指令进行编码φ，方便理解任务语义。Contact Planner：应用可供性学习来生成基于观察的可供性地图并预测 MPO。RL 模块：基于扩散的策略用于与对象交互并提高泛化性能。（b） 一系列前向噪声加法策略分布和一系列逆去噪策略分布的概述。（c） 基于扩散的政策和行动改进的pipeline。

Fig. 1。

![](/images/zhihu/1961841621537632600/01.png)

下面分别介绍各个模块。

### 2.1 特征提取（Feature Extraction）

在之前的一些端到端的工作中很多都是直接把图像作为输入。但是有很多时候图像会缺少一些必要的稀疏信息。本篇工作使用的是PointNet（PointNet: Deep Learning on Point Sets for 3D Classification and Segmentation | IEEE Conference Publication | IEEE Xplore），从3D点云中提取视觉特征 $o_{pn}$ 。由于在RL训练中很难同时训练识别这一部分的网络，因此PointNet是预训练之后再加入到框架中的。

PointNet再实际使用过程中还有一些其他的问题，例如灵巧手的手指会挡住点云、采样过程中的高内存占用会影响性能等，有一些工程化的解决方法，由于不是文章的重点就不着重介绍了。

### 2.2 基于LTL的任务表示模块（task representation module）

本部分重点介绍如何使用LTL来理解任务的语义，来梯高智能体的性能。

首先使用LTL progression来处理LTL。这边LTL progression输入是LTL 规范 $\varphi$ 和当前的label $\sigma_i$ （可以理解为当前的关键任务状态），并输出一个任务规范，来表示原指令的哪些部分还有待去执行。

![](/images/zhihu/1961841621537632600/02.png)

之后使用Transoformer对LTL规范进行编码。

![](/images/zhihu/1961841621537632600/03.png)

这一部分的流程可以表示为： $X_\varphi=(x_0,x_1,...)\rightarrow X_E=(x_0E,x_1E,...)\in \mathbb{R}^{B\times M\times D}$

值得一提的是这篇文章的framework全程没有用到传统LTL paper中常用的model checking的技术，摒弃掉了自动机和reward machine 的东西，完全使用Transformer来理解LTL规范。当然这在阚震老师之前的研究工作中就已经有过实践（Exploiting Transformer in Sparse Reward Reinforcement Learning for Interpretable Temporal Logic Motion Planning | IEEE Journals & Magazine | IEEE Xplore）（不过或许可靠性、正确性、运行速率等需要考量一下）

### 2.3 基于affordance learning的contact planner

要求机械臂打到人类水平的智能，通常要么在offline的阶段进行大量的采样，要么使用遥操作来校准位置（会增大学习成本）。这两种方法都是比较消耗人的精力的。

为了解决这个问题，文章使用了一种contact planner，能规避掉上面的麻烦操作。主要有PointNet++和actionable affordance module组成，前者从物品点云 $o^{obj}$ 中提取视觉特征，后者将视觉特征映射到能够表示每个点交互可行性（potential for successful interaction）的affordance map。在这张affordance map上选择K个分数最高的点作为MPO。

（文章使用的方法不是直接拟合接触姿势，而是将预测的五指手势转换为max-affordance point observation（MPO），来指导灵巧手和环境的交互。)

$$
o_{MP}=\frac{1}{K}\sum^K_{k=1}top_K (scores) \tag{3}
$$

这个 $o_{MP}$ 将作为RL controller的输入来引导末端执行器 $s_{eff}$ ，rl controller的reward function： $r_{MPR}=1/||o_{MP}-s_{eff}||$ ，主要用来鼓励末端执行器靠近物体，来影响智能体的决策。

在交互过程中，系统会记录每次控制中末端接触点 $s_{eff}$ ，记录真实接触点的位置 $DGT^i(s_{eff})$ ，记录对应任务成功率 $sr^{i}$ ，并使用成功率作为权重，优化contact planner

$$
\text{CP}^* = \arg\min_{\text{CP}} \sum_i sr^i \left\| \sum_{o_{\text{MP}}} \text{CP}(o_{\text{MP}} \mid o_i^{\text{obj}}) - \text{DGT}^i(s_{\text{eff}}) \right\|_2 \tag{4}
$$

总的来看，contact planner其实就是为rl提供了一系列的目标，可以把它理解为动态语义驱动的目标生成器，guidance module。

### 2.4 使用Diffusion Model 的policy

利用 DM 作为策略表示可以提高智能体的泛化性能，这在manipulation领域已经被验证可行

因此文章就提出一种diffusion-based policy without prior，不需要demonstration或者离线RL先验，能够直接在强化学习交互中在线学习扩散策略。

在扩散模型中，动作 $a_t$ 会经过一个正向加噪过程(forward diffusion):

$$
da_t=-a_tdt+\sqrt{2}dw_t\tag{5}
$$

在反向过程中要恢复出干净动作 $\hat{a}_t$ :

$$
d\tilde{a}_t=[\tilde{a}_t+2\nabla\log p_{T-t}(\tilde{a}_t)]dt+\sqrt{2}d\bar{w}_t \tag{5}
$$

其中 $\nabla\log p_{T-t}$ 表示动作分布的对数密度梯度（score) ，而它由一个神经网络（noise estimator） $\varepsilon_\xi(·)$ 来近似，这个module的loss function定义如下

$$
L_{\varepsilon}(\xi) = \int_{0}^{T} \omega(t) \underset{\bar{a}_{0} \sim \pi(\cdot | o), \bar{a}_{t} | \bar{a}_{0}}{\mathbb{E}} \left[ \left\| \xi_{\xi} \left( \bar{a}_{t}, o_{pn}, \varphi_{\theta}, o_{MP}, s_{\text{prop}}, t \right) - \nabla \log \psi_{t} \left( \bar{a}_{t} | \bar{a}_{0} \right) \right\|^{2} \right] dt \tag{6}
$$

在部署时，通过迭代的K步反向denoising，可逐步生成一系列无噪声动作 $\hat{a}_K$

$$
\hat{a}_{k+1} = \frac{1}{\sqrt{\alpha_k}} \left( \hat{a}_k - \frac{1 - \alpha_k}{\sqrt{1 - \bar{\alpha}_k}} \varepsilon_{\xi} (\hat{a}_k, \dot{o}, k) \right) + \sigma \sqrt{\frac{1 - \alpha_k}{\alpha_k}} z \tag{7}
$$

策略的更新主要涉及到两个网络：

- estimator update，上面（6)提到了
- action improvement，引入值函数对action进行梯度更新

$$
\hat{a} \leftarrow \hat{a} + \beta \nabla_{a} J(a) = \hat{a} + \beta \mathbb{E}_{(\dot{o}, a) \sim \mathcal{B}} [\nabla_{a} Q_{\omega} (\dot{o}, \hat{a})] \tag{8}
$$

其中 $\beta$ 表示学习率， $Q_\omega(o,a)$ 为引入的值函数。权重 $\omega$ 的更新如下表示：

$$
J_{Q}(\omega) = \underset{(\dot{o}, a) \sim \hat{B}}{E} \left[ \left( Q_{\omega}(\dot{o}, \hat{a}) - \left( \tilde{R}_{\varphi} + (\dot{o}', \hat{a}') \right) \right)^2 \right] \tag{9}
$$

## 3. 实验部分

使用的environment是Kami-code/dexart-release: DexArt: Benchmarking Generalizable Dexterous Manipulation with Articulated Objects, CVPR 2023

对比的baseline包括

- 上面链接的DexArt，
- 把这个DexArt加入affordance learning，形成 $DexArt_{aff}$
- Q甲醛变分策略优化（Q-weighted variational policy optimization，QVPO），wadx2019/qvpo: official implementation of QVPO
- Q分数匹配（Q-score matching，QSM），escontra/score_matching_rl: Code for the paper "Learning a Diffusion Model Policy from Rewards via Q-Score Matching"

实验在不同场景下比较了成功率和平均完成任务所需要的步数，这两个是衡量其性能的主要指标

![](/images/zhihu/1961841621537632600/04.png)

在消融实验中考察了LTL 任务语义理解和affordance learning的重要性

![](/images/zhihu/1961841621537632600/05.png)

消融实验还比较了LTL的表示方法，这一点是比较有意思的，也是其他论文里面比较少看到的，分别使用DFA，LSTM，GRU，R-GCN，Transformer（本文使用）来将LTL由数学语言转换成ltl 向量传递给之后的RL 模块，进行任务理解，最后的成果是Transformer的成功率显著高于其他

![](/images/zhihu/1961841621537632600/06.png)

此外还有其他一些实验，来验证算法稳定性、可用性、sim2real可迁移性等，不是特别有创新性就暂且不表了

## 读后感

我是做机器人任务规划博弈的，之前看到的很多论文都是使用的基于图论的传统方法来处理时序逻辑任务。从今年年中开始发现有大量的论文研究TL+learning的方法，逐步开始看发现robot must learn，尤其是决策这一块，为了增强泛用性和性能，learning是必不可少的模块，22年之前很多文章仅仅局限于mlp，而现在越来越多文章开始向计算机那边靠拢，加入注意力机制甚至扩散模型（当然本文还是更多做的是一个vla framework），在看到大量控制的文章靠造新概念、给自己加镣铐来解决问题后更意识到传统控制已死，应当紧跟潮流。

由于知识局限于时序逻辑的处理，缺少其他基础知识，阅读这篇文章确实花了我不少时间，估计也有囫囵吞枣理解不到位或者错误的地方，欢迎各位大佬批评指正
