---
title: "Self-Improving Agents 笔记总结"
date: 2026-04-26
category: 后训练
tags: ["Agent", "Self-improving"]
---

本文首发于知乎：<https://zhuanlan.zhihu.com/p/2031877172567209867>

这个是看了谷雨大佬在2026年iclr cua workshop上的报告记录的一些内容,总体上来说也就是把他说的话记录下来,没有加入自己的理解(大佬完全文不加点啊我主要就是学习)

## 背景

近来 self-improving agents 越发火热,从 OpenClaw 到 Hermes Agents、Open Space,ClawHub 上排名前四的 skills 都与 self-improving 相关。

### Why Self-Improving?
- 当前局限:大多 training 仍是 passive setting(human expert 控制训练流程)→ 数据变得稀缺
- 未利用资源:大部分数据都是 undocumented data(产生于 interaction 中),没有被利用
- 核心思路:在 deployment 阶段通过 observation 和 interaction 来进行 self-improving

### What Makes Agent Self-Improve?

| 维度 | 含义 | 关键问题 |
|---|---|---|
| Proactiveness | what & when | 什么时候学什么 |
| Learning | how | 如何学 |

## 如何构建系统

构建 self-improving agent 系统需解决三个核心问题:

1. 如何表示 memory → Abstraction & Structure
2. 如何更新 memory → Reliable refinement,对各种 case 的鲁棒性和稳定性
3. 如何使用 memory → Close-loop validation(执行闭环)

## ①② Representation & Update

### 核心思想

所有方法的重点在于:把经验 compressing 成 new concepts,从所有 case 中总结出共性的 pattern。

```
abstraction ↘        ↗ reuse
                    concept
        compression ↗        ↘ generalization
```

需使用 structure 来让 agent 理解。

### 现有方案对比

| 方案 | Abstraction/Compression | Update 方式 | 主要问题 |
|---|---|---|---|
| ① Skills | 有些 abstraction/compression | 通常通过重写来 update | almost no structure |
| ② Vector Database / RAG | 无 abstraction/compression(死记硬背) | 通过 append 来 update | 缺少结构化抽象 |
| ③ 权重微调 | good compression | good reliable update over large training set | 不能持续学习,catastrophic forgetting |

### Updating Structured Memory(借鉴 Symbolic AI)

更新结构化 memory 时需考虑的关键机制:

- Override priority(覆盖优先级)
- Confidence derivation(置信度推导)
- Multi-context management(多上下文管理)

## ③ Execution with Memory

大部分 memory 都作为 prompts 来使用:

```
memory → inference → execution
              ↑           ↓
              └─── feedback
```

### 两个根本性问题
1. No guarantee(软约束) — 无法保证执行结果
2. No feedback(无法 debug 是哪一步出错)

## How & When:Proactiveness

引入一个 Meta Control:选择 System A(Observation)或 System B(Action)来进行 learning。

| System | 类比 | 学习方式 |
|---|---|---|
| System A | 监督学习 | 反馈(被动) |
| System B | RL | 探索(主动) |

这是两个 agent learning subsystem,最好有一种 Meta Strategy 来调和/博弈它们。

## 核心 Takeaway

Self-improving agent 的本质,是让 agent 在 deployment 中把交互产生的 undocumented data 通过 abstraction 与 structure 压缩成可复用的 concepts,并在使用时形成 close-loop validation,同时由 Meta Control 平衡观察(被动学习)与行动(主动探索)。
