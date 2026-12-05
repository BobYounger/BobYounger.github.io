---
title: "训练 Recipe"
date: 2026-10-16
category: 后训练
tags: ["SFT", "DPO", "RL", "Recipe"]
---

本文首发于知乎：<https://zhuanlan.zhihu.com/p/2094464898097066039>

看之前一个回答

里面提到的训练recipe，感觉有很多方法，比较杂，自己之前在这方面了解到也不多，跟ai一起整理了一下这个recipe手册，主要是参考的一些tech report和blog，或许能够有所帮助，不过还是绝知此事要躬行。

另外这边就默认都知道公式了，不放算法公式了

正常训练一般先从一组日志信号出发，先判断是数据、实现、优化、目标还是系统瓶颈，再选择改动。重点是建立“现象 → 验证 → 调整 → 复评”的闭环。单条曲线的升降通常不足以诊断，更不能把所有问题都归结为学习率。

## 先扫哪些超参数

| 阶段 | 优先调整 | 随后再研究 |
|---|---|---|
| 预训练 与 CPT | 数据配比；峰值LR与warmup；global batch tokens；训练token预算；衰减尾段 | Adam beta2与epsilon；weight decay；clip阈值；长上下文设置；MoE路由 |
| SFT | 有效监督token；LR；训练轮数；示范数据混合；长度与截断 | LoRA target modules与rank；alpha；dropout；正则化 |
| DPO | 偏好对质量；LR与步数；beta；reference；loss type与长度归一化 | SFT混合损失；噪声建模；新一轮偏好数据 |
| 推理 RL | reward正确性；问题难度；LR；rollout复用；每题生成数；长度 | clip上下界；KL；熵正则；reward标准化；异步与采样校正 |

## 建议的诊断顺序

先检查chat template、loss mask、reward和数据采样；再检查LR、梯度（grad_norm）与实际参数更新；

TRL 中的训练与验证损失通常对应 train/loss 和 eval/loss；verl 的 RL 策略损失常见为 actor/pg_loss，验证指标则取决于评测实现。输出熵可查看 TRL 的 train/entropy 或 verl 的 actor/entropy，结合任务正确率与重复输出情况判断探索是否充分。回答长度可查看 train/completions/mean_length 或 response_length/mean，同时关注长度截断或触顶比例 train/completions/clipped_ratio、response_length/clip_ratio。需要区分的是，策略优化裁剪比例对应 train/clip_ratio/region_mean 或 actor/pg_clipfrac，用于辅助判断更新幅度，与回答长度截断含义不同。策略相对冻结 reference 的偏移可查看 TRL 的 train/kl，或 verl 中按配置记录的 actor/kl_loss、actor/reward_kl_penalty；相对采样旧策略的变化则可关注 verl 的 actor/ppo_kl。此外，TRL 的 train/frac_reward_zero_std 可用于观察组内奖励无差异的比例，帮助发现缺乏相对优势信号的问题，verl 中可能需要额外统计。

然后研究数据覆盖（训练样本覆盖情况）、训练预算（已经训练了多少步、处理了多少 token、消耗了多少时间）和目标偏差；

最后处理吞吐与并行配置。遇到非有限数值、奖励实现错误或严重数据重复，应先修正这些问题。只不过这个和infra可能相关程度更大一些

### 读曲线时保留三个比较轴：step、token、time

按optimizer step、已见有效token和消耗时间比较。

扩batch会改变每步信息量；延长回答会改变RL成本；改loss reduction会改变梯度尺度。同一个step数或同一个loss数值，可能已经不是等预算、等目标的比较。

## 1 预训练

### 现象对应调整策略

| 现象 | 先核对什么 | 验证后如何调整 |
|---|---|---|
| 开头频繁spike 或发散 | 实际LR与warmup；裁剪前梯度；数值精度；异常batch | 先以0.3至0.5倍LR做短跑；若只发生在升温段 再延长warmup |
| 中途偶发尖峰 随后恢复 | 该批数据来源与长度；恢复后验证损失是否回到原轨迹 | 保留batch ID做重放；修复可重复的数据问题 无须因一个尖峰改全局配方 |
| train loss降 验证不降 | 数据重复、采样权重与resume位置；固定分领域验证集 | 先修采样或去重；再试增加有效新数据、减少重复训练与调整配比 |
| 目标领域改善 通用能力下降 | 目标域与通用域独立loss和benchmark | 增加通用replay；减小领域权重或CPT预算；比较较小LR |
| train与val都平台 | LR是否已接近0；实际更新量；数据质量与独特token覆盖 | 先做LR与短衰减对照；有效更新正常再换数据或增加预算 |
| 恢复训练后曲线突变 | weights、optimizer、scheduler、RNG、数据游标是否配套 | 先恢复一致状态；不能仅加载weights就视为精确续训 |

稳定性与spike排查参考训练Playbook。数据重复、optimizer精度和恢复状态的重要性，见Google的2026年复现案例。 &#91;1&#93; &#91;11&#93;

### 至少需要记录哪些指标

记录主交叉熵CE与辅助loss；固定总体和分领域validation CE；LR；裁剪前grad_norm与被裁剪频率；有效loss token数与每步token；独特文档覆盖和重复率；step time、tokens/s/device、显存峰值。PPL仅在tokenizer、数据和mask一致时才适合直接比较。

CPT尤其需要保留通用验证集。混合数据的总体loss可能被配比变化“改善”，所以应把固定领域的曲线分别画出来。模型权重使用bf16，并不代表optimizer的moment状态也应无差别降到bf16。

### 2026年复盘 Olmo 3 7B

Google在9月24日发布的复现从Olmo 3的step-0权重训练。数据加载器重复分片使部分样本反复出现，train loss更低，held-out与下游却未改善。它们同时检查C4、多领域PPL和8项benchmark。中训练后MMLU 5-shot为64.8%，Ai2对照为65.0%。这支持用独立验证识别“看起来更好”的训练曲线。 &#91;1&#93;

## 2 SFT

### 先确认模型实际学到了哪些Token

优先抽取token化后的样本，显示哪些位置参与loss，检查assistant回答是否被截断、EOS是否正确、工具结果是否应参与监督。TRL可用assistant_only_loss等选项控制监督范围，但需要模板支持。 &#91;5&#93;

| 可调项 | 什么情况下调整 | 怎么做小实验 |
|---|---|---|
| LR 与训练时长 | 验证变差或通用能力掉分；或训练验证同时不动 | 围绕可信LR扫0.3、1、3倍；比较较早checkpoint；固定有效训练token |
| 数据混合与replay | 目标技能提高 通用回答、代码或拒答退步 | 只改变一类数据权重 保持验证集与训练预算一致 |
| max length与packing | 长回答被截断；大量padding；有效监督token偏少 | 看长度分位数与被截断监督比例；再调长度、packing和batch |
| LoRA target modules | attention-only效果不足 且数据和LR已核对 | 对照all-linear或覆盖MLP；模型特定模块需确认可训练 |
| LoRA rank与alpha | 训练与验证均落后可信FullFT基线 | 例如扫16、32、64；固定缩放约定 并复查各rank的LR |
| dropout 与weight decay | 重复数据上的过拟合已确认 | 优先清洗、减少轮数；再做小幅正则对照 而非一次全加 |

### 根据组合信号作判断

train loss下降、validation loss上升，且任务分数下降，支持过拟合或分布不匹配。train和val都不动时，先看有效监督token、梯度和参数更新；只有这些正常，才支持继续扫描LR或研究容量。若token accuracy上升而生成任务不升，还要检查格式记忆、答案长度和teacher forcing与实际生成的差异。

### 重点日志

每次更新记录loss、learning_rate、grad_norm与有效监督token；固定间隔记录validation loss、生成式任务分数、通用能力回退、格式正确率和输出长度。mean_token_accuracy是局部token预测指标，不等于任务成功率。TRL的grad_norm指裁剪前L2范数。 &#91;5&#93;

### LoRA的学习率

这个也是老生常谈了，在这里指一下出处。原文没有细究理论，更多还是经验（之后学习一下苏神的文章吧qaq）

Thinking Machines在Llama 3与Qwen3上的研究发现，其设置下LoRA适宜LR约为FullFT的10倍；attention-only也可能落后于覆盖更多矩阵。该研究用Tülu 3与OpenThoughts3数据及log-loss评估，不是单一聊天榜分数。“10倍”适合形成实验假设，不能当所有LoRA参数化的默认规则。 &#91;4&#93;

## 3 DPO偏好优化

### 高优先级检查的四项内容

偏好对是否真的有质量差异；reference是否与目标起点一致；chosen与rejected是否使用相同模板；loss是否按回答长度归一化。数据来源或loss定义变化后，需要重新扫LR与beta。

| 现象 | 需要联看 | 优先调整 |
|---|---|---|
| DPO loss降 但真实胜率不升 | held-out偏好准确率；chosen NLL；生成长度；独立judge | 检查偏好对、长度与风格捷径；缩短训练或降LR；必要时重建数据 |
| margin不断变大 chosen质量却下降 | chosen与rejected的log-prob分别变化；通用验证 | 不能只追margin；比较较早checkpoint 或加入经过消融的SFT保持项 |
| 相对reference漂移过快 | 验证任务；长度；与reference差异；LR与更新量 | 先减LR或步数；确认标准DPO定义后 再围绕beta做双侧搜索 |
| 偏好准确率早早接近100% | 是train还是held-out；偏好对是否太容易；分领域生成效果 | 排除泄漏与过拟合；增加有区分度且标注可靠的偏好对 |

### 日志到底表示什么

rewards/accuracies统计chosen隐式reward高于rejected的比例；rewards/margins是二者差值。这里的reward源于策略与reference的概率比，不是一个独立验证器测得的任务质量。同步查看logps/chosen、logps/rejected以及held-out生成评测。 &#91;6&#93;

### Beta不能靠一个方向口令调

标准DPO中较大的beta对应更强的reference约束，但它同时改变优化梯度与饱和区间。长度归一化、不同loss类型也会改变尺度。因此，漂移问题可以先降低LR和训练步数，再用0.5β₀、β₀、2β₀作对照，按实际泛化与漂移选值。DPO的beta与RL中显式KL系数不能按数值互相照搬。 &#91;6&#93;

### 建议保留的评测

保存训练与验证偏好准确率、margin、chosen验证NLL、输出长度和相对SFT checkpoint的实际胜率。judge、参考回答和长度预算固定；同时保留正确性与能力回退检查。若长答案更容易被judge偏好，应补充长度控制与人工抽查。

## 4 推理RL有哪些超参数

以GRPO类方法为例，需要同时管理探索、有效奖励信号、更新幅度与计算预算。建议先让reward和最简单的同步训练稳定，再扩大rollout复用、异步程度或长推理预算。

| 旋钮 | 影响什么 | 调整时要一起看 |
|---|---|---|
| actor LR | 每次策略更新幅度 | eval正确率；裁剪；old-policy差异；熵与长度 |
| num_iterations 或 PPO epochs | 同一批rollout被更新多少次 | 复用越多 越要看策略漂移和样本过时程度 |
| 每题生成数G 与问题数B | 组内比较与问题覆盖 轨迹数约为B×G | G可试4、8、16；固定总预算会减少问题覆盖 |
| temperature 与top_p | 采样多样性与正确轨迹出现机会 | 多样性、组内奖励差异与正确率 不能只追熵 |
| max completion length | 是否截断与生成成本 | 截断比例；成功与失败样本长度；每题生成成本 |
| clip上下界 | 新旧策略ratio的允许范围 | 上下边界触发比例；epoch；LR；策略漂移 |
| KL系数 与熵系数 | 对reference约束与探索正则 | 任务收益和能力回退；实际熵；不能盲目都加大 |
| reward权重与标准化 | 优化目标及不同组的梯度尺度 | 每个reward分量；组内方差；advantage；真实成功率 |

具体字段随版本不同。TRL与verl的默认值、损失聚合和KL开关不完全相同；应保存完整resolved config及代码版本。 &#91;7&#93; &#91;9&#93;

### 较新的公开消融 Qwen2.5 Math 1.5B

2026年2月的作者实验在MATH validation子集上比较LR：1e-4出现长度尖峰与熵接近0，1e-5至3e-5较稳定；重复使用rollout过多也会坍塌。最佳组合约75% reward accuracy。该评估受格式影响，基模型换成question-only提示时初始分数明显更高，因此不能将“约3%到75%”全归为推理能力提升，也不能移植3e-5到任意RL训练。 &#91;3&#93;

### 每个指标都不是越大或越小越好

熵缓慢下降并伴随验证正确率提高，可能是正常收敛；clip接近0也可能来自一次更新或新旧策略本来相同。判断不学习或坍塌，需要同时看到任务分数、有效advantage、梯度、更新量和输出样本。

## 5 推理RL出现问题怎样处理

| 组合信号 | 优先验证 | 建议的第一轮调整 |
|---|---|---|
| reward涨 独立eval不涨 | reward分量和真实成功率是否脱钩；抽样检查刷分行为 | 修验证器和奖励捷径；重配reward权重；用独立测试验证 |
| 熵陡降 重复输出 eval掉 | 是否同时出现策略漂移、过度复用、模板或采样变化 | 回到健康checkpoint；降LR；减少复用；再试温度或熵正则 |
| 生成越来越长 正确率不升 | 是否奖励长度；未结束与截断率；失败回答长度 | 先修奖励；核对loss聚合；有限试更长预算 不直接无限放宽 |
| 大量组内reward完全相同 | 分开统计全对、全错、解析失败；文本不同不代表奖励不同 | 全错先修判分或换适中难度；全对换更难题；必要时试动态采样 |
| clip高 old-policy差异上升 | rollout是否陈旧；新旧权重、模板与log-prob是否匹配 | 先减LR或复用轮数；检查权重同步与采样校正 再研究clip范围 |
| KL升高且通用能力退步 | 这是对old policy还是frozen reference的KL；验证任务是否固定 | 前者先控制更新和过时；后者才研究reference KL约束及任务数据混合 |
| 截断多 参与loss的轨迹少 | 是否mask掉截断回答；有效训练token；EOS与长度分位数 | 调整长度预算或题目难度；修终止条件；重新核对有效batch |

表中为诊断建议。组内无奖励差异时，基于减去组均值的advantage为0，策略梯度信号会消失；有KL或熵正则时仍可能发生其他更新。动态采样需监控被过滤的问题和额外生成成本。 &#91;7&#93; &#91;10&#93;

### 不要混淆三个不同对象

第一是当前训练策略相对采样时旧策略的变化；第二是当前策略相对冻结reference的变化；第三是推理引擎和训练引擎对同一权重、同一token的log-prob不一致。前两者是训练动态，第三种可能来自精度、实现或同步问题，不能仅靠调KL解决。verl提供专门的rollout correction处理分布不匹配与过时采样。 &#91;8&#93; &#91;9&#93;

### 两个Clip字段含义不同

TRL的completions/clipped_ratio表示回答被长度限制截断的比例；clip_ratio/region_mean表示策略ratio触及优化裁剪区间的比例。前者先检查生成长度和EOS，后者先检查LR、更新轮数与策略分布。 &#91;7&#93;

## 6 日志仪表盘至少保留什么

建议把“有效性、稳定性、成本、数据与样本”分开显示。下面的语义比具体字段名更重要；带英文键的部分采用当前TRL命名，其余是建议自行补记的指标。

| 面板 | 关键指标 | 怎么看 |
|---|---|---|
| 预训练 CPT | train CE；固定分领域val CE；benchmark；独特文档覆盖；重复率 | 主损失与泛化是否同向；不要被新数据混合改变的平均值误导 |
| 通用优化 | LR；裁剪前grad_norm；裁剪频率；参数更新相对权重的范数；NaN/Inf | 联看趋势与具体异常batch；梯度范数没有跨模型通用警戒值 |
| SFT | loss；mean_token_accuracy；有效监督token；val loss；生成任务分数 | 监督范围是否正确；token预测改善是否转成实际生成能力 |
| DPO | rewards/accuracies；rewards/margins；chosen与rejected logps；真实胜率 | 隐式偏好指标不能单独代表生成质量；保留SFT阶段对照 |
| RL 奖励与探索 | 独立eval；各reward分量；entropy；frac_reward_zero_std；全对组与全错组 | 总reward、可学习组和正确率是否一起改善 |
| RL 长度与更新 | 长度p50/p95；截断率；ratio裁剪；old-policy差异；reference KL；采样引擎差异 | 确认是在生成、更新还是数值链路出现变化 |
| 系统成本 | 有效tokens/s/device；step p50/p95；显存峰值；生成、更新、数据等待耗时 | 慢在rollout就先优化生成；慢在训练再看microbatch和并行 |

字段语义依据TRL与verl文档。注意GRPO loss的绝对值可能因advantage标准化与loss type而变化，不能当SFT交叉熵一样追求持续下降。 &#91;5&#93; &#91;6&#93; &#91;7&#93; &#91;8&#93;

### 必须保存样本

每次验证固定一组prompt、生成与reward分解，并补充随机样本。异常step关联数据ID、模板版本和checkpoint。只看平均数，很难分辨模型学会了推理、学会了格式，还是发现了奖励漏洞。

### 建议的实验节奏

先跑可信基线；在相同数据、有效token预算和评测条件下，做LR的0.3、1、3倍短对照。选稳定区间后，再调数据、batch、训练时长或RL复用。不要把多个不同loss定义的梯度范数直接比较。频率可以先按总预算的固定比例设定，异常期加密记录；最终用独立测试和成本共同选版本。

## 7 MoE训练的额外信号与近期案例

### MoE需要单独监控路由

除主loss外，应记录每层每个expert的token负载、最大相对超载、低利用expert比例、路由辅助loss及其加权贡献；采用capacity限制时再看丢token率。专家负载统计与生成token熵属于不同对象，不应混在一起。

### 2026年Trinity的实际排障

Trinity Large从头训练400B总参数、每token激活13B。报告描述MaxVio上升、expert坍塌，loss与评测一起平台。仅降LR等改动未根治；团队后来同时调整路由平衡、精度等多项设置才稳定，因而不能把效果归因给某一项。最终Base的MMLU 5-shot为82.58，Minerva MATH500为65.20。 &#91;2&#93;

这个案例说明，MoE训练里“loss不降”还可能是路由问题。处理顺序是确认负载与数值链路，再围绕balance系数或更新速度做受控对照；不能仅凭主loss给全部专家统一加大学习率。

### 优化器和精度也是配方的一部分

AdamW与Muon的更新规则、适用参数组和数值尺度不同。若换优化器，先采用对应模型已验证的参数组与缩放约定，再扫描LR和batch；仅把优化器名字换掉并保留其他参数，不能算等价实验。对FP8等优化，应同时比较logits、梯度、主loss和独立验证。

### 三个独立诊断例子

| 观察 | 较合理的下一步 | 单看该信号无法得出的结论 |
|---|---|---|
| train loss突然更漂亮 | 核查独立验证、重复率和数据游标 | 模型泛化一定提高 |
| RL entropy下降 | 联看正确率、重复率、模板与输出长度 | 一定发生坍塌 |
| MoE aux loss变小 | 查看各expert负载与主任务质量 | 专家一定学得更好 |

## 资料来源

&#91;1&#93; Google Developers — Reproducing Olmo 3 7B Pre-training in MaxText — 2026-09-24（重点：数据重复、optimizer状态精度、续训状态，以及held-out评测。）
&#91;2&#93; Arcee AI 作者团队 — Arcee Trinity Large Technical Report — 2026-02-19（重点：第6节MoE路由故障；多项联合修复没有单因素因果归因。）
&#91;3&#93; Aayush Garg — GRPO Building Intuition Through Ablation Studies — 2026-02-26（重点：LR与rollout复用消融；基础分数受模板和奖励格式影响。）
&#91;4&#93; Thinking Machines Lab — LoRA Without Regret — 2025-09-29
&#91;5&#93; Hugging Face TRL — SFT Trainer 参数与日志 — 文档核对 2026-10-16
&#91;6&#93; Hugging Face TRL — DPO Trainer 损失 超参数与日志 — 文档核对 2026-10-16
&#91;7&#93; Hugging Face TRL — GRPO Trainer 参数 损失与日志 — 文档核对 2026-10-16
&#91;8&#93; verl — Rollout Correction — 文档核对 2026-10-16
&#91;9&#93; verl — Config Explanation — 文档核对 2026-10-16
&#91;10&#93; verl — DAPO Recipe — 文档核对 2026-10-16
&#91;11&#93; Hugging Face TB — The Smol Training Playbook 训练稳定性章节 — 2025
(Source link URLs were not captured; only the displayed text.)
