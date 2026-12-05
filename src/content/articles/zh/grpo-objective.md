---
title: "GRPO 目标函数笔记"
titleAlt: "Notes on the GRPO objective"
subtitle: "阅读笔记，用来确认公式排版。"
date: 2026-12-05
category: 后训练
series: post-training-notes
part: 1
tags: ["GRPO"]
---

这是一篇阅读笔记，不是研究结果。公式来自 DeepSeekMath 里的 Group Relative Policy Optimization：同一个问题采样一组回答，用组内奖励做标准化，再套进 PPO 式的裁剪目标。

对问题 \(q\) 采样 \(G\) 个回答，记第 \(i\) 个回答的奖励为 \(r_i\)。组内优势是

$$
\hat{A}_i = \frac{r_i - \operatorname{mean}(r)}{\operatorname{std}(r)}.
$$

策略比率写成

$$
\rho_i(\theta) = \frac{\pi_\theta(o_i \mid q)}{\pi_{\theta_{\mathrm{old}}}(o_i \mid q)}.
$$

裁剪之后的目标（略去 KL 项）是

$$
\mathcal{J}(\theta)
  = \mathbb{E}\left[
      \frac{1}{G}\sum_{i=1}^{G}
      \min\big(
        \rho_i(\theta)\hat{A}_i,\;
        \operatorname{clip}(\rho_i(\theta),\, 1-\epsilon,\, 1+\epsilon)\,\hat{A}_i
      \big)
    \right].
$$

组内标准化可以先写成这样：

```python
def group_advantage(rewards: list[float]) -> list[float]:
    mean = sum(rewards) / len(rewards)
    var = sum((reward - mean) ** 2 for reward in rewards) / len(rewards)
    std = var ** 0.5 or 1.0
    return [(reward - mean) / std for reward in rewards]
```
