---
title: "Notes on the GRPO objective"
titleAlt: "GRPO 目标函数笔记"
subtitle: "A reading note, also a check that math renders."
date: 2026-12-05
category: 后训练
series: post-training-notes
part: 1
tags: ["GRPO"]
---

This is a reading note, not a research result. The objective is Group Relative Policy Optimization from DeepSeekMath: sample a group of answers for one question, normalize the rewards inside the group, and drop that advantage into a PPO-style clipped objective.

For a question \(q\), sample \(G\) answers and write \(r_i\) for the reward of answer \(i\). The group advantage is

$$
\hat{A}_i = \frac{r_i - \operatorname{mean}(r)}{\operatorname{std}(r)}.
$$

The probability ratio is

$$
\rho_i(\theta) = \frac{\pi_\theta(o_i \mid q)}{\pi_{\theta_{\mathrm{old}}}(o_i \mid q)}.
$$

Ignoring the KL term, the clipped objective is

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

The normalization itself is short:

```python
def group_advantage(rewards: list[float]) -> list[float]:
    mean = sum(rewards) / len(rewards)
    var = sum((reward - mean) ** 2 for reward in rewards) / len(rewards)
    std = var ** 0.5 or 1.0
    return [(reward - mean) / std for reward in rewards]
```
