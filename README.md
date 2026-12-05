# 华骏扬 / Junyang Hua

个人站点，用 [Astro](https://astro.build) 从原来的 Hexo 8.1.1 + NexT 静态页迁过来。中文是默认语言，英文在 `/en/`。

线上地址：[https://bobyounger.github.io/](https://bobyounger.github.io/)

## 本地

```bash
npm install
npm run dev
npm run build
```

`npm run build` 生成 `dist/`。GitHub Actions（`.github/workflows/deploy.yml`）在推到 `main` 之后用 `actions/deploy-pages` 发布。仓库的 Pages 来源需要设成 **GitHub Actions**，见部署说明。

## 内容

文章在 `src/content/articles/<lang>/<slug>.md`。同一 slug 的中英文是同一篇文章的两个文件。缺一种语言时，另一种语言的页面会显示已有正文，并注明缺翻译。

Front matter：

```yaml
title: ""
date: 2026-02-13
category: 随笔   # 后训练 | 系统 | 随笔
series: post-training-notes   # 可选
part: 1                       # 系列内顺序，可选
tags: []
draft: false
```

系列名称写在 `src/lib/taxonomy.ts` 的 `SERIES`。

旧 Hexo 地址会跳到新文章：

- `/2026/02/13/Introduction/` → `/zh/articles/introduction/`
- `/2026/02/13/hello-world/` → `/zh/articles/hello-world/`
- `/2026/02/23/博士二年级中期随笔/` → `/zh/articles/phd-second-year-reflection/`

配图 `fun.png` 仍在原来的路径上。

## 参考

版式和信息架构参考了 [normaluhr.github.io](https://normaluhr.github.io/zh/articles/)（源码 [NormalUhr/NormalUhr.github.io](https://github.com/NormalUhr/NormalUhr.github.io)，Apache License 2.0）。本仓库没有复制它的源码，文章列表上的日期、分类、语言、公式数、标签和系列序号是按那个站点的阅读方式自己实现的。

## 待补

见仓库里带 `TODO` 的页面，主要是论文的正式标题和链接、JoyNexus 的发表信息，以及 RoboMaster 队长的起止时间。`grpo-objective` 是一篇用来确认 KaTeX 的阅读笔记，不需要的话可以删掉它和 `post-training-notes` 系列。
