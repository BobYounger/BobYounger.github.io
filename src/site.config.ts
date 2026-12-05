export const LANGS = ['zh', 'en'] as const;
export type Lang = typeof LANGS[number];

export const SITE = {
  title: {
    zh: '华骏扬的博客',
    en: "Junyang Hua's Blog"
  },
  description: {
    zh: 'LLM 系统与算法、智能体强化学习与后训练基础设施',
    en: 'LLM systems/algorithms, Agentic RL and post-training infrastructure'
  },
  author: {
    zh: '华骏扬',
    en: 'Junyang Hua'
  },
  email: 'hjybob@gmail.com',
  github: 'BobYounger',
  twitter: 'huajunyang2',
} as const;

export const NAV = {
  home: { zh: '首页', en: 'Home' },
  articles: { zh: '文章', en: 'Articles' },
  series: { zh: '系列', en: 'Series' },
  publications: { zh: '论文', en: 'Publications' },
  experience: { zh: '经历', en: 'Experience' },
  about: { zh: '关于', en: 'About' },
} as const;

export function t(lang: Lang) {
  return {
    articles: NAV.articles[lang],
    series: NAV.series[lang],
    publications: NAV.publications[lang],
    experience: NAV.experience[lang],
    about: NAV.about[lang],
    home: NAV.home[lang],
    article: lang === 'zh' ? '篇文章' : 'article',
    articles_n: lang === 'zh' ? '篇文章' : 'articles',
    readMore: lang === 'zh' ? '阅读全文' : 'Read more',
    published: lang === 'zh' ? '发布于' : 'Published on',
    tags: lang === 'zh' ? '标签' : 'Tags',
    category: lang === 'zh' ? '分类' : 'Category',
    part: lang === 'zh' ? '第' : 'Part',
    words: lang === 'zh' ? '字' : 'words',
    minutes: lang === 'zh' ? '分钟阅读' : 'min read',
    equations: lang === 'zh' ? '个公式' : 'equations',
    seriesArticles: lang === 'zh' ? '系列文章' : 'Series Articles',
    allArticles: lang === 'zh' ? '全部文章' : 'All Articles',
    all: lang === 'zh' ? '全部' : 'All',
    switchLang: lang === 'zh' ? 'English' : '中文',
  };
}
