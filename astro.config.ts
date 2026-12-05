import { defineConfig } from 'astro/config';
import mdx from '@astrojs/mdx';
import sitemap from '@astrojs/sitemap';
import { unified } from '@astrojs/markdown-remark';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';
import rehypeSlug from 'rehype-slug';

// Old Hexo permalinks. Exact paths only, so the post image that still lives
// beside the old URL is not swallowed by the redirect.
const legacyRedirects: Record<string, string> = {
  '/2026/02/13/Introduction': '/zh/articles/introduction',
  '/2026/02/13/hello-world': '/zh/articles/hello-world',
  '/2026/02/23/博士二年级中期随笔': '/zh/articles/phd-second-year-reflection',
};

export default defineConfig({
  site: 'https://bobyounger.github.io',
  trailingSlash: 'ignore',

  i18n: {
    locales: ['zh', 'en'],
    defaultLocale: 'zh',
    routing: {
      prefixDefaultLocale: true,
      redirectToDefaultLocale: false,
    },
  },

  integrations: [
    mdx(),
    sitemap({
      i18n: {
        defaultLocale: 'zh',
        locales: { zh: 'zh-CN', en: 'en' },
      },
    }),
  ],

  markdown: {
    syntaxHighlight: 'shiki',
    shikiConfig: {
      theme: 'github-dark',
      wrap: false,
    },
    processor: unified({
      gfm: true,
      smartypants: false,
      remarkPlugins: [remarkMath],
      rehypePlugins: [
        rehypeSlug,
        [
          rehypeKatex,
          {
            strict: 'ignore',
            throwOnError: false,
            trust: true,
            output: 'html',
          },
        ],
      ],
    }),
  },

  redirects: {
    '/': '/zh/',
    ...legacyRedirects,
  },

  build: {
    format: 'directory',
  },

  devToolbar: {
    enabled: false,
  },
});
