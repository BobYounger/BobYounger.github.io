import rss from '@astrojs/rss';
import { SITE } from '../site.config';
import { allArticles } from '../lib/articles';
import { ESSAY_CATEGORY } from '../lib/essay-crypto';

export async function GET(context: any) {
  const articles = await allArticles();
  
  return rss({
    title: SITE.title.zh,
    description: SITE.description.zh,
    site: context.site,
    items: articles.map((article) => {
      const locked = article.entry.data.category === ESSAY_CATEGORY;
      return {
        title: article.entry.data.title,
        pubDate: article.entry.data.date,
        // Essays stay in the feed as title and date only. No subtitle, excerpt, or body.
        description: locked ? '' : (article.entry.data.subtitle || ''),
        link: `/${article.lang}/articles/${article.slug}/`,
        categories: [article.entry.data.category, ...article.entry.data.tags],
      };
    }),
  });
}
