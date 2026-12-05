import rss from '@astrojs/rss';
import { SITE } from '../site.config';
import { allArticles } from '../lib/articles';

export async function GET(context: any) {
  const articles = await allArticles();
  
  return rss({
    title: SITE.title.zh,
    description: SITE.description.zh,
    site: context.site,
    items: articles.map((article) => ({
      title: article.entry.data.title,
      pubDate: article.entry.data.date,
      description: article.entry.data.subtitle || '',
      link: `/${article.lang}/articles/${article.slug}/`,
      categories: [article.entry.data.category, ...article.entry.data.tags],
    })),
  });
}
