import { getCollection, type CollectionEntry } from 'astro:content';
import type { Lang } from '../site.config';
import { LANGS } from '../site.config';

export type ArticleEntry = CollectionEntry<'articles'>;

export interface Article {
  slug: string;
  lang: Lang;
  entry: ArticleEntry;
  words: number;
  minutes: number;
  eqns: number;
}

export type ResolvedArticle = Article & { langs: Lang[] };

function split(id: string): { lang: Lang; slug: string } | null {
  const [lang, ...rest] = id.split('/');
  if (!LANGS.includes(lang as Lang) || rest.length === 0) return null;
  return { lang: lang as Lang, slug: rest.join('/') };
}

/** Display math ($$, \\[\\]) plus inline math ($...$, \\(...\\)). */
export function countEquations(markdown: string): number {
  const displayDollar = markdown.match(/\$\$[\s\S]*?\$\$/g)?.length ?? 0;
  const displayBracket = markdown.match(/\\\[[\s\S]*?\\\]/g)?.length ?? 0;
  const withoutDisplay = markdown
    .replace(/\$\$[\s\S]*?\$\$/g, ' ')
    .replace(/\\\[[\s\S]*?\\\]/g, ' ');
  const inlineDollar = withoutDisplay.match(/(?<!\$)\$(?!\$)(?:\\.|[^$\n])+?\$(?!\$)/g)?.length ?? 0;
  const inlineParen = withoutDisplay.match(/\\\((?:\\.|[^\\])+?\\\)/g)?.length ?? 0;
  return displayDollar + displayBracket + inlineDollar + inlineParen;
}

function measure(markdown: string) {
  const plain = markdown
    .replace(/(^|\n)(```|~~~)[\s\S]*?\n\2/g, ' ')
    .replace(/\$\$[\s\S]*?\$\$/g, ' ')
    .replace(/\\\[[\s\S]*?\\\]/g, ' ')
    .replace(/<[^>]+>/g, ' ')
    .replace(/[#*_>|`]/g, ' ');
  const cjk = (plain.match(/[一-鿿]/g) || []).length;
  const latin = (plain.match(/[A-Za-z][A-Za-z''-]*/g) || []).length;
  const words = cjk + latin;
  return {
    words,
    eqns: countEquations(markdown),
    minutes: Math.max(1, Math.round(words / (cjk > latin ? 400 : 220))),
  };
}

let cache: Article[] | null = null;

export async function allArticles(): Promise<Article[]> {
  if (cache) return cache;
  const entries = await getCollection('articles', ({ data }) => !data.draft);
  const out: Article[] = [];
  for (const entry of entries) {
    const parts = split(entry.id);
    if (!parts) throw new Error(`article id "${entry.id}" is not <lang>/<slug>`);
    out.push({ ...parts, entry, ...measure(entry.body ?? '') });
  }
  out.sort((a, b) => b.entry.data.date.getTime() - a.entry.data.date.getTime());
  cache = out;
  return out;
}

export async function bySlug(): Promise<Map<string, Partial<Record<Lang, Article>>>> {
  const map = new Map<string, Partial<Record<Lang, Article>>>();
  for (const article of await allArticles()) {
    const bucket = map.get(article.slug) ?? {};
    bucket[article.lang] = article;
    map.set(article.slug, bucket);
  }
  return map;
}

/** One row per slug. Prefer the reader's language, otherwise the one that exists. */
export async function resolved(lang: Lang): Promise<ResolvedArticle[]> {
  const map = await bySlug();
  const out: ResolvedArticle[] = [];
  for (const [, bucket] of map) {
    const langs = LANGS.filter((item) => bucket[item]);
    const pick = bucket[lang] ?? bucket[langs[0]];
    if (pick) out.push({ ...pick, langs });
  }
  out.sort((a, b) => b.entry.data.date.getTime() - a.entry.data.date.getTime());
  return out;
}

export async function liveArticles(lang: Lang): Promise<ResolvedArticle[]> {
  return resolved(lang);
}

export async function categoryCounts(lang: Lang): Promise<Map<string, number>> {
  const counts = new Map<string, number>();
  for (const article of await liveArticles(lang)) {
    const category = article.entry.data.category;
    counts.set(category, (counts.get(category) || 0) + 1);
  }
  return counts;
}

export async function seriesCounts(): Promise<Map<string, number>> {
  const counts = new Map<string, number>();
  const seen = new Set<string>();
  for (const article of await allArticles()) {
    const series = article.entry.data.series;
    if (!series) continue;
    const key = `${series}:${article.slug}`;
    if (seen.has(key)) continue;
    seen.add(key);
    counts.set(series, (counts.get(series) || 0) + 1);
  }
  return counts;
}

export async function articlesInSeries(seriesId: string, lang: Lang): Promise<ResolvedArticle[]> {
  const articles = (await liveArticles(lang)).filter((article) => article.entry.data.series === seriesId);
  articles.sort((a, b) => {
    const partA = a.entry.data.part ?? Number.MAX_SAFE_INTEGER;
    const partB = b.entry.data.part ?? Number.MAX_SAFE_INTEGER;
    if (partA !== partB) return partA - partB;
    return a.entry.data.date.getTime() - b.entry.data.date.getTime();
  });
  return articles;
}

export function formatDate(date: Date, lang: Lang): string {
  const y = date.getFullYear();
  const m = String(date.getMonth() + 1).padStart(2, '0');
  const d = String(date.getDate()).padStart(2, '0');
  return lang === 'zh' ? `${y}.${m}.${d}` : `${y}-${m}-${d}`;
}
