import type { Lang } from '../site.config';

export const CATEGORIES = {
  后训练: { zh: '后训练', en: 'Post-training', slug: 'post-training' },
  系统: { zh: '系统', en: 'Systems', slug: 'systems' },
  随笔: { zh: '随笔', en: 'Essays', slug: 'essays' },
} as const;

export type CategoryKey = keyof typeof CATEGORIES;

export function getCategoryLabel(category: string, lang: Lang): string {
  const cat = CATEGORIES[category as CategoryKey];
  return cat ? cat[lang] : category;
}

export function categoryBySlug(slug: string): CategoryKey | undefined {
  return (Object.keys(CATEGORIES) as CategoryKey[]).find((key) => CATEGORIES[key].slug === slug);
}

export interface SeriesInfo {
  id: string;
  title: { zh: string; en: string };
  description: { zh: string; en: string };
}

export const SERIES: SeriesInfo[] = [
  {
    id: 'post-training-notes',
    title: { zh: '后训练笔记', en: 'Post-training notes' },
    description: {
      zh: '阅读和推导笔记，不是论文。',
      en: 'Reading notes and short derivations, not papers.',
    },
  },
  {
    id: 'sglang-notes',
    title: { zh: 'sglang 学习笔记', en: 'SGLang notes' },
    description: {
      zh: '用 SGLang 做推理时的记录。',
      en: 'Notes from serving models with SGLang.',
    },
  },
  {
    id: 'paper-notes',
    title: { zh: '论文阅读', en: 'Paper notes' },
    description: {
      zh: '读论文时的记录。',
      en: 'Notes from reading papers.',
    },
  },
];

export function seriesById(id: string): SeriesInfo {
  return (
    SERIES.find((series) => series.id === id) ?? {
      id,
      title: { zh: id, en: id },
      description: { zh: '', en: '' },
    }
  );
}
