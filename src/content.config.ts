import { defineCollection, z } from 'astro:content';
import { glob } from 'astro/loaders';

const CATEGORY = z.enum(['后训练', '系统', '随笔']);

/**
 * One file per language: `<lang>/<slug>.md`.
 * A bilingual article is two files that share a slug.
 */
const articles = defineCollection({
  loader: glob({
    pattern: '**/*.{md,mdx}',
    base: './src/content/articles',
  }),
  schema: z.object({
    title: z.string(),
    /** Title in the other language, shown when this file is the only translation. */
    titleAlt: z.string().optional(),
    subtitle: z.string().optional(),
    date: z.coerce.date(),
    category: CATEGORY,
    series: z.string().optional(),
    part: z.number().nullable().optional(),
    tags: z.array(z.string()).default([]),
    draft: z.boolean().default(false),
  }),
});

export const collections = { articles };
