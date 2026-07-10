import { defineCollection, z } from 'astro:content';
import { glob } from 'astro/loaders';

/**
 * The "modules" collection: one MDX file per statistical method.
 * Frontmatter is validated against this schema at build time.
 */
const modules = defineCollection({
  loader: glob({ pattern: '**/*.mdx', base: './src/content/modules' }),
  schema: z.object({
    title: z.string(),
    slug: z.string(),
    // Doubles as the <meta name="description"> — kept short for SEO.
    description: z.string().max(160),
    // 1 foundations · 2 core · 3 advanced · 4 frontier
    difficulty: z.number().int().min(1).max(4),
    tags: z.array(z.string()),
    // Component name in src/components/sims/ (documentation; the MDX imports it).
    sim: z.string(),
    // Roles the module exposes to DataUpload column mapping; omit if no upload.
    column_roles: z.array(z.string()).optional(),
    status: z.enum(['draft', 'review', 'live']),
    updated: z.coerce.date(),
    // Attribution for the verbatim Wikipedia excerpt (CC BY-SA 4.0).
    wikipedia: z.object({
      // Article title as displayed.
      title: z.string(),
      // Canonical article URL.
      url: z.string().url(),
      // Permalink to the specific revision the excerpt was taken from.
      revision_url: z.string().url(),
    }),
    // The single search phrase this page targets (title + H1 + meta).
    search_phrase: z.string(),
  }),
});

export const collections = { modules };
