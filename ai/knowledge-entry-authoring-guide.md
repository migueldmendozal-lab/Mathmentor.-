# MathMentor knowledge-entry authoring guide

This guide defines how to add reusable, reviewable lesson content to the local knowledge library. The taxonomy is a routing map; a topic appearing in the taxonomy does **not** mean that a complete lesson exists for it.

## 1. Start from the template and schema

- Copy `knowledge-entry-template.json` for each new entry.
- Validate the result against `knowledge-entry.schema.json`.
- Give each entry a stable, lowercase, hyphen-separated ID.
- Keep `field`, `topic`, and optional `subtopic` aligned with the taxonomy.
- Keep one main teaching objective per entry. Create separate entries for a definition, method, worked example, comparison, or misconception when they answer materially different needs.

## 2. Write the teaching content

- **short_answer:** answer the likely question directly in one or two sentences.
- **explanation:** explain the idea in plain language, then add the important technical detail.
- **steps:** put procedures in an order a learner can follow. State conditions and assumptions.
- **examples:** include a realistic prompt, correct answer, and enough working to make the result auditable.
- **common_misconceptions:** state a misconception fairly, then explain the correction.
- **practice_questions:** include a clear question, optional hint, answer, and difficulty level. Check the answer independently.
- **formulas:** write the expression and explain each symbol in `variables`. Include units or domain restrictions where relevant.
- **caveats:** state simplifications, exceptions, conventions, version limits, or cases where the entry should not be applied.

Do not pad an entry with generic statements just to fill fields. Empty optional arrays are preferable to invented or low-quality examples.

## 3. Metadata and learning levels

Allowed levels are `beginner`, `intermediate`, `advanced`, `university`, `graduate`, and `research`. Select only levels for which the entry's explanation is suitable; this is an audience label, not a claim that the topic is fully covered at every level.

Prerequisites should identify concepts a learner should understand before using this specific entry. The current taxonomy's topic-level prerequisite lists are inherited discipline-level guidance in many places; do not treat them as a verified dependency graph or copy them blindly into new lesson entries.

Aliases should be genuine alternate names, common abbreviations, spelling variants, and learner search phrases. Avoid broad words that cause unrelated topics to match. Key terms should include useful concept phrases and important vocabulary, not only fragments of the title.

## 4. Source and review discipline

- Add source notes for factual entries that rely on external references. Record the actual source and access date; never invent URLs, citations, authors, or publication details.
- Prefer authoritative textbooks, academic institutions, standards bodies, primary sources, and peer-reviewed literature appropriate to the subject.
- For calculations, independently verify worked answers. For scientific claims, check definitions, units, and stated assumptions.
- For law, medicine, finance, and other consequential subjects, clearly distinguish general education from individualized professional advice and include appropriate limitations.
- Use `draft` while authoring, `needs_review` when ready for checking, and `reviewed` only after a real review. A schema-valid entry is not automatically fact-checked.

## 5. Retrieval and maintenance

- Keep aliases and key terms specific enough to avoid cross-discipline collisions.
- Reuse a concept across disciplines only when it genuinely belongs in both; use a globally unique ID for each discipline-specific record.
- Update tests when adding important aliases or changing routing behavior.
- Preserve the taxonomy distinction between a topic label, a retrieval hint, and a fully written lesson.
