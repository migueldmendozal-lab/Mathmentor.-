# MathMentor: 7-Day Build Roadmap

**Target window:** December 3–9, 2026  
**Working branch:** `feature/mathmentor-1b-training`  
**Deployment target:** Vercel Preview only; production remains untouched.

## Product goal

Build a capable, free, local-first all-purpose assistant that can hold natural conversations and answer questions across school subjects, university disciplines, professional fields, and everyday topics. It should answer directly, explain its reasoning, use specialist tools, and acknowledge uncertainty.

"All subjects known to humanity" is an open-ended scope, not a finite checklist. The first release should provide broad subject routing and a scalable way to add knowledge, not claim complete knowledge or perfect expert reasoning.

## Seven-day plan

### Day 1 — Conversation and answer routing <complete>

- [x] Handle common greetings, thanks, introductions, capability questions, and casual chat.
- [x] Route supported questions through built-in mathematics and physics solvers before generic generation.
- [x] Route matching questions into the curated subject libraries.
- [x] Preserve conversation context for built-in follow-up explanations.
- [x] Fix the local tutor initialization bug: the knowledge catalog and helper functions were private to one script but consumed by another.
- [x] Expose the deterministic math and physics solvers to the local AI module and built-in diagnostics.
- [x] Add 12 dependency-free automated checks and a GitHub Actions workflow.
- [x] Pass 14/14 in-app diagnostics in Chromium.
- [x] Browser-test a greeting, a solved linear equation, a curated quantum-physics answer, a contextual follow-up, and a general-knowledge answer from the actual local model.
- [x] Verify the narrow-screen layout at a 390 px viewport with no horizontal overflow.
- [x] Confirm the Vercel Preview deployment is READY.

**Day 1 verification note:** The browser test loaded the 4-bit local language model and generated a general-knowledge answer with no page errors or failed requests. The 390 px test is a viewport simulation, not a measurement on every physical Android phone. Model speed and memory use still need checking on the user's actual device during later release testing.

### Day 2 — Subject taxonomy and knowledge coverage <complete>

- [x] Establish a hierarchical catalog across 34 subject disciplines, with 759 topic entries and detailed topic records.
- [x] Extend subtopic matching so the router can recognize narrower concepts under their parent topics.
- [x] Add 935 structured subtopics across all 34 disciplines, spanning 759 detailed topic entries.
- [x] Add a 36-case subject-routing test covering all 34 disciplines and cross-topic examples.
- [x] Resolve the tested information-retrieval versus AI-evaluation routing ambiguity.
- [x] Add a broad curated set of alternate names, abbreviations, spelling variants, and learner search phrases: 1,566 alias phrases now cover all 759 topic records, with corresponding retrieval key terms.
- [x] Audit overlapping concepts and topic IDs beyond the initial 36-case test; retain legitimate cross-discipline concepts, give all 759 records globally unique discipline-aware IDs, and return ambiguity candidates for equal-strength matches rather than silently forcing one.
- [x] Validate prerequisite and learning-level metadata consistency across all 759 topic records. Topic prerequisites match the parent discipline's prerequisite guidance, and topic learning levels match the parent discipline's supported levels. These are documented as broad guidance, not a verified topic-by-topic dependency graph.
- [x] Expand the reusable knowledge-entry workflow: retain the JSON Schema, add a worked lesson template with steps, examples, misconceptions, practice, formulas, and caveats, and document authoring/review standards in `ai/knowledge-entry-authoring-guide.md`.

**Day 2 verification note:** The catalog contains 34 disciplines, 759 topic records, and 935 subtopic hints. Each topic has at least one alternate search phrase (1,566 alias phrases total). All 759 topic IDs are unique. Some phrases intentionally overlap across fields or topics; the router now reports equal-strength matches as ambiguous, and the selected subject focus can resolve them. The taxonomy and aliases are routing aids, not 759 complete lessons or 935 fully written lessons. The example knowledge entry demonstrates a reusable lesson structure, but the library still needs more independently reviewed lesson content. The local-AI GitHub checks pass 19/19 tests. Prerequisites and learning levels are structurally consistent but are not a fully validated prerequisite graph.

### Day 3 — Stronger local retrieval <complete>

- [x] Add normalized text matching, curated synonym support, and ranked retrieval across the subject taxonomy.
- [x] Handle tested paraphrases and common misspellings without relying only on exact question wording.
- [x] Return related-topic candidates and preserve equal-strength cross-discipline matches for disambiguation.
- [x] Attach retrieval metadata (matched phrase, match type, catalog source, and topic) to the answer context.
- [x] Cache the normalized taxonomy candidate index so it is prepared once after the catalog loads rather than rebuilt per question.
- [x] Use a clear taxonomy match to retry the local curated knowledge library by its canonical topic name when direct wording does not match.

**Day 3 verification note:** The GitHub Actions local-AI workflow passed syntax checking and all 24 tests (24 passed, 0 failed; test suite duration about 10.5 seconds) on commit `c82a5383ff1e037a29ec30a22c590b2f8b70b705`. Tests cover the pre-existing routing suite plus typo tolerance, curated synonym matches, related topics, cross-discipline ambiguity, and paraphrase-to-curated-entry retrieval without loading the generative model. Matching uses normalization, a small curated synonym map, ranked token evidence, and bounded edit distance; it is not embedding-based semantic search. Retrieval results are routing evidence, not proof that an answer is correct, and the catalog still does not contain a full lesson for every topic.

**Additional Day 3 regression hardening (December 3, 2026):** The first expanded negative tests exposed false subject matches from generic single-word key terms such as “messages,” “fictional,” and “dialogue.” The retrieval index now excludes low-specificity standalone key terms while keeping multiword key-term phrases and unusually specific technical words. The expanded suite passes **27/27 tests** (0 failed) on commit `403087e75236e953701b42e8ae490071e3560bdb`. This extends the Day 3 retrieval baseline; it does not claim embedding-based semantic search.

**Further Day 3 false-positive audit (December 3, 2026):** Added 11 unrelated writing and everyday-message cases. This exposed a fuzzy-match collision between “conversation” and “conservation” caused by allowing two-character edits in long words. The matcher now accepts one-character corrections for words of at least five characters; the existing “entanglemnt” typo test still passes. The expanded GitHub Actions suite passes **28/28 tests** (0 failed) on commit `50c75c01bdd27fe9b3fb25a8087e411dac2bffa5`.

### User-requested conversational expansion

- [x] Add fast, deterministic replies for common casual messages, greetings, slang, short acknowledgements, social check-ins, and simple mood statements.
- [x] Keep short small-talk replies available without downloading the local language model.
- [x] Improve the local model's instruction to respond naturally to everyday conversation and use recent chat context.
- [x] Add regression coverage for everyday messages and unrelated creative-writing prompts; all 28 local-AI tests pass.
- [ ] Verify the updated interface and conversation flow in a fresh Vercel Preview and on the user's Android device.

**Conversational scope note:** No finite list of canned responses can cover every sentence a person might type. Unrecognized messages still rely on the local generative model (SmolLM2-135M-Instruct, 4-bit ONNX), so open-ended conversation quality and speed need separate real-device testing. The current deployment API quota prevented creating a fresh preview during this run; production was not changed.

### Day 4 — Better question answering and reasoning

- [ ] Evaluate the local model on a fixed test set covering conversation, school subjects, university topics, and advanced questions.
- [ ] Improve prompts, context selection, answer checks, and unsupported-answer handling.
- [ ] Evaluate larger free local models against mobile memory, download size, speed, and answer quality before changing the default.
- [ ] Keep user messages out of paid AI APIs and undisclosed cloud inference.

### Day 5 — Specialist tools

- [ ] Improve maths and science solving with checked steps and unit handling.
- [ ] Add reusable writing, translation, summarization, coding, and research helpers.
- [ ] Add quiz, flashcard, study-note, and practice-question generation.
- [ ] Test each tool against known examples and edge cases.

### Day 6 — Personal assistant and interface

- [ ] Refine the blue, ChatGPT-inspired chat experience without copying protected branding or assets.
- [ ] Improve Android and small-screen layouts, accessibility, labels, and keyboard support.
- [ ] Polish loading, progress, error, empty, and offline states.
- [ ] Add local task and reminder records, saved notes, and chat organization.
- [ ] Add study plans and user-controlled learning preferences.
- [ ] Explain clearly when reminders only work while the app is open.

### Day 7 — Integration and release checks

- [ ] Test normal conversation, follow-ups, and representative questions from every major subject family.
- [ ] Test advanced questions, ambiguity, false premises, and unknown topics.
- [ ] Verify the app does not fabricate sources or live information.
- [ ] Verify local privacy claims, first-download messaging, and low-memory behavior.
- [ ] Test model load and response speed on a real Android device.
- [ ] Fix release-blocking errors and deploy a Vercel Preview.
- [ ] Keep production untouched unless separately authorized.

## Definition of a successful first release

- The chat responds to ordinary greetings and everyday messages.
- A recognized subject question reaches the relevant knowledge entry or specialist solver before generic generation.
- Follow-up questions use previous conversation context where available.
- Unrecognized questions receive a best-effort local-model response when the model is loaded.
- Unsupported, live, or uncertain facts are not presented as verified.
- The app explains that model size and curated knowledge coverage have limits.
- No paid AI service is required, and prompts remain on-device in the local language-model path.
- The preview passes the release test set on supported devices.

## Important technical reality

The current browser language model is SmolLM2-135M-Instruct in 4-bit ONNX format. It is small. A larger local model may improve answer quality but increases download, memory, and speed requirements, particularly on phones. More stored questions do not make a model reason better by themselves. MathMentor combines curated knowledge, retrieval, deterministic specialist tools, and a generative model; each component needs separate tests.
