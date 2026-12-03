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

### Day 2 — Subject taxonomy and knowledge coverage

- [x] Establish a hierarchical catalog across 34 subject disciplines, with 759 topic entries and detailed topic records.
- [x] Extend subtopic matching so the router can recognize narrower concepts under their parent topics.
- [x] Add 935 structured subtopics across all 34 disciplines, spanning 759 detailed topic entries.
- [x] Add a 36-case subject-routing test covering all 34 disciplines and cross-topic examples.
- [x] Resolve the tested information-retrieval versus AI-evaluation routing ambiguity.
- [ ] Expand high-frequency aliases and key terms across the remaining topic entries.
- [ ] Audit overlapping concepts and topic IDs across disciplines beyond the initial 36-case test.
- [ ] Review prerequisites and learning-level metadata for consistency.
- [ ] Expand reusable knowledge entries for definitions, explanations, methods, examples, misconceptions, and practice.

**Day 2 progress note:** The 935 subtopics are taxonomy and retrieval hints, not 935 fully written lessons. The generative model still handles topics without a curated lesson, and its answers need the quality evaluation scheduled for Day 4.

### Day 3 — Stronger local retrieval

- [ ] Add normalized text matching, synonym support, and ranked retrieval across subject libraries.
- [ ] Handle paraphrases and common misspellings without relying only on exact question wording.
- [ ] Add related-topic retrieval and disambiguation when several fields match.
- [ ] Keep useful metadata with curated entries so the app can identify the basis of a response.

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
