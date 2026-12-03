# MathMentor: 8-Day Build Roadmap

**Target window:** December 3–10, 2026  
**Working branch:** `feature/mathmentor-1b-training`  
**Deployment target:** Vercel Preview only; production remains untouched.

## Product goal

Build a capable, free, local-first all-purpose assistant that can hold natural conversations and answer questions across school subjects, university disciplines, professional fields, and everyday topics. It must answer questions directly, support advanced questions where reliable knowledge is available, explain its reasoning, use specialist tools, and acknowledge uncertainty.

"All subjects known to humanity" is an open-ended scope, not a finite checklist. The first release should provide broad subject routing and a scalable way to add knowledge, not claim complete knowledge or perfect expert reasoning.

## Eight-day plan

### Day 1 — Conversation and answer routing
- [x] Handle common greetings, thanks, introductions, capability questions, and casual chat.
- [x] Route supported questions through built-in mathematics and physics solvers before the small language model.
- [x] Route matching questions into the existing curated subject libraries.
- [x] Preserve conversation context for built-in follow-up explanations.
- [x] Fix the chat feedback path so it does not depend on an undefined cloud-state variable.
- [x] Document the current model limits and local-first behavior.

### Day 2 — Subject taxonomy and knowledge coverage
- [ ] Create a hierarchical catalog of academic, university, professional, creative, and practical disciplines.
- [ ] Organize every subject into fields, topics, subtopics, key terms, prerequisites, and learning levels.
- [ ] Expand reusable knowledge-entry schemas for definitions, explanations, methods, examples, misconceptions, and practice.
- [ ] Prioritize high-frequency cross-disciplinary concepts and common question forms.

### Day 3 — Stronger local retrieval
- [ ] Add normalized text matching, synonym support, and ranked retrieval across all subject libraries.
- [ ] Handle paraphrases and misspellings without depending on exact question wording.
- [ ] Add related-topic retrieval and disambiguation when several fields match.
- [ ] Keep metadata with curated entries so the app can identify the basis of a response.

### Day 4 — Better question answering and reasoning
- [ ] Evaluate the local model on a fixed test set covering conversation, school subjects, university topics, and advanced questions.
- [ ] Improve prompts, context selection, answer checks, and unsupported-answer handling.
- [ ] Evaluate possible larger free local models against mobile memory, download size, speed, and quality before changing the default.
- [ ] Do not introduce a paid API or silently send user messages to a cloud provider.

### Day 5 — Specialist tools
- [ ] Improve math and science solving paths with checked steps and unit handling.
- [ ] Add reusable writing, translation, summarization, coding, and research helpers.
- [ ] Add quiz, flashcard, study-note, and practice-question generation.
- [ ] Test each tool against known examples and edge cases.

### Day 6 — Personal assistant features
- [ ] Add local task and reminder records.
- [ ] Add conversation context controls, saved notes, and chat organization.
- [ ] Add study plans and user-controlled learning preferences.
- [ ] Test notification behavior on supported browsers; clearly explain when a reminder only works while the app is open.

### Day 7 — Interface and accessibility
- [ ] Refine the blue, ChatGPT-inspired chat experience without copying protected branding or assets.
- [ ] Improve Android and small-screen layouts.
- [ ] Polish loading, progress, error, empty, and offline states.
- [ ] Add accessible labels, keyboard support, and readable response formatting.

### Day 8 — Integration and release checks
- [ ] Test normal conversation and follow-up questions.
- [ ] Test representative questions from every major subject family.
- [ ] Test advanced questions, ambiguity, false premises, and unknown topics.
- [ ] Verify the app does not fabricate sources or live information.
- [ ] Verify local privacy claims, first-download messaging, and low-memory behavior.
- [ ] Fix release-blocking errors and deploy a Vercel Preview.
- [ ] Keep production untouched unless separately authorized.

## Definition of a successful first release

- The chat responds to ordinary greetings and everyday messages.
- A recognized subject question reaches the relevant knowledge entry or specialist solver before generic generation.
- Follow-up questions use the previous conversation where available.
- Unrecognized questions still receive a best-effort local model response when the model is loaded.
- Unsupported, live, or uncertain facts are not presented as verified.
- The app explains that its model and knowledge coverage have limits.
- No paid AI service is required, and prompts remain on-device in the local model path.
- The preview passes the release test set on a supported device.

## Important technical reality

The existing 135M-parameter browser model is small. A larger local model may improve answer quality but increases download, memory, and speed requirements, particularly on phones. More stored questions do not make a model reason better by themselves. The project combines curated knowledge, retrieval, deterministic specialist tools, and a generative model; all components need separate tests.
