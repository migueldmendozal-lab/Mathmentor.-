# MathMentor: Rapid Local-First MVP Plan

**Accelerated MVP target:** December 4, 2026 (requested target; not a guaranteed release date)  
**Original seven-day pacing:** superseded; the milestones below are work areas, not waiting periods.  
**Current architecture decision (December 7, 2026):** The earlier plan to fine-tune on prewritten question/assistant-response records is superseded for the active app. Chat now uses five logical local agent roles—Router, Knowledge, Math & Physics, Reasoning, and Verification—sharing the existing pretrained browser model and deterministic tools. It composes fresh responses, uses retrieved notes as supporting context, and preserves checked calculation results; the roles are pipeline stages, not five separate models. No SFT/QLoRA dataset is part of the active workflow. Do not add unsolicited examples to responses. Historical datasets and training scripts remain in the repository but are not used by the active app.

**Working branch:** `feature/dynamic-reasoning-no-canned-answers`  
**Deployment target:** Vercel Preview only; production remains untouched.

**Scope note:** This refactor changes the active chat route. The separate curriculum/lesson screens still contain curated lesson material and are not yet fully converted to model-generated lessons.

## Product goal

Build a capable, free, local-first all-purpose assistant that can hold natural conversations and answer questions across school subjects, university disciplines, professional fields, and everyday topics. It should answer directly, explain its reasoning, use specialist tools, and acknowledge uncertainty.

"All subjects known to humanity" is an open-ended scope, not a finite checklist. The first release should provide broad subject routing and a scalable way to add knowledge, not claim complete knowledge or perfect expert reasoning.

## Build milestones (accelerated; no fixed seven-day wait)

### Milestone 1 — Conversation and answer routing <complete>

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

### Milestone 2 — Subject taxonomy and knowledge coverage <complete>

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

### Milestone 3 — Stronger local retrieval <complete>

- [x] Add normalized text matching, curated synonym support, and ranked retrieval across the subject taxonomy.
- [x] Handle tested paraphrases and common misspellings without relying only on exact question wording.
- [x] Return related-topic candidates and preserve equal-strength cross-discipline matches for disambiguation.
- [x] Attach retrieval metadata (matched phrase, match type, catalog source, and topic) to the answer context.
- [x] Cache the normalized taxonomy candidate index so it is prepared once after the catalog loads rather than rebuilt per question.
- [x] Use a clear taxonomy match to retry the local curated knowledge library by its canonical topic name when direct wording does not match.

**Day 3 verification note:** The GitHub Actions local-AI workflow passed syntax checking and all 24 tests (24 passed, 0 failed; test suite duration about 10.5 seconds) on commit `c82a5383ff1e037a29ec30a22c590b2f8b70b705`. Tests cover the pre-existing routing suite plus typo tolerance, curated synonym matches, related topics, cross-discipline ambiguity, and paraphrase-to-curated-entry retrieval without loading the generative model. Matching uses normalization, a small curated synonym map, ranked token evidence, and bounded edit distance; it is not embedding-based semantic search. Retrieval results are routing evidence, not proof that an answer is correct, and the catalog still does not contain a full lesson for every topic.

**Additional Day 3 regression hardening (December 3, 2026):** The first expanded negative tests exposed false subject matches from generic single-word key terms such as “messages,” “fictional,” and “dialogue.” The retrieval index now excludes low-specificity standalone key terms while keeping multiword key-term phrases and unusually specific technical words. The expanded suite passes **27/27 tests** (0 failed) on commit `403087e75236e953701b42e8ae490071e3560bdb`. This extends the Day 3 retrieval baseline; it does not claim embedding-based semantic search.

**Further Day 3 false-positive audit (December 3, 2026):** Added 11 unrelated writing and everyday-message cases. This exposed a fuzzy-match collision between “conversation” and “conservation” caused by allowing two-character edits in long words. The matcher now accepts one-character corrections for words of at least five characters; the existing “entanglemnt” typo test still passes. The expanded GitHub Actions suite passes **28/28 tests** (0 failed) on commit `50c75c01bdd27fe9b3fb25a8087e411dac2bffa5`.

**Mobile inference speed path (December 3, 2026):** The local model loader now attempts WebGPU when the browser exposes a GPU adapter, then falls back to the existing CPU/WASM backend if WebGPU initialization or model loading fails. The model ID and 181 MB first-download size are unchanged. A CI regression check verifies that both the optional GPU path and CPU fallback remain present. The expanded suite passes **29/29 tests** (0 failed) on commit `f16799ec19a29717b4098d0a572077ee0c5607c0`. This static check does not prove that WebGPU works on every Android device; real-device performance testing is still required.

### User-requested conversational expansion

- [x] Add fast, deterministic replies for common casual messages, greetings, slang, short acknowledgements, social check-ins, and simple mood statements.
- [x] Expand the generative assistant instructions toward a direct, adaptable, open-domain style: answer first, adapt formality and detail, avoid robotic filler, and remain transparent about being MathMentor.
- [x] Preserve up to 12 recent chat messages (up to 1,000 characters each) for conversational continuity.
- [x] Use controlled sampling (temperature 0.7, top-p 0.9) instead of fully greedy decoding to encourage more natural wording; monitor factual quality because sampling can also increase variation.
- [x] Add the user-supplied five-example JSONL conversation dataset at `training/data/sft_seed_examples.jsonl`.
- [x] Add a schema validator/exporter and Python tests; identify high-stakes/practical-advice examples that need human review before training.
- [x] Keep short small-talk replies available without downloading the local language model.
- [x] Improve the local model's instruction to respond naturally to everyday conversation and use recent chat context.
- [x] Add regression coverage for everyday messages, unrelated creative-writing prompts, open-domain style instructions, and natural decoding; all 33 local-AI tests pass.
- [x] Publish a fresh Vercel Preview from the feature branch; Vercel reports `READY` for code commit `f16799ec19a29717b4098d0a572077ee0c5607c0`.
- [ ] Verify the protected Preview's chat interface, model loading, and conversation flow, then test on the user's Android device.

**Conversation/data status (December 3, 2026):** The user-uploaded JSONL contains 5 messagesets across casual Q&A, factual Q&A, creative writing, coding, and practical advice. The source has no explicit license/provenance metadata. It is stored as SFT seed data, not mixed into the raw 1B pretraining corpus. The validator checks JSONL structure and message roles, and flags practical/high-stakes domains for human review. This does not fine-tune the browser model or create new weights. The runtime still uses SmolLM2-135M-Instruct (4-bit ONNX), which is much smaller than ChatGPT-class models; prompt and decoding improvements are behavior tuning, not a capability-equivalent model upgrade.\n\n**Conversational scope note:** No finite list of canned responses can cover every sentence a person might type. Unrecognized messages still rely on the local generative model (SmolLM2-135M-Instruct, 4-bit ONNX), so open-ended conversation quality and speed need separate real-device testing. The manual Vercel deployment API returned a free-tier daily-quota error, but the Git integration automatically created a fresh READY Preview for commit `f16799ec19a29717b4098d0a572077ee0c5607c0`. The Preview URL is protected by the project's Vercel access settings, so its interactive page and model behavior still need a signed-in user/device check. Production was not changed.

### Current local AI agent orchestration (December 7, 2026)

- [x] **Router Agent:** identifies the likely subject and request type, then selects specialists only when usable evidence is available.
- [x] **Knowledge Agent:** retrieves relevant curated notes as supporting context, not as a prewritten final answer.
- [x] **Math & Physics Agent:** calls existing deterministic local solvers for supported calculations; it reports no result when the tools cannot solve the request.
- [x] **Reasoning Agent:** uses the shared SmolLM2-135M-Instruct browser model to compose a fresh response using conversation context and available evidence.
- [x] **Verification Agent:** checks for a non-empty response and preserves deterministic variable assignments when the generated draft omits them. This is a calculation-consistency check, not a full factual verifier.
- [x] Route natural percentage expressions to the Math & Physics Agent.
- [x] Add automated coverage for the agent stages and calculation-result preservation. GitHub Actions passed **41/41 tests** (0 failed) on commit `7e072d6435f7b307d5702fa085e66b6dd371df4b`, including punctuation-aware verification of scalar calculation results.

**Remaining validation:** The Vercel Preview deployment completed for the tested feature-branch commit `7e072d6435f7b307d5702fa085e66b6dd371df4b`. The Preview remains protected and needs a signed-in browser check, followed by a real-device model-load, response-quality, speed, and memory check on Android. Production remains untouched.

### Milestone 4 — Better question answering and reasoning

- [x] Add a five-example supervised fine-tuning seed dataset and a validator/exporter.
- [x] Implement a QLoRA fine-tuning path for Qwen3-0.6B with assistant-only target loss.
- [x] Add a resumable batch orchestrator that chains adapter weights across the entire training split, fingerprints the data/config, and recovers from interrupted batches.
- [x] Add a Colab notebook that runs the full source audit/preparation/split validation pipeline, displays a CPU-safe batch dry-run, stores training progress in Drive, and checks that a resumed run uses the same data/settings.
- [x] Add held-out test-split token-loss/perplexity reporting and qualitative conversation/subject prompts.
- [x] Structurally preflight the committed SFT data in CI: 15,060 JSONL records across 18 JSONL files plus the separate 100-example compressed math set are included in the pipeline; the JSONL-only audit found no malformed or structurally invalid records, and no exact duplicate conversations or repeated same-domain first prompts.
- [ ] Run QLoRA fine-tuning on a CUDA GPU and save the completed adapter. No new training weights have been produced by the repository/CI checks.
- [ ] Human-review representative outputs and run held-out subject/math accuracy and safety evaluations. Token loss is not an accuracy certificate.
- [ ] Export/convert a trained adapter into a browser-compatible runtime, benchmark Android memory/speed, and integrate it behind a tested model switch. The deployed browser model remains SmolLM2-135M until then.
- [ ] Evaluate larger free local models against mobile memory, download size, speed, and answer quality before changing the default.
- [x] Keep user messages out of paid AI APIs and undisclosed cloud inference.

### Milestone 5 — Specialist tools

- [ ] Improve maths and science solving with checked steps and unit handling.
- [ ] Add reusable writing, translation, summarization, coding, and research helpers.
- [ ] Add quiz, flashcard, study-note, and practice-question generation.
- [ ] Test each tool against known examples and edge cases.

### Milestone 6 — Personal assistant and interface

- [ ] Refine the blue, ChatGPT-inspired chat experience without copying protected branding or assets.
- [ ] Improve Android and small-screen layouts, accessibility, labels, and keyboard support.
- [ ] Polish loading, progress, error, empty, and offline states.
- [ ] Add local task and reminder records, saved notes, and chat organization.
- [ ] Add study plans and user-controlled learning preferences.
- [ ] Explain clearly when reminders only work while the app is open.

### Milestone 7 — Integration and release checks

- [ ] Test normal conversation, follow-ups, and representative questions from every major subject family.
- [ ] Test advanced questions, ambiguity, false premises, and unknown topics.
- [ ] Verify the app does not fabricate sources or live information.
- [ ] Verify local privacy claims, first-download messaging, and low-memory behavior.
- [ ] Test model load and response speed on a real Android device.
- [ ] Fix release-blocking errors and deploy a Vercel Preview.
- [ ] Keep production untouched unless separately authorized.

**SFT implementation update (December 4, 2026):** The QLoRA data/training/evaluation code is now wired and tested by CI. CI has a full committed-dataset preflight and CPU-only tests for batch chaining, interruption recovery, resume fingerprint checks, and dry-run planning. This verifies the workflow code and dataset structure only. A CUDA training run still has to be launched in Colab/Kaggle; the user's separate Drive upload is not automatically accessible to the assistant and can only be included after it is supplied to the notebook.

## Accelerated MVP scope for December 4

The first usable version means a chat-first local assistant with fast everyday replies, checked-in math/physics tools, curated subject retrieval, and best-effort answers from the existing small on-device model for other questions. Its first model load needs an internet connection and about 181 MB of download; subsequent inference runs locally. The model is small, so response quality and speed on the user's actual Android device must be tested. This is not a promise of unlimited expert-level answers or complete coverage of every discipline.

**Release gates:** all automated checks pass; a fresh Vercel Preview includes the latest feature-branch commit; the user can open the chat and get responses on Android; first-download, offline, and low-memory failures are shown clearly. Production remains untouched.

The separate 1.0067B model in `training/` is not the MVP inference model: it has no trained checkpoint or prepared corpus and is not integrated into the website.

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


### Mobile speed and inference reliability improvements (December 7, 2026)

- [x] Start model initialization at the same time as subject/intent routing so the two waits overlap.
- [x] Reduce prompt overhead with a compact system prompt, a four-message history window, a 450-character per-message limit, and a capped 1,800-character retrieved-context budget.
- [x] Serialize model inference so overlapping requests do not compete for mobile memory.
- [x] Keep a 90-second generation timeout and require a page reload after a timed-out run that is still active.
- [x] Add regression tests for parallel startup, context budgets, and the single-inference guard.
- [ ] Verify response speed, answer quality, and memory on the user's actual Android device before changing the default model.
- [ ] Consider SmolLM2-360M-Instruct only after device benchmarks; its q4f16 ONNX weight is larger than the current default and may be unsuitable for lower-memory phones.

These changes optimize the current 135M model's startup and context use. They do not increase its parameter count or guarantee ChatGPT-level reasoning.
