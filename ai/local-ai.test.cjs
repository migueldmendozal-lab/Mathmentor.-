"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const root = path.resolve(__dirname, "..");
const taxonomy = JSON.parse(fs.readFileSync(path.join(__dirname, "subject-taxonomy.json"), "utf8"));
const intents = JSON.parse(fs.readFileSync(path.join(__dirname, "question-intents.json"), "utf8"));

function createHarness(overrides = {}) {
  const calls = [];
  const window = {
    ...overrides,
    document: undefined
  };
  const context = {
    window,
    document: { getElementById: () => null },
    fetch: async (url) => {
      calls.push(String(url));
      if (String(url).includes("subject-taxonomy.json")) {
        return { ok: true, json: async () => taxonomy };
      }
      if (String(url).includes("question-intents.json")) {
        return { ok: true, json: async () => intents };
      }
      throw new Error("Unexpected network request in local test: " + url);
    },
    console,
    URL,
    Promise,
    Array,
    String,
    Number,
    RegExp,
    Math,
    Error,
    Date,
    setTimeout,
    clearTimeout
  };
  vm.createContext(context);
  const source = fs.readFileSync(path.join(__dirname, "local-ai.js"), "utf8");
  vm.runInContext(source, context, { filename: "ai/local-ai.js" });
  return { api: window.MathMentorLocalAI, window, calls };
}

test("assistant prompt establishes MathMentor's original, consistent voice", () => {
  const source = fs.readFileSync(path.join(__dirname, "local-ai.js"), "utf8");
  assert.match(source, /original open-domain general-purpose assistant/i);
  assert.match(source, /distinctive idea: make every conversation clearer/i);
  assert.match(source, /MathMentor's voice is clear, curious, practical, quietly confident/i);
  assert.match(source, /Keep casual replies concise and specific/i);
  assert.match(source, /Do not imitate a specific person or claim to be ChatGPT/i);
  assert.match(source, /adaptiveResponseStyle:\s*true/);
});

test("generation uses controlled sampling for more natural language", () => {
  const source = fs.readFileSync(path.join(__dirname, "local-ai.js"), "utf8");
  assert.match(source, /do_sample:\s*true/);
  assert.match(source, /temperature:\s*0\.65/);
  assert.match(source, /top_p:\s*0\.9/);
  assert.match(source, /maxNewTokens = asksForDetail \? 160 : 96/);
});

test("open-domain conversation prompt and extended history are enabled", () => {
  const source = fs.readFileSync(path.join(__dirname, "local-ai.js"), "utf8");
  assert.match(source, /original open-domain general-purpose assistant/i);
  assert.match(source, /Infer the intent from the full wording and conversation/i);
  assert.match(source, /Handle unfamiliar topics and unusual phrasings gracefully/i);
  assert.match(source, /Support natural multi-turn dialogue/i);
  assert.match(source, /\.slice\(-HISTORY_MESSAGE_LIMIT\)/);
  assert.match(source, /content\.slice\(0, HISTORY_CHARACTER_LIMIT\)/);
  assert.match(source, /openEndedConversation:\s*true/);
  assert.match(source, /conversationHistoryTurns:\s*HISTORY_MESSAGE_LIMIT/);
});

test("Router Agent selects only specialists that returned usable evidence", async () => {
  const { api, window } = createHarness({
    explain: (question) => question.includes("3x + 5") ? "Calculated result: x = 5." : null,
    mmDeepMathLocalEngineV6: {
      resolveSubject: () => ({ subject: "Physics" }),
      getKnowledge: (_subject, question) => question.includes("quantum") ? ({
        title: "Quantum entanglement",
        core: "Entanglement describes correlations in a joint quantum state."
      }) : null
    }
  });

  const learningRoute = await api.routeQuestion("Explain quantum entanglement");
  assert.deepEqual(Array.from(learningRoute.agents), ["router", "knowledge", "reasoning", "verification"]);
  assert.match(learningRoute.knowledgeContext, /joint quantum state/);
  assert.equal(learningRoute.mathToolEvidence, null);

  const calculationRoute = await api.routeQuestion("solve 3x + 5 = 20");
  assert.deepEqual(Array.from(calculationRoute.agents), ["router", "math-physics", "reasoning", "verification"]);
  assert.match(calculationRoute.mathToolEvidence, /x = 5/);
  assert.equal(calculationRoute.knowledgeContext, null);
  assert.equal(typeof api.routeQuestion, "function");
});

test("the five local agent roles are exposed as separate pipeline stages", async () => {
  const { api, window } = createHarness({
    explain: (question) => question.includes("3x + 5") ? "Calculated result: x = 5." : null,
    mmDeepMathLocalEngineV6: {
      resolveSubject: () => ({ subject: "Physics" }),
      getKnowledge: (_subject, question) => question.includes("quantum") ? ({
        title: "Quantum entanglement",
        core: "Entanglement describes correlations in a joint quantum state."
      }) : null
    }
  });

  const route = await api.routeQuestion("Explain quantum entanglement");
  assert.deepEqual(Array.from(route.agents), ["router", "knowledge", "reasoning", "verification"]);
  assert.equal(typeof api.runKnowledgeAgent, "function");
  assert.equal(typeof api.runMathPhysicsAgent, "function");
  assert.equal(typeof api.runReasoningAgent, "function");
  assert.equal(typeof api.runVerificationAgent, "function");
  assert.equal(typeof api.withGenerationTimeout, "function");
  assert.equal(api.capabilities.fiveRoleAgentOrchestration, true);
  assert.equal(api.capabilities.calculationConsistencyVerification, true);

  const knowledge = await api.runKnowledgeAgent("Explain quantum entanglement");
  assert.equal(knowledge.available, true);
  assert.match(knowledge.context, /joint quantum state/);

  const math = api.runMathPhysicsAgent("solve 3x + 5 = 20");
  assert.equal(math.available, true);
  assert.match(math.evidence, /x = 5/);
});

test("Reasoning Agent extracts assistant text from both supported model output shapes", async () => {
  const { api } = createHarness();
  const systemMessage = { role: "system", content: "test" };
  const messages = [{ role: "user", content: "hello" }];
  const options = { max_new_tokens: 20 };

  const chatOutput = await api.runReasoningAgent(
    async (input, generationOptions) => {
      assert.equal(input.length, 2);
      assert.equal(generationOptions.max_new_tokens, 20);
      return [{ generated_text: [
        { role: "user", content: "hello" },
        { role: "assistant", content: "Hello there." }
      ] }];
    },
    systemMessage,
    messages,
    options
  );
  assert.equal(chatOutput, "Hello there.");

  const textOutput = await api.runReasoningAgent(
    async () => [{ generated_text: "A direct generated answer." }],
    systemMessage,
    messages,
    options
  );
  assert.equal(textOutput, "A direct generated answer.");
  await assert.rejects(
    () => api.runReasoningAgent(async () => [{ generated_text: "" }], systemMessage, messages, options),
    /empty answer/i
  );
});

test("Verification Agent preserves missing deterministic calculation results", () => {
  const { api } = createHarness();
  const route = { mathToolEvidence: "Subtract five, then divide by three. x = 5." };

  const repaired = api.runVerificationAgent("Subtract five from both sides.", route);
  assert.match(repaired.answer, /Calculation check from MathMentor's local tool/);
  assert.match(repaired.answer, /x = 5/);
  assert.equal(repaired.checks.nonEmpty, true);
  assert.equal(repaired.checks.calculationResultChecked, true);
  assert.equal(repaired.checks.calculationResultPresent, true);
  assert.equal(repaired.checks.calculationEvidenceAdded, true);

  const alreadyIncluded = api.runVerificationAgent("The solution is x = 5.", route);
  assert.equal(alreadyIncluded.answer, "The solution is x = 5.");
  assert.equal(alreadyIncluded.checks.calculationEvidenceAdded, false);
  assert.equal(alreadyIncluded.checks.calculationResultPresent, true);

  const percentage = api.runVerificationAgent("The result is 8.", {
    mathToolEvidence: "20% of 50 = 10."
  });
  assert.match(percentage.answer, /20% of 50 = 10/);
  assert.equal(percentage.checks.calculationResultChecked, true);
  assert.equal(percentage.checks.calculationResultPresent, true);
  assert.equal(percentage.checks.calculationEvidenceAdded, true);

  const ordinary = api.runVerificationAgent("Hello!", { mathToolEvidence: null });
  assert.equal(ordinary.answer, "Hello!");
  assert.equal(ordinary.checks.calculationResultChecked, false);
  assert.throws(() => api.runVerificationAgent("  ", {}), /empty answer/i);
});

test("local module exposes its local-first capability contract", () => {
  const { api } = createHarness();
  assert.equal(api.capabilities.localGeneration, true);
  assert.equal(api.capabilities.curatedKnowledgeRouting, true);
  assert.equal(api.capabilities.liveWebSearch, false);
  assert.equal(api.model, "onnx-community/SmolLM2-135M-Instruct-ONNX");
  assert.equal(api.isReady(), false);
});

test("default model configuration preserves the current local model", () => {
  const { api } = createHarness();
  assert.equal(api.modelConfig.id, "onnx-community/SmolLM2-135M-Instruct-ONNX");
  assert.equal(api.modelConfig.label, "SmolLM2-135M-Instruct");
  assert.equal(api.modelConfig.dtype, "q4");
  assert.equal(api.modelConfig.downloadSize, "~181 MB");
});

test("a validated model override can select a future browser-compatible export", () => {
  const { api } = createHarness({
    MATHMENTOR_MODEL_CONFIG: {
      id: "example/mathmentor-qwen3-onnx",
      label: "MathMentor Qwen3",
      dtype: "q4f16",
      downloadSize: "~400 MB"
    }
  });
  assert.equal(api.model, "example/mathmentor-qwen3-onnx");
  assert.equal(api.modelConfig.label, "MathMentor Qwen3");
  assert.equal(api.modelConfig.dtype, "q4f16");
  assert.equal(api.modelConfig.downloadSize, "~400 MB");
});

test("invalid model override fields fall back safely", () => {
  const { api } = createHarness({
    MATHMENTOR_MODEL_CONFIG: {
      id: " ",
      label: 123,
      dtype: "unsupported-format",
      downloadSize: null
    }
  });
  assert.equal(api.modelConfig.id, "onnx-community/SmolLM2-135M-Instruct-ONNX");
  assert.equal(api.modelConfig.label, "SmolLM2-135M-Instruct");
  assert.equal(api.modelConfig.dtype, "q4");
  assert.equal(api.modelConfig.downloadSize, "~181 MB");
});

test("subject detector resolves subtopics across major disciplines", async () => {
  const { api } = createHarness();
  const cases = [
    ["Explain quantum entanglement in simple terms", "Physics", "Quantum mechanics"],
    ["How do I calculate standard deviation?", "Statistics and Data Science", "Descriptive statistics"],
    ["What is the pH scale?", "Chemistry", "Acids and bases"],
    ["Explain linked lists and hash tables", "Computer Science", "Data structures"],
    ["Explain DNA replication", "Biology", "DNA and RNA"],
    ["What is supervised learning?", "Artificial Intelligence", "Machine learning"],
    ["Explain the Calvin cycle", "Biology", "Photosynthesis"],
    ["How does demand-pull inflation work?", "Economics", "Inflation"],
    ["Explain climate feedback mechanisms", "Earth and Environmental Sciences", "Climatology"],
    ["Explain the cosmic microwave background", "Astronomy and Space Science", "Cosmology"],
    ["Explain retrieval-augmented generation", "Artificial Intelligence", "Retrieval-augmented generation"],
    ["Explain public key cryptography", "Cybersecurity", "Cryptography"],
    ["Explain PID controller behavior", "Engineering", "Control systems"],
    ["Explain incidence and prevalence", "Medicine and Health Sciences", "Epidemiology"],
    ["Explain working memory and long-term memory", "Psychology", "Cognitive psychology"],
    ["Explain price and income elasticity", "Economics", "Microeconomics"],
    ["Explain double-entry bookkeeping", "Business and Management", "Accounting"],
    ["Explain judicial review", "Law and Legal Studies", "Constitutional law"],
    ["Explain electoral system design", "Political Science and Government", "Comparative politics"],
    ["Explain demographic transition", "Sociology and Anthropology", "Demography"],
    ["Explain the Philippine Revolution and independence", "History", "Philippine history"],
    ["Explain coordinate reference systems", "Geography", "Geographic information systems"],
    ["Explain propositional logic and truth tables", "Philosophy and Ethics", "Logic"],
    ["Explain the International Phonetic Alphabet", "Languages and Linguistics", "Phonetics"],
    ["Explain narrative voice and point of view", "Literature and Writing", "Fiction"],
    ["Explain constructive alignment", "Education", "Curriculum design"],
    ["Explain the exposure triangle aperture shutter ISO", "Arts and Design", "Photography"],
    ["Explain the plant disease triangle", "Agriculture and Food Science", "Plant pathology"],
    ["Explain passive solar design", "Architecture and Built Environment", "Sustainable design"],
    ["Explain agenda-setting and gatekeeping", "Communication and Media", "Media studies"],
    ["Explain progressive overload and adaptation", "Sports and Exercise Science", "Training theory"],
    ["Explain the problem of evil", "Religion and Theology", "Philosophy of religion"],
    ["Explain visitor flows and carrying capacity", "Hospitality and Tourism", "Tourism management"],
    ["Explain precision, recall, and search evaluation", "Library and Information Science", "Information retrieval"],
    ["Explain explanatory sequential design", "Research Methods", "Mixed methods"],
    ["Explain password managers and unique passwords", "Everyday Knowledge and Practical Skills", "Digital safety"]
  ];

  for (const [question, expectedField, expectedTopic] of cases) {
    const detected = await api.detectSubject(question);
    assert.ok(detected, "Expected a subject for: " + question);
    assert.equal(detected.field, expectedField, question);
    assert.equal(detected.topic, expectedTopic, question);
  }
});

test("selected subject focus disambiguates overlapping concepts", async () => {
  const cases = [
    ["Explain game theory", "Economics", "Game theory"],
    ["Explain game theory", "Mathematics", "Game theory"],
    ["Explain cosmology", "Astronomy and Space Science", "Cosmology"],
    ["Explain cosmology", "Physics", "Cosmology"],
    ["Explain anatomy", "Medicine and Health Sciences", "Anatomy"],
    ["Explain anatomy", "Biology", "Anatomy"],
    ["Explain educational psychology", "Education", "Educational psychology"],
    ["Explain educational psychology", "Psychology", "Educational psychology"],
    ["Explain media literacy", "Communication and Media", "Media literacy"],
    ["Explain media literacy", "Everyday Knowledge and Practical Skills", "Media literacy"]
  ];

  for (const [question, selected, expectedTopic] of cases) {
    const { api } = createHarness({ selectedTutorSubject: () => selected });
    const detected = await api.detectSubject(question);
    assert.ok(detected, "Expected a selected-field match for: " + question);
    assert.equal(detected.field, selected, question + " with focus " + selected);
    assert.equal(detected.topic, expectedTopic, question + " with focus " + selected);
  }
});

test("UI subject-focus labels map to the right taxonomy disciplines", async () => {
  const cases = [
    ["Explain double-entry bookkeeping", "Business and Economics", "Business and Management", "Accounting"],
    ["Explain demand-pull inflation", "Business and Economics", "Economics", "Inflation"],
    ["Explain cardiovascular system", "Health and Medical Sciences", "Medicine and Health Sciences", "Cardiovascular system"],
    ["Explain encryption", "Information Technology", "Cybersecurity", "Encryption"],
    ["Explain quantum entanglement", "Advanced Physics", "Physics", "Quantum mechanics"]
  ];

  for (const [question, selected, expectedField, expectedTopic] of cases) {
    const { api } = createHarness({ selectedTutorSubject: () => selected });
    const detected = await api.detectSubject(question);
    assert.ok(detected, "Expected a match for: " + question);
    assert.equal(detected.field, expectedField, question + " with focus " + selected);
    assert.equal(detected.topic, expectedTopic, question + " with focus " + selected);
  }
});

test("subject detector leaves unrelated writing prompts unforced", async () => {
  const { api } = createHarness();
  assert.equal(await api.detectSubject("Write a short story about a lost robot"), null);
});

test("intent detector handles punctuation and repeated whitespace", async () => {
  const { api } = createHarness();
  const explain = await api.detectIntent("Please   EXPLAIN!!! how gravity works.");
  assert.equal(explain.id, "explain");
  assert.equal(explain.label, "Explanation");

  const compare = await api.detectIntent("COMPARE mitosis and meiosis");
  assert.equal(compare.id, "compare");
  assert.equal(compare.label, "Comparison");

  const practice = await api.detectIntent("Quiz me on Newton's laws");
  assert.equal(practice.id, "practice");
});

test("casual messages use the generated model rather than canned reply shortcuts", () => {
  const { api } = createHarness();
  const source = fs.readFileSync(path.join(__dirname, "local-ai.js"), "utf8");
  assert.equal(api.capabilities.dynamicResponseComposition, true);
  assert.equal(api.capabilities.prewrittenAnswerShortcuts, false);
  assert.equal(api.capabilities.supervisedQAndATrainingRequired, false);
  assert.doesNotMatch(source, /function answerCommonQuestion/);
  assert.doesNotMatch(source, /function answerEverydayConversation/);
  assert.doesNotMatch(source, /function answerContextualConversation/);
});

test("explanation intent does not request unsolicited examples", async () => {
  const { api } = createHarness();
  const intent = await api.detectIntent("Explain how gravity works");
  assert.equal(intent.id, "explain");
  assert.match(intent.guidance, /Do not add examples unless explicitly requested/i);
});

test("everyday writing and social prompts do not trigger academic retrieval", async () => {
  const { api } = createHarness();
  const prompts = [
    "Write a quick message to my friend.",
    "Draft an email to say thank you.",
    "Make this sound more polite.",
    "Tell me a bedtime story about a dragon.",
    "Suggest a fun activity for the weekend.",
    "Give me a name for my new puppy.",
    "What movie should I watch tonight?",
    "I had a really busy day today.",
    "Plan a small birthday party.",
    "Can you make this paragraph easier to read?",
    "Create a funny conversation between two aliens."
  ];

  for (const prompt of prompts) {
    assert.equal(await api.detectSubject(prompt), null, prompt);
  }
});

test("unrelated creative-writing prompts are not forced into an academic subject", async () => {
  const { api } = createHarness();
  const prompts = [
    "Write a birthday message for my friend.",
    "Create a poem about a rainy afternoon.",
    "Draft a funny dialogue between two fictional characters.",
    "Write a short story about a dog that learns to skateboard."
  ];
  for (const prompt of prompts) {
    assert.equal(await api.detectSubject(prompt), null, prompt);
  }
});

test("math tools calculate on demand and do not answer unrelated chat", () => {
  const { api, window } = createHarness();
  let calls = 0;
  window.explain = (question) => {
    calls += 1;
    return question.includes("3x + 5") ? "Subtract five, then divide by three. x = 5." : null;
  };
  assert.match(api.solveMathTool("solve 3x + 5 = 20"), /x\s*=\s*5/);
  assert.equal(api.solveMathTool("hello"), null);
  assert.equal(calls, 1);
});

test("Math tool routing recognizes natural percentage questions", () => {
  const { api, window } = createHarness({
    explain: (question) => /20% of 50/i.test(question) ? "20% of 50 = 10." : null
  });

  const percentage = api.solveMathTool("What is 20% of 50?");
  assert.match(percentage, /20% of 50 = 10/);
  assert.equal(window.MathMentorLocalAI.runMathPhysicsAgent("What is 20% of 50?").available, true);
});

test("retrieved subject notes are supporting context, never a stored final answer", async () => {
  const { api, window } = createHarness();
  window.mmDeepMathLocalEngineV6 = {
    resolveSubject: () => ({ subject: "Physics" }),
    getKnowledge: () => ({
      title: "Quantum entanglement",
      core: "Entanglement is a property of a joint quantum state.",
      method: "Describe the joint state and measurement correlations.",
      misconception: "It does not permit faster-than-light messaging.",
      example: "THIS STORED EXAMPLE MUST NOT ENTER CHAT CONTEXT."
    })
  };
  const context = await api.getReferenceContext("Explain quantum entanglement");
  assert.match(context, /Quantum entanglement/);
  assert.match(context, /joint quantum state/);
  assert.match(context, /supporting material only/);
  assert.doesNotMatch(context, /THIS STORED EXAMPLE MUST NOT ENTER CHAT CONTEXT/);
  assert.doesNotMatch(context, /Worked example/);
});

test("follow-up messages do not use the legacy built-in tutor answer path", () => {
  const source = fs.readFileSync(path.join(__dirname, "local-ai.js"), "utf8");
  assert.doesNotMatch(source, /answerContextualConversation/);
  assert.doesNotMatch(source, /answerFromKnowledge/);
  assert.doesNotMatch(source, /explainWithBuiltInTutor/);
  assert.match(source, /Support natural multi-turn dialogue/);
});

test("calculation and reference context are passed to the language model for fresh composition", () => {
  const source = fs.readFileSync(path.join(__dirname, "local-ai.js"), "utf8");
  assert.match(source, /Deterministic calculation evidence from a local tool follows/);
  assert.match(source, /Retrieved reference context/);
  assert.match(source, /Generate every response for the current request/);
  assert.match(source, /runReasoningAgent\(pipe, system, safeMessages/);
  assert.match(source, /runVerificationAgent\(draft, route\)/);
});

test("subject catalog returns the complete structured hierarchy", async () => {
  const { api } = createHarness();
  const catalog = await api.getSubjectCatalog();
  assert.equal(catalog.length, 34);
  assert.ok(catalog.some((field) =>
    field.name === "Physics" &&
    field.topicDetails.some((topic) =>
      topic.name === "Quantum mechanics" &&
      topic.subtopics.includes("Quantum entanglement")
    )
  ));
  assert.ok(catalog.every((field) => Array.isArray(field.topics) && Array.isArray(field.topicDetails)));
});


test("local model has optional WebGPU acceleration with CPU/WASM fallback", () => {
  const source = fs.readFileSync(path.join(__dirname, "local-ai.js"), "utf8");
  assert.match(source, /navigator\.gpu/);
  assert.match(source, /device:\s*"webgpu"/);
  assert.match(source, /switching to CPU mode/);
  assert.match(source, /if \(!pipe\)\s*\{\s*pipe = await pipeline\("text-generation", MODEL_ID, pipelineOptions\);/);
});

test("main page scripts parse and the chat is wired to the local module", () => {
  const html = fs.readFileSync(path.join(root, "index.html"), "utf8");
  const inlineScripts = [...html.matchAll(/<script(?![^>]*\bsrc=)[^>]*>([\s\S]*?)<\/script>/gi)];
  assert.ok(inlineScripts.length >= 10, "Expected the main page's inline script blocks");

  inlineScripts.forEach((match, index) => {
    assert.doesNotThrow(
      () => new vm.Script(match[1], { filename: "index.html:inline-script-" + index }),
      "Inline script " + index + " should parse"
    );
  });

  assert.match(html, /<script\s+type="module"\s+src="\/ai\/local-ai\.js"><\/script>/);
  assert.match(html, /window\.sendTutorMessage\s*=\s*async function/);
  assert.match(html, /window\.MathMentorLocalAI\.generate/);
  assert.match(html, /window\.MM_LOCAL_TRAINED_KNOWLEDGE_V1\s*=\s*MM_LOCAL_TRAINED_KNOWLEDGE_V1/);
  assert.match(html, /window\.MathMentorTutorBridgeV1\s*=\s*\{/);
  assert.match(html, /const KB=window\.MM_LOCAL_TRAINED_KNOWLEDGE_V1/);
  assert.match(html, /window\.explain\s*=\s*explain/);
  assert.match(html, /window\.solvePhysicsProblem\s*=\s*solvePhysicsProblem/);
  assert.match(html, /id="mmLoadLocalAI"/);
});

function invokeHandler(relativePath, method) {
  const handlerModule = { exports: null };
  const source = fs.readFileSync(path.join(root, relativePath), "utf8");
  vm.runInNewContext(source, { module: handlerModule, URL, JSON }, { filename: relativePath });
  const result = { statusCode: 200, headers: {}, body: "" };
  const response = {
    get statusCode() { return result.statusCode; },
    set statusCode(value) { result.statusCode = value; },
    setHeader(name, value) { result.headers[name.toLowerCase()] = value; },
    end(body) { result.body = String(body || ""); }
  };
  handlerModule.exports({ method, headers: {} }, response);
  return result;
}

test("legacy cloud chat endpoint remains disabled", () => {
  const result = invokeHandler("api/chat.js", "POST");
  assert.equal(result.statusCode, 410);
  assert.equal(JSON.parse(result.body).mode, "local-first");
});

test("health endpoint reports the local-first architecture honestly", () => {
  const result = invokeHandler("api/health.js", "GET");
  assert.equal(result.statusCode, 200);
  const health = JSON.parse(result.body);
  assert.equal(health.ok, true);
  assert.equal(health.ai, "browser-local");
  assert.equal(health.externalAiProvider, false);
});

test("taxonomy covers all 34 disciplines with structured subtopics", () => {
  assert.equal(taxonomy.fields.length, 34);
  assert.equal(taxonomy.fields.reduce((sum, field) => sum + (field.topics || []).length, 0), 759);
  assert.equal(taxonomy.fields.reduce((sum, field) => sum + (field.topic_details || []).length, 0), 759);
  assert.ok(taxonomy.fields.every((field) =>
    (field.topic_details || []).some((detail) => (detail.subtopics || []).length > 0)
  ), "Every discipline should have at least one detailed subtopic");
  const subtopicCount = taxonomy.fields.reduce((sum, field) =>
    sum + (field.topic_details || []).reduce((count, detail) => count + (detail.subtopics || []).length, 0), 0
  );
  assert.equal(subtopicCount, 935);
});

test("expanded aliases recognize common alternate terminology across disciplines", async () => {
  const { api } = createHarness();
  const cases = [
    ["Explain Newtonian mechanics", "Physics", "Classical mechanics"],
    ["What are PDEs used for?", "Mathematics", "Partial differential equations"],
    ["Explain clock arithmetic", "Mathematics", "Modular arithmetic"],
    ["What is the pH scale in acid base chemistry?", "Chemistry", "Acids and bases"],
    ["Explain heredity", "Biology", "Genetics"],
    ["How does mitosis and meiosis work?", "Biology", "Cell division"],
    ["Explain GIS mapping", "Geography", "Geographic information systems"],
    ["What are LLMs?", "Artificial Intelligence", "Large language models"],
    ["Explain RAG systems", "Artificial Intelligence", "Retrieval-augmented generation"],
    ["What is OOP?", "Computer Science", "Object-oriented programming"],
    ["Explain Big O time complexity", "Computer Science", "Time complexity"],
    ["What does GDP measure?", "Economics", "Gross domestic product"],
    ["Explain city planning", "Architecture and Built Environment", "Urban planning"],
    ["What is first aid awareness?", "Everyday Knowledge and Practical Skills", "First aid awareness"]
  ];
  for (const [question, field, topic] of cases) {
    const result = await api.detectSubject(question);
    assert.ok(result, "Expected an alias match for: " + question);
    assert.equal(result.field, field, question);
    assert.equal(result.topic, topic, question);
  }
});

test("taxonomy topic IDs are globally unique and metadata is valid", () => {
  const ids = [];
  const levels = new Set(taxonomy.levels);
  for (const field of taxonomy.fields) {
    assert.ok(Array.isArray(field.aliases), field.name + " aliases should be an array");
    assert.ok(Array.isArray(field.prerequisites) && field.prerequisites.length > 0, field.name + " prerequisites");
    const detailNames = new Set((field.topic_details || []).map(topic => topic.name));
    assert.equal(detailNames.size, field.topic_details.length, field.name + " should not repeat topic detail names");
    for (const topic of field.topic_details || []) {
      ids.push(topic.id);
      assert.match(topic.id, /^[a-z0-9]+(?:-[a-z0-9]+)*$/);
      assert.equal(field.topics.includes(topic.name), true, field.name + " should list " + topic.name);
      assert.ok(Array.isArray(topic.aliases), field.name + " :: " + topic.name + " aliases should be an array");
      assert.ok(Array.isArray(topic.key_terms) && topic.key_terms.includes(topic.name), field.name + " :: " + topic.name + " should include its canonical key term");
      assert.ok(Array.isArray(topic.subtopics), field.name + " :: " + topic.name + " subtopics");
      assert.ok(Array.isArray(topic.prerequisites) && topic.prerequisites.length > 0, field.name + " :: " + topic.name + " prerequisites");
      assert.ok(Array.isArray(topic.learning_levels) && topic.learning_levels.length > 0);
      assert.ok(topic.learning_levels.every(level => levels.has(level)), field.name + " :: " + topic.name + " has an unknown learning level");
      assert.equal(new Set(topic.aliases.map(value => value.toLowerCase())).size, topic.aliases.length, field.name + " :: " + topic.name + " duplicate aliases");
    }
  }
  assert.equal(new Set(ids).size, ids.length, "Topic IDs must be globally unique");
  const aliasedTopics = taxonomy.fields.reduce((count, field) =>
    count + field.topic_details.filter(topic => topic.aliases.length > 0).length, 0);
  assert.equal(aliasedTopics, 759, "Every topic should have at least one curated alternate search phrase");
  assert.equal(ids.length, 759);
  for (const field of taxonomy.fields) {
    for (const topic of field.topic_details) {
      assert.deepEqual(topic.prerequisites, field.prerequisites, field.name + " :: " + topic.name + " prerequisite metadata should match its documented discipline scope");
      assert.deepEqual(topic.learning_levels, field.levels, field.name + " :: " + topic.name + " learning levels should match the discipline's supported levels");
    }
  }
});

test("knowledge entry schema and example template stay structurally aligned", () => {
  const schema = JSON.parse(fs.readFileSync(path.join(__dirname, "knowledge-entry.schema.json"), "utf8"));
  const template = JSON.parse(fs.readFileSync(path.join(__dirname, "knowledge-entry-template.json"), "utf8"));
  for (const key of schema.required) assert.ok(Object.hasOwn(template, key), "Template missing " + key);
  assert.equal(template.schema_version, schema.properties.schema_version.const);
  assert.match(template.id, new RegExp(schema.properties.id.pattern));
  assert.ok(schema.properties.entry_type.enum.includes(template.entry_type));
  assert.ok(template.learning_levels.every(level => schema.properties.learning_levels.items.enum.includes(level)));
  for (const key of schema.properties.content.required) {
    assert.equal(typeof template.content[key], "string", "Template content missing " + key);
  }
  for (const key of ["steps", "examples", "common_misconceptions", "practice_questions", "formulas", "caveats"]) {
    assert.ok(Array.isArray(template.content[key]), "Template content." + key + " should be an array");
    assert.ok(template.content[key].length > 0, "Template content." + key + " should demonstrate reusable structure");
  }
  assert.ok(Array.isArray(template.source_notes));
  assert.ok(["draft", "needs_review", "reviewed"].includes(template.review_status));
  assert.match(template.updated_at, /^\d{4}-\d{2}-\d{2}$/);
});

test("equal-strength overlapping concepts are returned as ambiguous without subject focus", async () => {
  const { api } = createHarness();
  const gameTheory = await api.detectSubject("Explain game theory");
  assert.ok(gameTheory);
  assert.equal(gameTheory.ambiguous, true);
  assert.ok(gameTheory.candidates.some(item => item.field === "Mathematics"));
  assert.ok(gameTheory.candidates.some(item => item.field === "Economics"));

  const anatomy = await api.detectSubject("Explain anatomy");
  assert.ok(anatomy);
  assert.equal(anatomy.ambiguous, true);
  assert.ok(anatomy.candidates.some(item => item.field === "Biology"));
  assert.ok(anatomy.candidates.some(item => item.field === "Medicine and Health Sciences"));

  const { api: focusedApi } = createHarness({ selectedTutorSubject: () => "Economics" });
  const focused = await focusedApi.detectSubject("Explain game theory");
  assert.equal(focused.field, "Economics");
  assert.equal(focused.ambiguous, false);
});

test("ranked retrieval recognizes a curated synonym phrase and reports its evidence", async () => {
  const { api } = createHarness();
  const result = await api.detectSubject("What do inherited traits have to do with offspring?");
  assert.ok(result);
  assert.equal(result.field, "Biology");
  assert.equal(result.topic, "Genetics");
  assert.equal(result.matchType, "synonym");
  assert.ok(result.matchedTerm);
  assert.ok(result.score > 0);
});

test("ranked retrieval tolerates a common one-character topic typo", async () => {
  const { api } = createHarness();
  const result = await api.detectSubject("Explain quantum entanglemnt in simple terms");
  assert.ok(result);
  assert.equal(result.field, "Physics");
  assert.equal(result.topic, "Quantum mechanics");
  assert.equal(result.matchType, "fuzzy");
  assert.equal(result.matchedTerm, "Quantum entanglement");
});

test("ranked retrieval returns related topics without replacing the strongest match", async () => {
  const { api } = createHarness();
  const result = await api.detectSubject("Explain differentiation and calculus");
  assert.ok(result);
  assert.equal(result.field, "Mathematics");
  assert.equal(result.topic, "Differentiation");
  assert.ok(Array.isArray(result.relatedTopics));
  assert.ok(result.relatedTopics.some(item =>
    item.field === "Mathematics" && item.topic === "Calculus"
  ));
});

test("natural-language paraphrases can match a subject topic", async () => {
  const { api } = createHarness();
  const result = await api.detectSubject("How do cells split into two?");
  assert.ok(result);
  assert.equal(result.field, "Biology");
  assert.equal(result.topic, "Cell division");
  assert.equal(result.matchType, "synonym");
});

test("a paraphrased topic retrieves supporting context without returning a prepared answer", async () => {
  const requested = [];
  const curatedEntry = {
    title: "Cell division",
    core: "Cell division produces new cells from an existing cell.",
    method: "Describe the stages of the cell cycle and the division process.",
    misconception: "Mitosis and meiosis are not the same process.",
    example: "THIS EXAMPLE IS NOT FOR THE CHAT MODEL."
  };
  const { api, window } = createHarness({
    mmDeepMathLocalEngineV6: {
      subjectNames: ["Biology"],
      resolveSubject: () => null,
      getKnowledge: (subject, query) => {
        requested.push(subject + ":" + query);
        return query === "Cell division" ? curatedEntry : null;
      }
    }
  });

  const context = await api.getReferenceContext("How do cells split into two?");
  assert.match(context, /Cell division/);
  assert.match(context, /Cell division produces new cells/);
  assert.doesNotMatch(context, /THIS EXAMPLE IS NOT FOR THE CHAT MODEL/);
  assert.ok(requested.includes("Biology:Cell division"));
  assert.ok(window.mmDeepMathLocalEngineV6);
});

test("the chat UI has no deterministic greeting or fixed lesson fallback", () => {
  const html = fs.readFileSync(path.join(root, "index.html"), "utf8");
  assert.doesNotMatch(html, /Handle simple greetings deterministically/);
  assert.doesNotMatch(html, /window\.explainWithBuiltInTutor\(question,previous\)/);
  assert.match(html, /solveTool\(question\)/);
  assert.match(html, /no stored lesson was substituted/);
});


test("generation routes the question while the model loads", () => {
  const source = fs.readFileSync(path.join(__dirname, "local-ai.js"), "utf8");
  assert.match(source, /Promise\.all\(\[routeQuestion\(question\), load\(\)\]\)/);
  assert.match(source, /knowledgeContext\.slice\(0, KNOWLEDGE_CONTEXT_CHARACTER_LIMIT\)/);
  assert.match(source, /historyCharactersPerMessage:\s*HISTORY_CHARACTER_LIMIT/);
  assert.equal(createHarness().api.capabilities.conversationHistoryTurns, 4);
  assert.equal(createHarness().api.capabilities.historyCharactersPerMessage, 450);
  assert.equal(createHarness().api.capabilities.knowledgeContextCharacterLimit, 1800);
});

test("everyday conversation skips slow taxonomy and knowledge routing", async () => {
  const { api, calls } = createHarness();
  const route = await api.routeQuestion("hey, what's up?");
  assert.equal(route.fastConversationRoute, true);
  assert.deepEqual(Array.from(route.agents), ["router", "reasoning", "verification"]);
  assert.equal(route.knowledgeContext, null);
  assert.deepEqual(calls, []);
});

test("academic and calculation questions retain specialist routing", async () => {
  const { api } = createHarness({
    explain: question => question.includes("20% of 50") ? "20% of 50 = 10." : null
  });
  const lesson = await api.routeQuestion("Explain photosynthesis");
  assert.equal(lesson.fastConversationRoute, undefined);
  assert.ok(Array.from(lesson.agents).includes("knowledge") || lesson.taxonomyRoute);
  const calculation = await api.routeQuestion("What is 20% of 50?");
  assert.ok(Array.from(calculation.agents).includes("math-physics"));
});

test("answer-first style avoids preambles and unsolicited examples", () => {
  const { api } = createHarness();
  const source = fs.readFileSync(path.join(__dirname, "local-ai.js"), "utf8");
  assert.equal(api.capabilities.answerFirstConversationStyle, true);
  assert.equal(api.capabilities.fastGeneralConversationRouting, true);
  assert.match(source, /begin with the answer or the requested action, not an introduction/i);
  assert.match(source, /Never start with filler such as 'Sure'/i);
  assert.match(source, /Do not add illustrative examples, analogies, sample questions, practice problems/i);
  assert.match(source, /maxNewTokens = asksForDetail \? 144 : 64/);
});

test("only one local inference runs at a time", async () => {
  const { api } = createHarness();
  let release;
  const first = api.runExclusiveGeneration(
    () => new Promise(resolve => { release = resolve; }),
    1000
  );
  await Promise.resolve();
  await assert.rejects(
    () => api.runExclusiveGeneration(async () => "should not run", 1000),
    /previous local response is still finishing/i
  );
  release("first response");
  assert.equal(await first, "first response");
  assert.equal(await api.runExclusiveGeneration(async () => "next response", 1000), "next response");
});

test("generation timeout rejects stalled inference and clears its timer", async () => {
  const { api } = createHarness();
  await assert.rejects(
    () => api.withGenerationTimeout(new Promise(() => {}), 5),
    /timed out after 0 seconds/i
  );
});
