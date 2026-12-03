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
    Date
  };
  vm.createContext(context);
  const source = fs.readFileSync(path.join(__dirname, "local-ai.js"), "utf8");
  vm.runInContext(source, context, { filename: "ai/local-ai.js" });
  return { api: window.MathMentorLocalAI, window, calls };
}

test("local module exposes its local-first capability contract", () => {
  const { api } = createHarness();
  assert.equal(api.capabilities.localGeneration, true);
  assert.equal(api.capabilities.curatedKnowledgeRouting, true);
  assert.equal(api.capabilities.liveWebSearch, false);
  assert.equal(api.model, "onnx-community/SmolLM2-135M-Instruct-ONNX");
  assert.equal(api.isReady(), false);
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
    ["How does demand-pull inflation work?", "Economics", "Inflation"]
  ];

  for (const [question, expectedField, expectedTopic] of cases) {
    const detected = await api.detectSubject(question);
    assert.ok(detected, "Expected a subject for: " + question);
    assert.equal(detected.field, expectedField, question);
    assert.equal(detected.topic, expectedTopic, question);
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

test("ordinary greetings are answered without loading the generative model", async () => {
  const { api, calls } = createHarness();
  const answer = await api.generate([{ role: "user", content: "hello" }]);
  assert.match(answer, /MathMentor/i);
  assert.match(answer, /help/i);
  assert.equal(calls.length, 0);
  assert.equal(api.isReady(), false);
});

test("built-in maths solver answers before generative model loading", async () => {
  const { api, window, calls } = createHarness();
  window.explain = (question) => question.includes("3x + 5") ? "Subtract five, then divide by three. x = 5." : null;
  const answer = await api.generate([{ role: "user", content: "solve 3x + 5 = 20" }]);
  assert.match(answer, /x\s*=\s*5/);
  assert.equal(calls.length, 0);
  assert.equal(api.isReady(), false);
});

test("curated knowledge is used when the subject engine recognizes a topic", async () => {
  const { api, window, calls } = createHarness();
  window.mmDeepMathLocalEngineV6 = {
    resolveSubject: () => ({ subject: "Physics" }),
    getKnowledge: () => ({
      title: "Quantum entanglement",
      core: "Entanglement is a property of a joint quantum state.",
      method: "Describe the joint state and measurement correlations.",
      misconception: "It does not permit faster-than-light messaging.",
      example: "Two measured systems can show correlated outcomes."
    })
  };
  const answer = await api.generate([{ role: "user", content: "Explain quantum entanglement" }]);
  assert.match(answer, /Quantum entanglement/);
  assert.match(answer, /joint quantum state/);
  assert.match(answer, /Worked example/);
  assert.equal(calls.length, 0);
  assert.equal(api.isReady(), false);
});

test("follow-up explanations preserve the built-in tutor path", async () => {
  const { api, window, calls } = createHarness();
  let receivedHistory = null;
  window.explainWithBuiltInTutor = (question, history) => {
    receivedHistory = history;
    return "Because the two steps are connected by the same conservation rule, the result follows.";
  };
  const history = [
    { role: "user", content: "Explain conservation of energy" },
    { role: "assistant", content: "Energy is conserved in an isolated system." }
  ];
  const answer = await api.generate([...history, { role: "user", content: "why?" }]);
  assert.match(answer, /conservation rule/);
  assert.deepEqual(receivedHistory, history.concat([{ role: "user", content: "why?" }]));
  assert.equal(calls.length, 0);
  assert.equal(api.isReady(), false);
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
