/* MathMentor on-device generation and tool orchestration.
 * The language model composes each reply. Local reference material is context,
 * while deterministic math tools provide calculations rather than stored answers.
 * Generation stays in this browser; no prompts are sent to an AI provider.
 */
const DEFAULT_MODEL_CONFIG = Object.freeze({
  id: "onnx-community/SmolLM2-135M-Instruct-ONNX",
  label: "SmolLM2-135M-Instruct",
  dtype: "q4",
  downloadSize: "~181 MB"
});
const MODEL_CONFIG = (() => {
  const candidate = window.MATHMENTOR_MODEL_CONFIG;
  if (!candidate || typeof candidate !== "object") return DEFAULT_MODEL_CONFIG;
  const allowedDtypes = new Set(["q4", "q4f16", "q8", "fp16", "fp32"]);
  return Object.freeze({
    id: typeof candidate.id === "string" && candidate.id.trim() ? candidate.id.trim() : DEFAULT_MODEL_CONFIG.id,
    label: typeof candidate.label === "string" && candidate.label.trim() ? candidate.label.trim() : DEFAULT_MODEL_CONFIG.label,
    dtype: allowedDtypes.has(candidate.dtype) ? candidate.dtype : DEFAULT_MODEL_CONFIG.dtype,
    downloadSize: typeof candidate.downloadSize === "string" && candidate.downloadSize.trim() ? candidate.downloadSize.trim() : DEFAULT_MODEL_CONFIG.downloadSize
  });
})();
const MODEL_ID = MODEL_CONFIG.id;
let generatorPromise = null;
let generator = null;
let loading = false;
const GENERATION_TIMEOUT_MS = 90000;
const HISTORY_MESSAGE_LIMIT = 4;
const HISTORY_CHARACTER_LIMIT = 450;
const KNOWLEDGE_CONTEXT_CHARACTER_LIMIT = 1800;
let activeGenerationPromise = null;

function withGenerationTimeout(promise, timeoutMs = GENERATION_TIMEOUT_MS) {
  let timer;
  const timeout = new Promise((_, reject) => {
    timer = setTimeout(() => reject(new Error("Local generation timed out after " + Math.round(timeoutMs / 1000) + " seconds. Reload the page to reset the model, then try a shorter message.")), timeoutMs);
  });
  return Promise.race([promise, timeout]).finally(() => clearTimeout(timer));
}

function runExclusiveGeneration(taskFactory, timeoutMs = GENERATION_TIMEOUT_MS) {
  if (activeGenerationPromise) {
    return Promise.reject(new Error("A previous local response is still finishing. Reload the page before trying again."));
  }
  const task = Promise.resolve().then(taskFactory);
  activeGenerationPromise = task;
  const clearActiveTask = () => {
    if (activeGenerationPromise === task) activeGenerationPromise = null;
  };
  task.then(clearActiveTask, clearActiveTask);
  return withGenerationTimeout(task, timeoutMs);
}

function setStatus(message) {
  const node = document.getElementById("deepMathStatusText");
  if (node) node.textContent = message;
}

function latestUserMessage(messages) {
  return (Array.isArray(messages) ? messages : [])
    .filter(item => item && item.role === "user" && typeof item.content === "string")
    .slice(-1)[0] || null;
}

function cleanQuestion(value) {
  return String(value || "").trim().replace(/\s+/g, " ");
}

function isUsableBuiltInAnswer(value) {
  const answer = String(value || "").trim();
  if (answer.length < 8) return false;
  return !/(I want to make sure I explain the right idea|couldn.t confidently match|could not confidently match|please include the exact math topic|ask me a math or physics question|please name the exact concept|paste the exercise|course catalog|does not yet contain a fully detailed reference lesson|try writing the exact equation|name the topic)/i.test(answer);
}

function selectedSubject() {
  try {
    if (typeof window.selectedTutorSubject === "function") {
      const value = window.selectedTutorSubject();
      if (value && value !== "auto") return value;
    }
  } catch (error) {}
  return null;
}

function collectMathToolEvidence(question) {
  const q = cleanQuestion(question);
  const hasNumbers = /\d/.test(q);
  const hasMathAction = /\b(solve|calculate|evaluate|compute|simplify|differentiate|integrate|factor|expand|find|percent|percentage|ratio|proportion)\b/i.test(q);
  const hasExpression = /\d\s*[+\-*/^=%]\s*(?:\d|[a-z(])/i.test(q);
  const hasPhysicsValues = hasNumbers && /\b(mass|force|acceleration|velocity|speed|distance|displacement|momentum|energy|height|time)\b/i.test(q);
  if (!hasNumbers || !(hasMathAction || hasExpression || hasPhysicsValues)) return null;

  const candidates = [];
  try {
    if (typeof window.solvePhysicsProblem === "function" && hasPhysicsValues) {
      candidates.push(window.solvePhysicsProblem(q));
    }
  } catch (error) {}
  try {
    if (typeof window.explain === "function") candidates.push(window.explain(q));
  } catch (error) {}

  for (const candidate of candidates) {
    const result = String(candidate || "").trim();
    if (!isUsableBuiltInAnswer(result)) continue;
    // Only pass through a result that looks like an actual computed output.
    if (/\b(answer|result|roots?)\b|=|\bdiscriminant\b/i.test(result)) return result;
  }
  return null;
}

async function retrieveKnowledgeContext(question) {
  const q = cleanQuestion(question);
  const engine = window.mmDeepMathLocalEngineV6;
  if (!engine || typeof engine.getKnowledge !== "function") return null;

  const preferred = selectedSubject();
  const candidates = [];
  try {
    if (preferred) candidates.push(preferred);
    const detected = typeof engine.resolveSubject === "function" ? engine.resolveSubject(q) : null;
    if (detected && detected.subject && !candidates.includes(detected.subject)) {
      candidates.push(detected.subject);
    }
  } catch (error) {}

  const toContext = (entry, subject) => {
    if (!entry || typeof entry.core !== "string" || !entry.core.trim()) return null;
    const sections = [
      "Subject: " + subject,
      "Reference topic: " + String(entry.title || "Untitled").slice(0, 240),
      "Core information: " + entry.core.slice(0, 2400)
    ];
    if (typeof entry.method === "string" && entry.method.trim()) {
      sections.push("Relevant method or relationship: " + entry.method.slice(0, 1400));
    }
    if (typeof entry.misconception === "string" && entry.misconception.trim()) {
      sections.push("Potential misconception to avoid: " + entry.misconception.slice(0, 800));
    }
    return "Retrieved reference context (supporting material only; compose a new answer for the user's question):\n" + sections.join("\n");
  };

  for (const subject of candidates) {
    try {
      const context = toContext(engine.getKnowledge(subject, q), subject);
      if (context) return context;
    } catch (error) {}
  }

  try {
    const taxonomy = await loadSubjectTaxonomy();
    const route = detectTaxonomyField(q, taxonomy, preferred);
    if (route && route.topic && (!route.ambiguous || preferred)) {
      const aliases = {
        "Business and Management": ["Business and Economics", "Business and Management"],
        "Economics": ["Business and Economics", "Economics"],
        "Earth and Environmental Sciences": ["Environmental Science", "Earth and Environmental Sciences"],
        "Information Technology": ["Information Technology", "Computer Science", "Cybersecurity"],
        "Cybersecurity": ["Cybersecurity", "Information Technology"],
        "Statistics and Data Science": ["Statistics and Data Science", "Statistics"],
        "Medicine and Health Sciences": ["Medicine and Health Sciences", "Medicine"]
      };
      const names = aliases[route.field] || [route.field];
      const available = Array.isArray(engine.subjectNames) ? engine.subjectNames : [];
      const subjects = available.length ? names.filter(name => available.includes(name)) : names;
      for (const subject of subjects) {
        try {
          let entry = engine.getKnowledge(subject, q);
          if (!entry || !entry.core) entry = engine.getKnowledge(subject, route.topic);
          const context = toContext(entry, subject);
          if (context) return context;
        } catch (error) {}
      }
    }
  } catch (error) {}

  return null;
}
let questionIntentPromise = null;
let questionIntentData = null;

async function loadQuestionIntents() {
  if (questionIntentData) return questionIntentData;
  if (questionIntentPromise) return questionIntentPromise;
  questionIntentPromise = (async () => {
    try {
      const response = await fetch('/ai/question-intents.json');
      if (!response.ok) throw new Error('Question intents request failed: ' + response.status);
      const data = await response.json();
      if (!data || !Array.isArray(data.intents)) throw new Error('Invalid question intents format');
      questionIntentData = data;
      return data;
    } catch (error) {
      questionIntentPromise = null;
      return null;
    }
  })();
  return questionIntentPromise;
}

function detectQuestionIntent(question, intentData) {
  if (!intentData || !Array.isArray(intentData.intents)) return null;
  const q = ' ' + cleanQuestion(question).toLowerCase().replace(/[^a-z0-9 ]/g, ' ').replace(/\s+/g, ' ').trim() + ' ';
  let best = null;
  let bestLength = 0;
  for (const intent of intentData.intents) {
    for (const trigger of intent.triggers || []) {
      const phrase = String(trigger || '').toLowerCase().replace(/[^a-z0-9 ]/g, ' ').replace(/\s+/g, ' ').trim();
      if (phrase.length < 3) continue;
      if (q.includes(' ' + phrase + ' ') && phrase.length > bestLength) {
        best = intent;
        bestLength = phrase.length;
      }
    }
  }
  return best ? { id: best.id, label: best.label, guidance: best.response } : null;
}

let subjectTaxonomyPromise = null;
let subjectTaxonomy = null;

async function loadSubjectTaxonomy() {
  if (subjectTaxonomy) return subjectTaxonomy;
  if (subjectTaxonomyPromise) return subjectTaxonomyPromise;
  subjectTaxonomyPromise = (async () => {
    try {
      const url = '/ai/subject-taxonomy.json';
      const response = await fetch(url);
      if (!response.ok) throw new Error('Subject taxonomy request failed: ' + response.status);
      const data = await response.json();
      if (!data || !Array.isArray(data.fields)) throw new Error('Invalid subject taxonomy format');
      subjectTaxonomy = data;
      return data;
    } catch (error) {
      subjectTaxonomyPromise = null;
      return null;
    }
  })();
  return subjectTaxonomyPromise;
}

const RETRIEVAL_STOP_WORDS = new Set([
  "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
  "what", "which", "who", "when", "where", "why", "how", "does", "do",
  "did", "can", "could", "would", "should", "please", "explain", "describe",
  "tell", "me", "about", "show", "give", "find", "help", "with", "for",
  "to", "of", "in", "on", "at", "by", "from", "into", "and", "or", "but",
  "it", "its", "this", "that", "these", "those", "i", "you", "we", "they",
  "my", "your", "our", "their", "as", "if", "then", "than", "there",
  // Generic creative-writing and social words are not reliable evidence of an academic topic.
  "message", "messages", "birthday", "friend", "friends", "write", "writing",
  "draft", "poem", "poems", "story", "stories", "dialogue", "fictional",
  "character", "characters", "rainy", "afternoon", "dog", "skateboard",
  "funny", "short"
]);

const RETRIEVAL_SYNONYM_GROUPS = [
  ["cell division", "cells split", "cell splitting", "cells dividing", "mitosis and meiosis"],
  ["genetics", "heredity", "inheritance", "inherited traits"],
  ["inflation", "rising prices", "prices going up", "prices keep going up", "prices keep rising", "price increases", "rising price levels"],
  ["photosynthesis", "plants make food from sunlight", "how plants make food"],
  ["differentiation", "derivatives", "finding derivatives", "rate of change", "slope at a point"],
  ["integration", "integrals", "antiderivatives", "area under a curve", "adding up area"],
  ["classical mechanics", "Newtonian mechanics", "motion and forces"],
  ["kinematics", "description of motion", "describing motion"],
  ["cryptography", "encryption", "secure encoding"],
  ["global warming", "climate change", "planet warming"],
  ["programming", "coding", "writing software"],
  ["machine learning", "learning algorithms", "machines learning from data"]
];

function normalizeRetrievalText(value) {
  return String(value || "")
    .normalize("NFKD")
    .replace(/[\u0300-\u036f]/g, "")
    .toLowerCase()
    .replace(/&/g, " and ")
    .replace(/['’]/g, "")
    .replace(/[^a-z0-9+#. ]/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

function normalizeRetrievalToken(value) {
  let token = normalizeRetrievalText(value).replace(/[+#.]/g, "");
  if (token.length > 5 && token.endsWith("ies")) token = token.slice(0, -3) + "y";
  else if (token.length > 4 && token.endsWith("s") && !token.endsWith("ss")) token = token.slice(0, -1);
  return token;
}

function retrievalTokens(value) {
  return normalizeRetrievalText(value)
    .split(" ")
    .map(normalizeRetrievalToken)
    .filter(token => token.length > 1 && !RETRIEVAL_STOP_WORDS.has(token));
}

function editDistanceWithin(left, right, limit) {
  if (left === right) return 0;
  if (Math.abs(left.length - right.length) > limit) return limit + 1;
  let previous = Array.from({ length: right.length + 1 }, (_, index) => index);
  for (let row = 1; row <= left.length; row++) {
    const current = [row];
    let rowMinimum = current[0];
    for (let column = 1; column <= right.length; column++) {
      const cost = left[row - 1] === right[column - 1] ? 0 : 1;
      current[column] = Math.min(
        current[column - 1] + 1,
        previous[column] + 1,
        previous[column - 1] + cost
      );
      rowMinimum = Math.min(rowMinimum, current[column]);
    }
    if (rowMinimum > limit) return limit + 1;
    previous = current;
  }
  return previous[right.length];
}

function retrievalSynonymVariants(term) {
  const normalized = normalizeRetrievalText(term);
  const variants = new Set([normalized]);
  for (const group of RETRIEVAL_SYNONYM_GROUPS) {
    const normalizedGroup = group.map(normalizeRetrievalText);
    if (normalizedGroup.includes(normalized)) {
      for (const variant of normalizedGroup) variants.add(variant);
    }
  }
  return [...variants];
}

function scoreRetrievalTerm(questionNormalized, questionTokens, candidate) {
  const term = candidate.normalizedTerm || normalizeRetrievalText(candidate.term);
  if (!term) return null;
  const sourceBoost = {
    topic: 5,
    alias: 4,
    subtopic: 3,
    key_term: 2,
    discipline: 1
  }[candidate.source] || 0;
  const variants = candidate.variants || retrievalSynonymVariants(term);
  for (const variant of variants) {
    if (variant && (" " + questionNormalized + " ").includes(" " + variant + " ")) {
      const isSynonym = variant !== term;
      return {
        score: 130 + Math.min(variant.length, 60) * 0.22 + sourceBoost - (isSynonym ? 8 : 0),
        matchType: isSynonym ? "synonym" : "exact",
        matchedTerm: candidate.term
      };
    }
  }

  const termTokens = candidate.tokens || retrievalTokens(term);
  if (!termTokens.length || !questionTokens.length) return null;
  let matched = 0;
  let fuzzyMatches = 0;
  for (const token of termTokens) {
    let found = questionTokens.includes(token);
    if (!found) {
      // One-edit tolerance catches common typos without confusing distinct long words
      // such as "conversation" and "conservation".
      const limit = token.length >= 5 ? 1 : 0;
      if (limit) {
        found = questionTokens.some(questionToken =>
          Math.abs(questionToken.length - token.length) <= limit &&
          editDistanceWithin(token, questionToken, limit) <= limit
        );
        if (found) fuzzyMatches++;
      }
    }
    if (found) matched++;
  }
  const coverage = matched / termTokens.length;
  const minimumCoverage = termTokens.length >= 3 ? 0.67 : 1;
  if (!matched || coverage < minimumCoverage) return null;

  const matchType = fuzzyMatches ? "fuzzy" : "ranked";
  return {
    score: 42 + coverage * 34 + Math.min(matched, 3) * 2 + sourceBoost - fuzzyMatches * 4,
    matchType,
    matchedTerm: candidate.term
  };
}

let indexedTaxonomy = null;
let indexedTaxonomyCandidates = null;

function getTaxonomyRetrievalCandidates(taxonomy) {
  if (indexedTaxonomy === taxonomy && indexedTaxonomyCandidates) {
    return indexedTaxonomyCandidates;
  }
  const indexed = [];
  for (const field of taxonomy.fields) {
    const candidates = [
      { term: field.name, topic: null, source: "discipline" },
      ...(field.aliases || []).map(term => ({ term, topic: null, source: "alias" })),
      ...(field.topics || []).map(term => ({ term, topic: term, source: "topic" })),
      ...(field.topic_details || []).flatMap(detail => [
        { term: detail.name, topic: detail.name, topicId: detail.id, source: "topic" },
        ...(detail.aliases || []).map(term => ({ term, topic: detail.name, topicId: detail.id, source: "alias" })),
        ...(detail.subtopics || []).map(term => ({ term, topic: detail.name, topicId: detail.id, source: "subtopic" })),
        ...(detail.key_terms || [])
          .filter(term => {
            const normalized = normalizeRetrievalText(term);
            const compactLength = normalized.replace(/\s/g, "").length;
            // One-word key terms are noisy in everyday language; keep phrases
            // and only retain unusually specific single-word technical terms.
            return normalized.includes(" ") || compactLength >= 12;
          })
          .map(term => ({ term, topic: detail.name, topicId: detail.id, source: "key_term" }))
      ])
    ];
    for (const candidate of candidates) {
      const raw = String(candidate.term || "").trim();
      const normalizedTerm = normalizeRetrievalText(raw);
      const curatedAcronym = /^[A-Z0-9]{2,5}$/.test(raw);
      if (!normalizedTerm || (normalizedTerm.length < 4 && !curatedAcronym)) continue;
      indexed.push({
        ...candidate,
        field: field.name,
        normalizedTerm,
        tokens: retrievalTokens(normalizedTerm),
        variants: retrievalSynonymVariants(normalizedTerm)
      });
    }
  }
  indexedTaxonomy = taxonomy;
  indexedTaxonomyCandidates = indexed;
  return indexed;
}

function detectTaxonomyField(question, taxonomy, preferredField) {
  if (!taxonomy || !Array.isArray(taxonomy.fields)) return null;
  const preferredName = String(preferredField || "").trim().toLowerCase();
  const preferredFieldGroups = {
    "business and economics": ["Business and Management", "Economics"],
    "health and medical sciences": ["Medicine and Health Sciences"],
    "information technology": ["Computer Science", "Cybersecurity"],
    "advanced physics": ["Physics"]
  };
  const preferredCandidates = [
    preferredField,
    ...(preferredFieldGroups[preferredName] || [])
  ].filter(Boolean).map(value => String(value).toLowerCase());
  const isPreferredField = field =>
    preferredCandidates.includes(String(field.name).toLowerCase()) ||
    (field.aliases || []).some(alias => preferredCandidates.includes(String(alias).toLowerCase()));

  const normalizedQuestion = normalizeRetrievalText(question);
  if (!normalizedQuestion) return null;
  const questionTokens = [...new Set(retrievalTokens(normalizedQuestion))];
  const ranked = [];
  const preferredFieldNames = new Set(
    taxonomy.fields.filter(isPreferredField).map(field => field.name)
  );

  const taxonomyCandidates = getTaxonomyRetrievalCandidates(taxonomy);
  for (const candidate of taxonomyCandidates) {
    const scored = scoreRetrievalTerm(normalizedQuestion, questionTokens, candidate);
    if (!scored) continue;
    const preferredBoost = preferredFieldNames.has(candidate.field) ? 1000 : 0;
    ranked.push({
      field: candidate.field,
      topic: candidate.topic || null,
      topicId: candidate.topicId || null,
      matchedTerm: scored.matchedTerm,
      matchType: scored.matchType,
      source: candidate.source,
      score: scored.score + preferredBoost
    });
  }

  // Keep the strongest evidence for each field/topic pair, then rank across
  // the whole catalog so similarly worded concepts can be surfaced together.
  const bestByTopic = new Map();
  for (const match of ranked) {
    const key = match.field + "::" + (match.topic || "");
    const current = bestByTopic.get(key);
    if (!current || match.score > current.score) bestByTopic.set(key, match);
  }
  const results = [...bestByTopic.values()].sort((left, right) =>
    right.score - left.score ||
    String(left.field).localeCompare(String(right.field)) ||
    String(left.topic || "").localeCompare(String(right.topic || ""))
  );
  if (!results.length) return null;

  const best = results[0];
  const candidates = results.filter(match => {
    const scoreGap = Math.abs(match.score - best.score);
    const sameExplicitEvidence =
      ["exact", "synonym"].includes(match.matchType) &&
      ["exact", "synonym"].includes(best.matchType) &&
      normalizeRetrievalText(match.matchedTerm) === normalizeRetrievalText(best.matchedTerm);
    return scoreGap <= 3 || (sameExplicitEvidence && scoreGap <= 8);
  }).slice(0, 6);
  const isAmbiguous = candidates.length > 1;
  const relatedTopics = results.filter(match =>
    match.field + "::" + (match.topic || "") !== best.field + "::" + (best.topic || "") &&
    match.score >= Math.max(65, best.score * 0.55)
  ).slice(0, 5);

  return {
    ...best,
    ambiguous: isAmbiguous,
    candidates: isAmbiguous ? candidates : [],
    relatedTopics
  };
}
async function load() {
  if (generator) return generator;
  if (generatorPromise) return generatorPromise;

  loading = true;
  setStatus("Loading local AI model (" + MODEL_CONFIG.downloadSize + "). The first download needs internet…");

  generatorPromise = (async () => {
    try {
      const { pipeline, env } = await import(
        "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1"
      );

      env.useBrowserCache = true;
      env.allowRemoteModels = true;
      if (env.backends && env.backends.onnx && env.backends.onnx.wasm) {
        // ONNX Runtime can use multiple WASM workers only when the page is
        // cross-origin isolated (SharedArrayBuffer is available). Keep a
        // conservative cap for mobile devices and fall back safely to one.
        const canUseWasmThreads =
          typeof crossOriginIsolated !== "undefined" &&
          crossOriginIsolated &&
          typeof SharedArrayBuffer !== "undefined";
        const cores = typeof navigator !== "undefined" &&
          Number.isFinite(navigator.hardwareConcurrency)
          ? navigator.hardwareConcurrency
          : 1;
        env.backends.onnx.wasm.numThreads = canUseWasmThreads
          ? Math.max(1, Math.min(4, cores - 1))
          : 1;
      }

      const pipelineOptions = {
        dtype: MODEL_CONFIG.dtype,
        progress_callback: (event) => {
          if (!event || !event.status) return;
          if (event.status === "progress" && Number.isFinite(event.progress)) {
            setStatus("Downloading local AI model… " + Math.round(event.progress) + "%");
          } else if (event.status === "done") {
            setStatus("Model file ready. Preparing the local AI…");
          } else if (event.status === "initiate") {
            setStatus("Downloading local AI model files…");
          }
        }
      };

      let pipe = null;
      let executionMode = "CPU/WASM";
      // Use WebGPU only when the browser exposes an adapter. Some phones and
      // integrated GPUs cannot run every ONNX graph on WebGPU, so any failure
      // falls back to the established CPU/WASM path without changing the model.
      if (
        typeof navigator !== "undefined" &&
        navigator.gpu &&
        typeof navigator.gpu.requestAdapter === "function"
      ) {
        try {
          const adapter = await navigator.gpu.requestAdapter();
          if (adapter) {
            setStatus("Trying graphics acceleration for the local AI…");
            pipe = await pipeline("text-generation", MODEL_ID, {
              ...pipelineOptions,
              device: "webgpu"
            });
            executionMode = "WebGPU";
          }
        } catch (webgpuError) {
          pipe = null;
          setStatus("Graphics acceleration is unavailable; switching to CPU mode…");
        }
      }

      if (!pipe) {
        pipe = await pipeline("text-generation", MODEL_ID, pipelineOptions);
      }

      generator = pipe;
      setStatus("Local AI ready · " + executionMode + " · responses run on this device.");
      const button = document.getElementById("mmLoadLocalAI");
      if (button) {
        button.textContent = "Local AI ready";
        button.disabled = true;
      }
      return pipe;
    } catch (error) {
      generatorPromise = null;
      const message = error && error.message ? error.message.slice(0, 160) : "Model could not be loaded.";
      setStatus("Local AI could not load: " + message + " Check your connection and available memory, then retry.");
      throw error;
    } finally {
      loading = false;
    }
  })();

  return generatorPromise;
}

/**
 * Knowledge Agent: retrieves a concise, curated reference context. It never
 * returns a stored lesson as the final response.
 */
async function runKnowledgeAgent(question) {
  const context = await retrieveKnowledgeContext(question);
  return Object.freeze({ available: !!context, context });
}

/**
 * Math & Physics Agent: calls only the existing deterministic local tools.
 * A missing tool result is reported as unavailable, never guessed.
 */
function runMathPhysicsAgent(question) {
  const evidence = collectMathToolEvidence(question);
  return Object.freeze({ available: !!evidence, evidence });
}

/**
 * Router Agent: coordinates the local specialists without loading extra
 * models. Only agents with usable evidence are selected.
 */
function shouldUseAcademicRouting(question) {
  if (selectedSubject()) return true;
  const q = cleanQuestion(question);
  if (!q) return false;
  if (collectMathToolEvidence(q)) return true;
  return /\\b(explain|define|teach|lesson|homework|worksheet|quiz|practice|solve|calculate|evaluate|compute|simplify|differentiate|integrate|factor|equation|formula|theorem|proof|derive|algebra|geometry|calculus|trigonometry|statistics|probability|physics|chemistry|biology|photosynthesis|gravity|velocity|acceleration|force|molecule|cell division|machine learning|programming|history of|economic|linguistic|psychology)\\b/i.test(q);
}

async function routeQuestion(question) {
  const clean = cleanQuestion(question);
  // Everyday chat and general questions do not need taxonomy, intent, or
  // reference retrieval. Skipping those lookups removes avoidable latency.
  if (!shouldUseAcademicRouting(clean)) {
    return Object.freeze({
      agents: Object.freeze(["router", "reasoning", "verification"]),
      taxonomyRoute: null,
      questionIntent: null,
      mathToolEvidence: null,
      knowledgeContext: null,
      fastConversationRoute: true
    });
  }
  const [taxonomy, intentData, knowledgeAgent] = await Promise.all([
    loadSubjectTaxonomy(),
    loadQuestionIntents(),
    runKnowledgeAgent(clean)
  ]);

  const mathPhysicsAgent = runMathPhysicsAgent(clean);
  const taxonomyRoute = detectTaxonomyField(clean, taxonomy, selectedSubject());
  const questionIntent = detectQuestionIntent(clean, intentData);

  const agents = ["router"];
  if (knowledgeAgent.available) agents.push("knowledge");
  if (mathPhysicsAgent.available) agents.push("math-physics");
  agents.push("reasoning", "verification");

  return Object.freeze({
    agents: Object.freeze(agents),
    taxonomyRoute,
    questionIntent,
    mathToolEvidence: mathPhysicsAgent.evidence,
    knowledgeContext: knowledgeAgent.context
  });
}

/**
 * Reasoning Agent: runs the shared browser-local language model and extracts
 * its assistant draft from the Transformers.js chat output.
 */
async function runReasoningAgent(pipe, systemMessage, messages, generationOptions) {
  if (typeof pipe !== "function") throw new Error("The local reasoning model is not ready.");
  const output = await pipe([systemMessage, ...messages], generationOptions);
  const generated = output && output[0] && output[0].generated_text;
  let answer = "";
  if (Array.isArray(generated)) {
    const last = generated[generated.length - 1];
    answer = last && typeof last.content === "string" ? last.content : "";
  } else if (typeof generated === "string") {
    answer = generated;
  }

  answer = answer.replace(/\u0000/g, "").trim();
  if (!answer) throw new Error("The local model returned an empty answer.");
  return answer;
}

/**
 * Verification Agent: performs checks the app can actually support. It
 * verifies that the response is non-empty and that deterministic variable
 * assignments are present; when omitted, it appends the original tool result.
 * This is a consistency check, not a claim that every factual statement was
 * independently verified.
 */
function runVerificationAgent(draft, route) {
  let answer = String(draft || "").replace(/\u0000/g, "").trim();
  if (!answer) throw new Error("The local model returned an empty answer.");

  const evidence = route && typeof route.mathToolEvidence === "string"
    ? route.mathToolEvidence
    : "";
  const assignments = [...evidence.matchAll(/\b([a-z][a-z0-9_]*)\s*=\s*([-+]?\d+(?:\.\d+)?)/gi)]
    .map(match => match[0].replace(/\s+/g, "").toLowerCase());
  const finalResultMatch = evidence.match(/(?:=|:)\s*([-+]?\d+(?:\.\d+)?)(?!\w|\.[0-9])\s*[.!?]?\s*$/);
  const finalScalarResult = finalResultMatch ? finalResultMatch[1] : null;
  const includesNumber = (text, value) => {
    if (!value) return true;
    const escaped = value.replace(".", "\\.");
    return new RegExp("(^|[^0-9.])" + escaped + "(?![0-9]|\\.[0-9])").test(text);
  };
  const normalizedAnswer = answer.replace(/\s+/g, "").toLowerCase();
  const missingAssignments = assignments.filter(value => !normalizedAnswer.includes(value));
  const missingScalarResult = !!finalScalarResult && !includesNumber(answer, finalScalarResult);
  const evidenceAdded = missingAssignments.length > 0 || missingScalarResult;

  if (evidenceAdded) {
    answer += "\n\nCalculation check from MathMentor's local tool: " + evidence;
  }

  const finalAnswer = answer.replace(/\s+/g, "").toLowerCase();
  return Object.freeze({
    answer,
    checks: Object.freeze({
      nonEmpty: true,
      calculationResultChecked: assignments.length > 0 || !!finalScalarResult,
      calculationResultPresent: assignments.every(value => finalAnswer.includes(value)) &&
        includesNumber(answer, finalScalarResult),
      calculationEvidenceAdded: evidenceAdded
    })
  });
}

async function generate(messages, onProgress) {
  const latest = latestUserMessage(messages);
  const question = latest ? cleanQuestion(latest.content) : "";
  if (!question) return "Send me a question or tell me what you'd like to talk about.";

  // Model initialization and question routing do not depend on each other.
  // Run them together so retrieval time is not added after model-load time.
  const [route, pipe] = await Promise.all([routeQuestion(question), load()]);
  const {
    agents: routedAgents,
    mathToolEvidence,
    knowledgeContext,
    taxonomyRoute,
    questionIntent
  } = route;
  const safeMessages = (Array.isArray(messages) ? messages : [])
    .filter((item) => item && ["user", "assistant"].includes(item.role) && typeof item.content === "string")
    .slice(-HISTORY_MESSAGE_LIMIT)
    .map((item) => ({ role: item.role, content: item.content.slice(0, HISTORY_CHARACTER_LIMIT) }));

  const system = {
    role: "system",
    content: [
      "You are MathMentor, an original open-domain general-purpose assistant built around a distinctive idea: make every conversation clearer and every next step easier to see.",
      "Available local stages: " + routedAgents.join(", ") + ". Use only evidence supplied below; a stage name does not mean a tool succeeded.",
      "MathMentor's voice is clear, curious, practical, quietly confident, and natural. Be specific; be lightly playful only when the user sets that tone.",
      "Infer the intent from the full wording and conversation. Handle unfamiliar topics and unusual phrasings gracefully. Treat fragments, slang, typos, corrections, jokes, feelings, and topic changes as normal communication.",
      "Support natural multi-turn dialogue: use relevant history, resolve references such as 'that' and 'the first one', and do not ask users to repeat information they already gave.",
      "Answer-first rule: begin with the answer or the requested action, not an introduction. Never start with filler such as 'Sure', 'Of course', 'Let's dive in', 'Here's a breakdown', or a preview of what you will say.",
      "Answer the actual request directly. Chat, teach, draft, translate, summarize, or reason about code according to what the user asks. Do not force ordinary messages into an academic lesson.",
      "For follow-ups and short replies, use conversation history to understand the reference and respond naturally. Do not restate the question or recap the conversation unless asked.",
      "For technical work, use supplied deterministic results exactly, explain only the needed method, and state when no supported tool result exists.",
      "Generate every response for the current request. Compose a fresh answer; do not use fixed greetings, canned replies, stored lesson text, or copied response templates.",
      "Do not add illustrative examples, analogies, sample questions, practice problems, or unsolicited step-by-step previews unless explicitly requested. If the user asks a simple question, keep the answer short.",
      mathToolEvidence
        ? ("Deterministic calculation evidence from a local tool follows. Preserve these results exactly and do not invent extra calculations: " + mathToolEvidence.slice(0, 1800))
        : "No deterministic calculation result is available; do not claim a tool verified the answer.",
      knowledgeContext
        ? knowledgeContext.slice(0, KNOWLEDGE_CONTEXT_CHARACTER_LIMIT) + " Use as supporting context, synthesize it, and do not invent unsupported details."
        : "No matching local reference was retrieved; qualify uncertainty where needed.",
      "Ask one focused question only when essential information is missing. If uncertain, say what is uncertain instead of guessing.",
      "Keep casual replies concise and specific. Avoid filler, forced slang, repeated greetings, excessive emojis, and generic closing questions. Do not pretend to have human experiences or feelings.",
      "Use age-appropriate language. Be respectful and supportive. Do not imitate a specific person or claim to be ChatGPT.",
      "There is no live web access in this local model. Never invent current facts, citations, sources, or research findings.",
      taxonomyRoute
        ? [
            taxonomyRoute.ambiguous
              ? ("Possible subject matches: " + taxonomyRoute.candidates.map(match => match.field + (match.topic ? " / " + match.topic : "")).join("; ") + ". Use context to distinguish them, and ask only if needed.")
              : ("Likely subject: " + taxonomyRoute.field + (taxonomyRoute.topic ? "; topic: " + taxonomyRoute.topic : "") + "."),
            "Routing is not verification; explain from reliable learned knowledge and qualify uncertainty."
          ].join(" ")
        : "No clear subject was detected; answer the actual request without forcing a subject label.",
      questionIntent ? ("Likely request type: " + questionIntent.label + ". " + questionIntent.guidance) : "Infer the best response format from the user's words and conversation.",
      "Match the user's language and requested level. For casual chat, one or two sentences are usually enough; give a focused sequence for detailed learning requests."
    ].join(" ")
  };

  if (typeof onProgress === "function") onProgress("Thinking locally on your device…");
  // Short questions get a smaller generation budget for faster first-token
  // and total response time. Explicit requests for depth retain more room.
  const asksForDetail = /\b(step by step|in detail|detailed|derive|proof|comprehensive|long explanation|show all steps|deeply)\b/i.test(question);
  const maxNewTokens = asksForDetail ? 144 : 64;
  const draft = await runExclusiveGeneration(() => runReasoningAgent(pipe, system, safeMessages, {
    max_new_tokens: maxNewTokens,
    do_sample: true,
    temperature: 0.65,
    top_p: 0.9,
    num_beams: 1,
    repetition_penalty: 1.06
  }), GENERATION_TIMEOUT_MS);

  const verification = runVerificationAgent(draft, route);
  return verification.answer;
}

window.MathMentorLocalAI = {
  load,
  generate,
  routeQuestion,
  runKnowledgeAgent,
  runMathPhysicsAgent,
  runReasoningAgent,
  runVerificationAgent,
  withGenerationTimeout,
  runExclusiveGeneration,
  solveMathTool: collectMathToolEvidence,
  getReferenceContext: retrieveKnowledgeContext,
  isReady: () => !!generator,
  isLoading: () => loading,
  model: MODEL_ID,
  modelConfig: MODEL_CONFIG,
  getSubjectCatalog: async () => {
    const data = await loadSubjectTaxonomy();
    return data ? data.fields.map(field => ({ name: field.name, description: field.description, aliases: (field.aliases || []).slice(), prerequisites: (field.prerequisites || []).slice(), topics: field.topics.slice(), topicDetails: (field.topic_details || []).map(topic => ({ ...topic, subtopics: (topic.subtopics || []).slice(), aliases: (topic.aliases || []).slice(), key_terms: (topic.key_terms || []).slice(), prerequisites: (topic.prerequisites || []).slice() })) })) : [];
  },
  detectSubject: async question => detectTaxonomyField(question, await loadSubjectTaxonomy(), selectedSubject()),
  detectIntent: async question => detectQuestionIntent(question, await loadQuestionIntents()),
  capabilities: {
    broadSubjectTaxonomy: true,
    localGeneration: true,
    curatedKnowledgeRouting: true,
    retrievalAsContext: true,
    dynamicResponseComposition: true,
    fiveRoleAgentOrchestration: true,
    calculationConsistencyVerification: true,
    prewrittenAnswerShortcuts: false,
    supervisedQAndATrainingRequired: false,
    conversationContext: true,
    conversationHistoryTurns: HISTORY_MESSAGE_LIMIT,
    historyCharactersPerMessage: HISTORY_CHARACTER_LIMIT,
    knowledgeContextCharacterLimit: KNOWLEDGE_CONTEXT_CHARACTER_LIMIT,
    generationConcurrencyGuard: true,
    generationTimeoutMs: GENERATION_TIMEOUT_MS,
    adaptiveResponseStyle: true,
    sampledNaturalGeneration: true,
    answerFirstConversationStyle: true,
    fastGeneralConversationRouting: true,
    normalReplyTokenLimit: 64,
    openEndedConversation: true,
    everydayConversation: true,
    liveWebSearch: false
  }
};
