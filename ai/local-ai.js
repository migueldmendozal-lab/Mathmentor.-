/* MathMentor on-device answer engine.
 * The curated teaching libraries are checked before the small generative model.
 * Generation stays in this browser; no prompts are sent to an AI provider.
 */
const MODEL_ID = "onnx-community/SmolLM2-135M-Instruct-ONNX";
let generatorPromise = null;
let generator = null;
let loading = false;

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

function answerCommonQuestion(question) {
  const q = cleanQuestion(question).toLowerCase().replace(/[.!?]+$/, "");
  if (!q) return null;

  const exact = [
    [/^(hi|hello|hey|hiya|howdy)( there)?$/, "Hey! I'm MathMentor. What would you like to explore today? I can explain topics, solve problems, help with coding and writing, or just chat."],
    [/^(good morning|good afternoon|good evening)$/, "Hello! I hope your day is going well. What can I help you with?"],
    [/^(what's up|whats up|sup)$/, "I'm here and ready to help. What's on your mind?"],
    [/^(how are you|how're you|hows it going)$/, "I'm ready to help and have a conversation. How can I make your day easier?"],
    [/^(who are you|what are you|what is your name|what's your name|whats your name)$/, "I'm MathMentor, a local-first AI learning and general-purpose assistant. I can answer questions, explain concepts, work through problems, and help with writing and coding."],
    [/^(what can you do|what can you help me with|how can you help me)$/, "I can help with school and university subjects, general knowledge, explanations, maths, science, coding, writing, translation, summaries, brainstorming, and study support. I can make mistakes, especially on specialized questions, so important answers should be checked."],
    [/^(are you human|are you a real person|are you alive)$/, "I'm an AI assistant, not a person. My language model runs in your browser on this device."],
    [/^(are you sentient|do you have feelings|do you have emotions)$/, "I don't have consciousness or feelings. I generate text responses based on the message and the information available to me."],
    [/^(thank you|thanks|thx|ty|thanks a lot)$/, "You're welcome! What would you like to work on next?"],
    [/^(bye|goodbye|see you|see ya|talk later)$/, "See you! Come back whenever you have another question."],
    [/^(tell me a joke|make me laugh|joke please)$/, "Why did the math book look worried? It had too many problems. 😄"],
    [/^(are you free|does this cost money|is this free)$/, "This version is designed to use a local model in your browser without a paid AI API. The first model download needs internet data, and the browser needs enough storage and memory."],
    [/^(can you answer advanced questions|can you answer expert questions|can you answer university questions)$/, "I can use MathMentor's subject libraries and local model to help with advanced and university-level topics. My coverage and accuracy are not unlimited, though. For frontier research or highly specialized problems, I'll try to explain what I can and identify uncertainty instead of pretending to know."],
    [/^(do you use the internet|are you browsing|can you browse the web)$/, "This local chat engine does not currently browse the web. Its generated answers run on this device, using the built-in knowledge available in MathMentor."],
    [/^(what is your model|which model are you using)$/, "The current local language model is SmolLM2-135M-Instruct in 4-bit ONNX format. MathMentor also has separate curated knowledge and specialist solving tools."]
  ];

  for (const [pattern, answer] of exact) {
    if (pattern.test(q)) return answer;
  }
  return null;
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

function answerFromKnowledge(question, history) {
  const q = cleanQuestion(question);
  const followUp = /^(why|how so|explain that|what do you mean|i don't get it|i dont get it|again|continue|more|more detail|simpler|make it easier|give an example|another example|show steps|step by step|quiz me|practice me|harder|next one|go deeper)[.!? ]*$/i.test(q);

  if (followUp && typeof window.explainWithBuiltInTutor === "function") {
    try {
      const answer = window.explainWithBuiltInTutor(q, history);
      if (isUsableBuiltInAnswer(answer)) return answer;
    } catch (error) {}
  }

  const mathIntent = /\b(solve|calculate|evaluate|compute|simplify|differentiate|derivative|integrate|integral|factor|expand|matrix|determinant|probability|statistics|equation|quadratic|linear system|acceleration|velocity|force|momentum|energy|circuit|ohm.s law)\b|(?:\d\s*[+\-*/^=]\s*\d)|(?:\d+(?:\.\d+)?\s*%\s*(?:of\b)?)/i.test(q);
  if (mathIntent && typeof window.explain === "function") {
    try {
      const answer = window.explain(q);
      if (isUsableBuiltInAnswer(answer)) return answer;
    } catch (error) {}
  }

  const engine = window.mmDeepMathLocalEngineV6;
  if (engine && typeof engine.getKnowledge === "function") {
    const preferred = selectedSubject();
    let detected = null;
    try {
      if (typeof engine.resolveSubject === "function") detected = engine.resolveSubject(q);
    } catch (error) {}

    const candidates = [];
    if (preferred) candidates.push(preferred);
    if (detected && detected.subject && !candidates.includes(detected.subject)) {
      candidates.push(detected.subject);
    }

    for (const subject of candidates) {
      try {
        const entry = engine.getKnowledge(subject, q);
        if (entry && entry.core) {
          let answer = entry.title + "\n\n" + entry.core;
          if (entry.method) answer += "\n\nHow to apply it\n" + entry.method;
          if (entry.misconception) answer += "\n\nCommon misunderstanding\n" + entry.misconception;
          if (entry.example) answer += "\n\nWorked example\n" + entry.example;
          answer += "\n\nI can go deeper into the assumptions, derivation, applications, or limitations of this topic.";
          return answer;
        }
      } catch (error) {}
    }
  }

  if (typeof window.explainWithBuiltInTutor === "function") {
    try {
      const answer = window.explainWithBuiltInTutor(q, history);
      if (isUsableBuiltInAnswer(answer)) return answer;
    } catch (error) {}
  }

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

function detectTaxonomyField(question, taxonomy, preferredField) {
  if (!taxonomy || !Array.isArray(taxonomy.fields)) return null;
  const preferredName = String(preferredField || '').trim().toLowerCase();
  const preferredFieldGroups = {
    'business and economics': ['Business and Management', 'Economics'],
    'health and medical sciences': ['Medicine and Health Sciences'],
    'information technology': ['Computer Science', 'Cybersecurity'],
    'advanced physics': ['Physics']
  };
  const preferredCandidates = [
    preferredField,
    ...(preferredFieldGroups[preferredName] || [])
  ].filter(Boolean).map(value => String(value).toLowerCase());
  const isPreferredField = field =>
    preferredCandidates.includes(String(field.name).toLowerCase()) ||
    (field.aliases || []).some(alias => preferredCandidates.includes(String(alias).toLowerCase()));
  const normalized = ' ' + cleanQuestion(question).normalize("NFKD").replace(/[\u0300-\u036f]/g, '').toLowerCase().replace(/&/g, ' and ').replace(/[^a-z0-9+#. ]/g, ' ').replace(/\s+/g, ' ').trim() + ' ';
  let best = null;
  let bestScore = 0;
  let bestMatches = [];
  const addBestMatch = match => {
    const key = match.field + "::" + (match.topic || "");
    if (!bestMatches.some(item => item.field + "::" + (item.topic || "") === key)) {
      bestMatches.push(match);
    }
  };
  for (const field of taxonomy.fields) {
    const candidates = [
      { term: field.name, topic: null },
      ...(field.aliases || []).map(term => ({ term, topic: null })),
      ...(field.topics || []).map(topic => ({ term: topic, topic })),
      ...(field.topic_details || []).flatMap(detail => [
        ...(detail.aliases || []).map(term => ({ term, topic: detail.name, topicId: detail.id })),
        ...(detail.subtopics || []).map(term => ({ term, topic: detail.name, topicId: detail.id })),
        ...(detail.key_terms || [])
          .filter(term => String(term).trim().length >= 8 || String(term).includes(' '))
          .map(term => ({ term, topic: detail.name, topicId: detail.id }))
      ])
    ];
    for (const candidate of candidates) {
      const rawTerm = String(candidate.term || '').trim();
      const term = rawTerm.toLowerCase();
      // Keep short, explicitly curated acronyms such as AI, NLP, RAG, GIS,
      // GDP, and OOP eligible without matching arbitrary short words.
      const isCuratedAcronym = /^[A-Z0-9]{2,5}$/.test(rawTerm);
      if (term.length < 4 && !isCuratedAcronym) continue;
      const normalizedTerm = term.replace(/[^a-z0-9+#. ]/g, ' ').replace(/\s+/g, ' ').trim();
      if (!normalized.includes(' ' + normalizedTerm + ' ')) continue;
      const score = term.length + (term === String(field.name).toLowerCase() ? 4 : 0) + (isPreferredField(field) ? 1000 : 0);
      const match = { field: field.name, topic: candidate.topic, topicId: candidate.topicId || null };
      if (score > bestScore) {
        best = match;
        bestScore = score;
        bestMatches = [match];
      } else if (score === bestScore) {
        addBestMatch(match);
      }
    }
  }
  if (!best) return null;
  return {
    ...best,
    ambiguous: bestMatches.length > 1,
    candidates: bestMatches
  };
}
async function load() {
  if (generator) return generator;
  if (generatorPromise) return generatorPromise;

  loading = true;
  setStatus("Loading local AI model (~181 MB). The first download needs internet…");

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

      const pipe = await pipeline("text-generation", MODEL_ID, {
        dtype: "q4",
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
      });

      generator = pipe;
      setStatus("Local AI ready · responses run on this device.");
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

async function generate(messages, onProgress) {
  const latest = latestUserMessage(messages);
  const question = latest ? cleanQuestion(latest.content) : "";
  if (!question) return "Send me a question or tell me what you'd like to talk about.";

  const commonAnswer = answerCommonQuestion(question);
  if (commonAnswer) return commonAnswer;

  const builtInAnswer = answerFromKnowledge(question, messages);
  if (builtInAnswer) return builtInAnswer;

  const [taxonomy, intentData] = await Promise.all([loadSubjectTaxonomy(), loadQuestionIntents()]);
  const taxonomyRoute = detectTaxonomyField(question, taxonomy, selectedSubject());
  const questionIntent = detectQuestionIntent(question, intentData);
  const pipe = await load();
  const safeMessages = (Array.isArray(messages) ? messages : [])
    .filter((item) => item && ["user", "assistant"].includes(item.role) && typeof item.content === "string")
    // Keep only the most recent turns needed for conversational continuity.
    .slice(-4)
    .map((item) => ({ role: item.role, content: item.content.slice(0, 500) }));

  const system = {
    role: "system",
    content: [
      "You are MathMentor, a helpful all-purpose learning and conversation assistant.",
      "Answer the latest user question directly. Do not claim you can only answer mathematics.",
      taxonomyRoute
        ? (taxonomyRoute.ambiguous
          ? ("Potentially overlapping subject matches: " + taxonomyRoute.candidates.map(match => match.field + (match.topic ? " / " + match.topic : "")).join("; ") + ". Use the wording and conversation to distinguish them. If the distinction matters and is unclear, ask one focused clarification instead of pretending the route is certain.")
          : ("Likely knowledge field: " + taxonomyRoute.field + (taxonomyRoute.topic ? "; likely topic: " + taxonomyRoute.topic : "") + ". Use relevant established knowledge and explain uncertainty; this label is a routing hint, not evidence that a fact is verified."))
        : "No specific subject field was confidently detected; answer the user’s actual question without forcing it into a subject.",
      questionIntent ? ("Likely request intent: " + questionIntent.label + ". " + questionIntent.guidance) : "Infer the user's intended response format from the wording and conversation.",
      "Support school subjects, university topics, general knowledge, languages, writing, programming, science, humanities, and everyday conversation.",
      "Use the user's requested level: beginner, intermediate, advanced, university, or expert.",
      "For advanced questions, define technical terms, state assumptions, show the reasoning, and distinguish established knowledge from uncertainty.",
      "For calculations, show steps and check the result. Never invent citations, live facts, sources, or research findings.",
      "Use the preceding conversation to understand short follow-ups such as 'why?', 'simpler', and 'give an example'.",
      "If the question is ambiguous, ask one focused clarification. If you do not know, say what is uncertain rather than making up an answer.",
      "Be natural, friendly, clear, and age-appropriate. Answer in the user's language."
    ].join(" ")
  };

  if (typeof onProgress === "function") onProgress("Thinking locally on your device…");
  // Short questions get a smaller generation budget for faster first-token
  // and total response time. Explicit requests for depth retain more room.
  const asksForDetail = /\b(step by step|in detail|detailed|derive|proof|comprehensive|long explanation|show all steps|deeply)\b/i.test(question);
  const maxNewTokens = asksForDetail ? 220 : 128;
  const output = await pipe([system, ...safeMessages], {
    max_new_tokens: maxNewTokens,
    do_sample: false,
    num_beams: 1,
    repetition_penalty: 1.1
  });

  const generated = output && output[0] && output[0].generated_text;
  let answer = "";
  if (Array.isArray(generated)) {
    const last = generated[generated.length - 1];
    answer = last && typeof last.content === "string" ? last.content : "";
  } else if (typeof generated === "string") {
    answer = generated;
  }

  answer = answer.trim();
  if (!answer) throw new Error("The local model returned an empty answer.");
  return answer;
}

window.MathMentorLocalAI = {
  load,
  generate,
  isReady: () => !!generator,
  isLoading: () => loading,
  model: MODEL_ID,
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
    conversationContext: true,
    liveWebSearch: false
  }
};
