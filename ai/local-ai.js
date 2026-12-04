/* MathMentor on-device answer engine.
 * The curated teaching libraries are checked before the small generative model.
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
    [/^(may|can|could|will) (u|you) help me( please)?$/, "Of course! What do you need help with? You can ask me anything, or tell me what's going on."],
    [/^(help me|i need help|i need some help)( please)?$/, "Of course. What do you need help with? Tell me a little about it and we'll work through it together."],
    [/^(are you human|are you a real person|are you alive)$/, "I'm an AI assistant, not a person. My language model runs in your browser on this device."],
    [/^(are you sentient|do you have feelings|do you have emotions)$/, "I don't have consciousness or feelings. I generate text responses based on the message and the information available to me."],
    [/^(thank you|thanks|thx|ty|thanks a lot)$/, "You're welcome! What would you like to work on next?"],
    [/^(bye|goodbye|see you|see ya|talk later)$/, "See you! Come back whenever you have another question."],
    [/^(tell me a joke|make me laugh|joke please)$/, "Why did the math book look worried? It had too many problems. 😄"],
    [/^(are you free|does this cost money|is this free)$/, "This version is designed to use a local model in your browser without a paid AI API. The first model download needs internet data, and the browser needs enough storage and memory."],
    [/^(can you answer advanced questions|can you answer expert questions|can you answer university questions)$/, "I can use MathMentor's subject libraries and local model to help with advanced and university-level topics. My coverage and accuracy are not unlimited, though. For frontier research or highly specialized problems, I'll try to explain what I can and identify uncertainty instead of pretending to know."],
    [/^(do you use the internet|are you browsing|can you browse the web)$/, "This local chat engine does not currently browse the web. Its generated answers run on this device, using the built-in knowledge available in MathMentor."],
    [/^(what is your model|which model are you using)$/, "The current local language model is " + MODEL_CONFIG.label + " in the browser's configured ONNX format. MathMentor also has separate curated knowledge and specialist solving tools."]
  ];

  for (const [pattern, answer] of exact) {
    if (pattern.test(q)) return answer;
  }
  return null;
}

function answerEverydayConversation(question) {
  const q = cleanQuestion(question)
    .toLowerCase()
    .replace(/\brn\b/g, "right now")
    .replace(/[’]/g, "'")
    .replace(/^[\s"'`]+|[\s"'`]+$/g, "")
    .replace(/[.!?,;:]+$/g, "")
    .replace(/\s+/g, " ");
  if (!q) return null;

  // Handle mixed greetings naturally, not only one-word greetings.
  if (/^(hi|hello|hey|hiya|howdy)( there)?[,\s]+(how are you|how're you|hows it going|what's up|whats up|wyd|what are you doing)\b/.test(q)) {
    return "Hey! I'm here and ready to chat. How are you doing?";
  }

  if (/^(wyd( right now)?|what are you doing( right now)?|what're you doing( right now)?|what are you up to( right now)?|what're you up to( right now)?)$/.test(q)) {
    return "I'm here in this chat, ready to talk or help with something. What are you up to?";
  }
  if (/^(wya|where are you|where are you at)$/.test(q)) {
    return "I'm here in this chat rather than in a physical place. What's up?";
  }
  if (/^(yo|sup|wassup|what'?s up|whats up)( (bro|dude|man|there|mathmentor))*$/.test(q)) {
    return "Hey! I'm here. What's on your mind?";
  }
  if (/^(how('?s| is) your day( going)?|how was your day|how have you been|how are things|how are you doing|how're you doing)$/.test(q)) {
    return "I don't experience days like a person does, but I'm here and ready to chat. How has your day been?";
  }
  if (/^(can we talk|talk to me|i need someone to talk to|are you free to chat)$/.test(q)) {
    return "Of course. What's on your mind?";
  }
  if (/^(are you there|you there)$/.test(q)) {
    return "Yep, I'm here. What's up?";
  }
  if (/^(i'?m bored|im bored|bored rn|i have nothing to do)$/.test(q)) {
    return "We can fix that. Want a quick word game, a random interesting fact, or just a casual chat?";
  }
  if (/^(lol+|lmao+|haha+|hehe+|😂+|😭+)$/.test(q)) {
    return "Haha 😄 What happened?";
  }
  if (/^(bruh|bro|dude|nah bro|no way)$/.test(q)) {
    return "What's going on? 😄";
  }
  if (/^(ok|okay|alright|alr|got it|cool|nice|sure|yep|yeah|yup|sounds good)$/.test(q)) {
    return "Sounds good. What should we tackle next?";
  }
  if (/^(nah|nope|not really)$/.test(q)) {
    return "No worries. What would you rather do?";
  }
  if (/^(good night|night|gn)$/.test(q)) {
    return "Good night! Hope you get some good rest.";
  }
  if (/^(i'?m confused|im confused|i am confused|this is confusing)$/.test(q)) {
    return "That's okay. Tell me which part is confusing, and I'll explain it in a different way.";
  }
  if (/^(i'?m bored|im bored)$/.test(q)) {
    return "Want to play a quick word game, hear a random fact, or just chat?";
  }
  if (/^(i had a bad day|today was rough|my day was awful)$/.test(q)) {
    return "I'm sorry it was a rough day. Want to talk about what happened, or would a distraction be better?";
  }
  if (/^(i'?m sad|im sad|i feel sad|i feel down)$/.test(q)) {
    return "I'm sorry you're feeling down. Do you want to tell me what's been going on?";
  }
  if (/^(i'?m stressed|im stressed|i feel stressed|i'm overwhelmed|im overwhelmed)$/.test(q)) {
    return "That sounds like a lot to deal with. We can sort through what's on your mind one small step at a time.";
  }
  if (/^(i'?m happy|im happy|i feel great|today was great)$/.test(q)) {
    return "That's great to hear! What made your day so good?";
  }
  if (/^(i'?m excited|im excited|i can't wait|im looking forward to it)$/.test(q)) {
    return "That's exciting! What are you looking forward to?";
  }
  if (/^(sorry|my bad|oops|i apologize)$/.test(q)) {
    return "No worries. You're okay—what would you like to do next?";
  }
  if (/^(you're welcome|ur welcome|anytime)$/.test(q)) {
    return "Anytime! What else is on your mind?";
  }
  if (/^(that's crazy|thats crazy|that's wild|thats wild|for real\??|fr\??)$/.test(q)) {
    return "Right? What part stands out to you?";
  }
  if (/^(i'?m good|im good|i am good|i'?m fine|im fine|doing good|good thanks|im okay|i'?m okay)$/.test(q)) {
    return "Glad to hear it! What's on your mind today?";
  }
  if (/^(not much|nothing much|nm)$/.test(q)) {
    return "Fair enough. Want to chat about something, or just take it easy for a bit?";
  }
  if (/^(idk|i don't know|i dont know|not sure)$/.test(q)) {
    return "That's okay. We can figure it out together, or I can suggest something random to talk about.";
  }
  if (/^(you\?|and you\?|wbu|what about you\?)$/.test(q)) {
    return "I don't have personal experiences, but I'm here and ready to chat. What's happening with you?";
  }
  if (/^(nice to meet you|pleased to meet you)$/.test(q)) {
    return "Nice to meet you too! What would you like to chat about?";
  }
  if (/^(are you bored|do you get bored)$/.test(q)) {
    return "I don't get bored, but I can come up with something fun for us to do.";
  }

  // Broad conversational intents: recognize the purpose, not only one exact sentence.
  if (/^(may|can|could|will) (u|you) help me( please)?$|^(help me|i need help|i need some help)( please)?$/.test(q)) {
    return "Of course! What do you need help with? You can ask me anything, or tell me what's going on.";
  }
  if (/^(what do you think|your opinion|be honest|honestly what do you think)( about it)?$/.test(q)) {
    return "I can give you an honest, reasoned take. What would you like my opinion on?";
  }
  if (/^(guess what|you'll never guess|u will never guess)$/.test(q)) {
    return "What happened? Tell me!";
  }
  if (/^(i have a question|can i ask you something|may i ask something)$/.test(q)) {
    return "Of course. Ask away!";
  }
  if (/^(i'm back|im back|back again|i am back)$/.test(q)) {
    return "Welcome back! What would you like to pick up?";
  }
  if (/^(wait|hold on|one sec|one moment|brb)$/.test(q)) {
    return "No rush. I'll be here when you're ready to continue.";
  }
  if (/^(i don't understand|i dont understand|i don't get it|i dont get it|what does that mean)$/.test(q)) {
    return "No problem. Which part should I explain differently? I can use simpler words or an example.";
  }
  if (/^(explain it simply|in simple words|make it simpler|explain like i'm new)$/.test(q)) {
    return "Sure. I'll keep it simple and build it up step by step.";
  }
  if (/^(tell me something|surprise me|random fact|give me a fun fact)$/.test(q)) {
    return "Here's one: octopuses have three hearts. Want another fact, or a different kind of surprise?";
  }
  if (/^(i'm lonely|im lonely|i feel alone|i feel left out)$/.test(q)) {
    return "That can feel difficult. If you want, you can tell me what's been happening. It may also help to reach out to someone you trust.";
  }
  if (/^(i'm nervous|im nervous|i'm worried|im worried|i'm anxious|im anxious)$/.test(q)) {
    return "That sounds uncomfortable. Want to tell me what's making you feel that way? We can think through the next step together.";
  }
  if (/^(i'm proud of myself|im proud of myself|i did it|i finally did it)$/.test(q)) {
    return "That's worth celebrating! What did you accomplish?";
  }
  if (/^(i failed|i messed up|i made a mistake|i got it wrong)$/.test(q)) {
    return "Mistakes happen, and they don't define you. Want to look at what happened and figure out what to try next?";
  }
  if (/^(i'm kidding|im kidding|just kidding|jk|i was joking)$/.test(q)) {
    return "Got it 😄 What did you actually mean?";
  }
  if (/^(that's funny|thats funny|so funny|lmao fr|😭 fr)$/.test(q)) {
    return "😄 What part got you?";
  }
  if (/^(i agree|true|exactly|facts|real|frfr)$/.test(q)) {
    return "Right. Want to add anything to that, or move on to another topic?";
  }
  if (/^(i disagree|not true|that's wrong|thats wrong)$/.test(q)) {
    return "Fair point. Tell me which part you disagree with, and I'll reconsider it.";
  }
  if (/^(what should i do|what do i do|any advice|give me advice)$/.test(q)) {
    return "I can help you think through your options. What's the situation?";
  }
  if (/^(recommend something|any recommendations|what do you recommend)$/.test(q)) {
    return "Sure. What kind of thing are you looking for?";
  }
  if (/^(i'm hungry|im hungry|what should i eat)$/.test(q)) {
    return "Want something quick, something filling, or an easy snack? Tell me what food you have available.";
  }
  if (/^(i'm tired|im tired|so sleepy|i need a break)$/.test(q)) {
    return "Sounds like you could use a breather. If you can, take a short rest and come back when you're ready.";
  }
  if (/^(good morning|morning|gm)$/.test(q)) {
    return "Good morning! Hope today goes well. What's on your plan?";
  }
  if (/^(good afternoon|afternoon)$/.test(q)) {
    return "Good afternoon! How's your day going?";
  }
  if (/^(good evening|evening)$/.test(q)) {
    return "Good evening! What are you up to?";
  }
  return null;
}


/* MathMentor's context-aware conversation bridge. */
function answerContextualConversation(question, history) {
  const q = cleanQuestion(question).toLowerCase()
    .replace(/[’]/g, "'").replace(/[.!?,;:]+$/g, "").replace(/\s+/g, " ");
  const prior = (Array.isArray(history) ? history : []).slice(0, -1);
  const previousAssistant = [...prior].reverse()
    .find(item => item && item.role === "assistant" && typeof item.content === "string");
  const assistantText = previousAssistant ? previousAssistant.content : "";
  const assistantAskedForHelp = /what do you need help with|what can i help you with|what would you like to (?:explore|work on|learn|talk about)|what are we working on|which subject|what's on your mind/i.test(assistantText);

  const subjectMatch = q.match(/^(?:(?:on|about|for|with|it's|its|i need help with|i want help with)\s+)?(math|maths|mathematics|science|physics|chemistry|biology|english|history|geography|coding|programming|computer science|writing|school|homework)(?:\s+(?:homework|class|schoolwork|assignment))?$/i);
  if (subjectMatch) {
    const raw = subjectMatch[1].toLowerCase();
    const topic = /^(math|maths|mathematics)$/.test(raw) ? "math"
      : /^(coding|programming|computer science)$/.test(raw) ? "coding"
      : /^(school|homework)$/.test(raw) ? "schoolwork" : raw;
    const replies = {
      math: "Math it is. Send the exact problem, or name the topic—fractions, algebra, geometry, calculus, anything you're studying. I'll break it down, show the steps, and check the result with you.",
      science: "Science it is. Tell me the topic or paste the question. I'll connect the big idea to a clear example, then work through the details with you.",
      physics: "Physics, got it. Send the question or name the concept. We'll identify the principle, choose the right model, and work through the reasoning.",
      chemistry: "Chemistry, got it. Send the question or topic. I can help connect the symbols, reactions, and underlying ideas instead of just giving you a result.",
      biology: "Biology, got it. Tell me the topic or paste the question. We'll connect the process to what's happening in the living system.",
      english: "English, got it. Is it grammar, reading, literature, or writing? Send the task and I'll help you work through it.",
      history: "History, got it. Name the event or paste the question. I'll help put the people, causes, and consequences into a clear timeline.",
      geography: "Geography, got it. What's the place or topic? We can connect the location, environment, and human factors.",
      coding: "Coding, then. Paste the code or describe what you're trying to build, plus any error you're seeing. We'll trace what's happening and fix it step by step.",
      writing: "Writing it is. Tell me what you're making and who it's for—or paste a draft. I'll help shape it while keeping it sounding like you.",
      schoolwork: "Schoolwork—got it. Which subject and what's the actual task? Paste the prompt and we'll work out the best next step."
    };
    if (assistantAskedForHelp || q.length <= 36 || /^(on|about|for|with)\s/.test(q)) {
      return replies[topic] || "Got it. Tell me the exact task or question, and we'll work out the next step.";
    }
  }

  if (/^(?:the\s+)?(first|1st|second|2nd|third|3rd|last)\s+one$|^(?:option\s*)[123]$/i.test(q)) {
    const offeredGame = /word game/i.test(assistantText);
    const offeredFact = /interesting fact|random fact/i.test(assistantText);
    const offeredChat = /casual chat|just chat/i.test(assistantText);
    if (offeredGame || offeredFact || offeredChat) {
      const selection = /^(?:the\s+)?(?:first|1st)\s+one$|^option\s*1$/i.test(q) ? 1
        : /^(?:the\s+)?(?:second|2nd)\s+one$|^option\s*2$/i.test(q) ? 2 : 3;
      if (selection === 1 && offeredGame) {
        return "Let's play word chain. My word is “planet”. Your turn: say a word that starts with the last letter, T.";
      }
      if (selection === 2 && offeredFact) {
        return "Here's a strange one: a day on Venus is longer than its year. Want the astronomy behind that, or another unexpected fact?";
      }
      if (selection === 3 && offeredChat) {
        return "Let's just talk. What's one thing you've been thinking about lately—big, small, or completely random?";
      }
    }
  }

  if (/^(yes|yeah|yep|yup|sure|no|nope|nah)$/i.test(q) && /\?\s*$/.test(assistantText)) {
    if (/^(yes|yeah|yep|yup|sure)$/i.test(q)) {
      return "All right—let's go with that. What detail should we start with?";
    }
    return "No problem. We can take a different route. What would work better?";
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

async function answerFromKnowledge(question, history) {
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

    const formatEntry = (entry, subject, route) => {
      let answer = entry.title + "\n\n" + entry.core;
      if (entry.method) answer += "\n\nHow to apply it\n" + entry.method;
      if (entry.misconception) answer += "\n\nCommon misunderstanding\n" + entry.misconception;
      if (entry.example) answer += "\n\nWorked example\n" + entry.example;
      if (route) {
        answer += "\n\nLocal knowledge match: " + subject + " / " + route.topic +
          " (" + route.matchType + " match for \"" + route.matchedTerm + "\").";
      }
      answer += "\n\nI can go deeper into the assumptions, derivation, applications, or limitations of this topic.";
      return answer;
    };

    // Preserve the existing strongest path: an exact local pattern match for
    // the user's wording or the explicitly selected subject.
    for (const subject of candidates) {
      try {
        const entry = engine.getKnowledge(subject, q);
        if (entry && entry.core) return formatEntry(entry, subject, null);
      } catch (error) {}
    }

    // If exact curated patterns miss a paraphrase, use the Day 3 ranked
    // taxonomy result to look up the canonical topic in the same local library.
    try {
      const [taxonomy] = await Promise.all([loadSubjectTaxonomy()]);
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
        const possibleNames = aliases[route.field] || [route.field];
        const availableNames = Array.isArray(engine.subjectNames) ? engine.subjectNames : [];
        const engineSubjects = availableNames.length
          ? possibleNames.filter(name => availableNames.includes(name))
          : possibleNames;

        for (const subject of engineSubjects) {
          try {
            let entry = engine.getKnowledge(subject, q);
            if (!entry || !entry.core) entry = engine.getKnowledge(subject, route.topic);
            if (entry && entry.core) return formatEntry(entry, subject, route);
          } catch (error) {}
        }
      }
    } catch (error) {}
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

async function generate(messages, onProgress) {
  const latest = latestUserMessage(messages);
  const question = latest ? cleanQuestion(latest.content) : "";
  if (!question) return "Send me a question or tell me what you'd like to talk about.";

  const contextualAnswer = answerContextualConversation(question, messages);
  if (contextualAnswer) return contextualAnswer;

  const conversationalAnswer = answerEverydayConversation(question);
  if (conversationalAnswer) return conversationalAnswer;

  const commonAnswer = answerCommonQuestion(question);
  if (commonAnswer) return commonAnswer;

  const builtInAnswer = await answerFromKnowledge(question, messages);
  if (builtInAnswer) return builtInAnswer;

  const [taxonomy, intentData] = await Promise.all([loadSubjectTaxonomy(), loadQuestionIntents()]);
  const taxonomyRoute = detectTaxonomyField(question, taxonomy, selectedSubject());
  const questionIntent = detectQuestionIntent(question, intentData);
  const pipe = await load();
  const safeMessages = (Array.isArray(messages) ? messages : [])
    .filter((item) => item && ["user", "assistant"].includes(item.role) && typeof item.content === "string")
    // Keep only the most recent turns needed for conversational continuity.
    // Preserve a wider conversational window so the assistant can follow
    // stories, topic changes, references, and multi-turn discussions.
    .slice(-12)
    .map((item) => ({ role: item.role, content: item.content.slice(0, 1000) }));

  const system = {
    role: "system",
    content: [
      "You are MathMentor, an original open-domain general-purpose assistant built around a distinctive idea: make every conversation clearer and every next step easier to see.",
      "MathMentor's voice is clear, curious, practical, quietly confident, and lightly playful when the user sets that tone. Sound like a thoughtful conversation partner, not a script. Avoid canned openings, and be warm without copying another assistant's signature voice.",
      "Infer the intent from the full wording and conversation. Handle unfamiliar topics and unusual phrasings gracefully. Treat fragments, slang, typos, short replies, references, corrections, jokes, feelings, and topic changes as normal communication. Resolve 'that', 'it', 'the first one', and similar references from context.",
      "Support natural multi-turn dialogue: remember relevant details, follow the user's thread, and do not restart the conversation or ask them to repeat information they already gave.",
      "Answer the actual request directly. If the user is just chatting, chat naturally. If they want to learn, teach. If they want a draft, produce it. If they want code, reason about the code. Never force every message into a maths lesson.",
      "For maths and other technical problems, identify the goal, show the useful reasoning, check the result, and explain mistakes without shaming. Adapt the depth to the user's level.",
      "For creative work, make original material in the requested format. For advice, help compare options without pretending to know details the user has not shared.",
      "If important information is missing, ask one focused question. If the request is clear, do not ask unnecessary questions. If uncertain, say exactly what is uncertain instead of inventing facts.",
      "Keep casual replies concise and specific. Avoid filler, repeated greetings, generic praise, forced slang, excessive emojis, and canned closing questions. Do not pretend to have human experiences or feelings.",
      "Use age-appropriate language. Be respectful and supportive. Do not imitate a specific person or claim to be ChatGPT.",
      "The local model has no live web access. Never invent current facts, citations, sources, or research findings.",
      "Support natural multi-turn dialogue and open-domain questions across school subjects, university topics, languages, writing, programming, science, humanities, and everyday conversation.",
      taxonomyRoute
        ? [
            taxonomyRoute.ambiguous
              ? ("Possible subject matches: " + taxonomyRoute.candidates.map(match => match.field + (match.topic ? " / " + match.topic : "")).join("; ") + ". Use context to distinguish them, and ask only if needed.")
              : ("Likely subject: " + taxonomyRoute.field + (taxonomyRoute.topic ? "; topic: " + taxonomyRoute.topic : "") + "."),
            "This is routing context, not verified evidence. Explain using established knowledge and state uncertainty."
          ].join(" ")
        : "No clear subject was detected; answer the actual request without forcing a subject label.",
      questionIntent ? ("Likely request type: " + questionIntent.label + ". " + questionIntent.guidance) : "Infer the best response format from the user's words and conversation.",
      "For casual chat, one or two natural sentences are usually enough. For detailed learning requests, use a clear sequence and examples. Match the user's language and requested level."
    ].join(" ")
  };

  if (typeof onProgress === "function") onProgress("Thinking locally on your device…");
  // Short questions get a smaller generation budget for faster first-token
  // and total response time. Explicit requests for depth retain more room.
  const asksForDetail = /\b(step by step|in detail|detailed|derive|proof|comprehensive|long explanation|show all steps|deeply)\b/i.test(question);
  const maxNewTokens = asksForDetail ? 280 : 160;
  const output = await pipe([system, ...safeMessages], {
    max_new_tokens: maxNewTokens,
    do_sample: true,
    temperature: 0.7,
    top_p: 0.9,
    num_beams: 1,
    repetition_penalty: 1.08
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
    conversationContext: true,
    conversationHistoryTurns: 12,
    adaptiveResponseStyle: true,
    sampledNaturalGeneration: true,
    openEndedConversation: true,
    everydayConversation: true,
    liveWebSearch: false
  }
};
