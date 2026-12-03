/* MathMentor on-device language model.
 * First load downloads a quantized model (~181 MB) from Hugging Face.
 * Generation then runs in this browser using ONNX Runtime WebAssembly.
 * No prompts or conversation messages are sent to an AI provider.
 */
const MODEL_ID = "onnx-community/SmolLM2-135M-Instruct-ONNX";
let generatorPromise = null;
let generator = null;
let loading = false;

function setStatus(message) {
  const node = document.getElementById("deepMathStatusText");
  if (node) node.textContent = message;
}

async function load() {
  if (generator) return generator;
  if (generatorPromise) return generatorPromise;

  loading = true;
  setStatus("Loading local AI model (~181 MB). Keep this page open; first download needs internet…");

  generatorPromise = (async () => {
    try {
      const { pipeline, env } = await import(
        "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1"
      );

      // Browser Cache API stores downloaded model files when supported.
      env.useBrowserCache = true;
      env.allowRemoteModels = true;
      if (env.backends && env.backends.onnx && env.backends.onnx.wasm) {
        env.backends.onnx.wasm.numThreads = 1;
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
      setStatus("Local AI ready · answers run on this device.");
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

function answerCommonQuestion(messages) {
  const latest = (Array.isArray(messages) ? messages : [])
    .filter(item => item && item.role === "user" && typeof item.content === "string")
    .slice(-1)[0];
  const q = latest ? latest.content.trim().toLowerCase().replace(/[.!?]+$/,"") : "";
  if (!q) return null;

  const exact = [
    [/^(hi|hello|hey|hiya|howdy)( there)?$/, "Hey! 👋 I'm MathMentor. What would you like to explore today? I can help with maths, science, coding, writing, and general questions."],
    [/^(good morning|good afternoon|good evening)$/, "Good day! 👋 What can I help you with today?"],
    [/^(how are you|how're you|hows it going)$/, "I'm ready to help! What are you working on or curious about today?"],
    [/^(who are you|what are you|what is your name|whats your name)$/, "I'm MathMentor, a learning and general-purpose assistant. I can explain concepts, help solve problems, support writing and coding, and answer everyday questions."],
    [/^(what can you do|what can you help me with|how can you help me)$/, "I can help explain school topics, work through maths and science problems, understand code, brainstorm ideas, summarize text, and answer general questions. I may make mistakes, so important facts should be checked."],
    [/^(thank you|thanks|thx|ty)$/, "You're welcome! Let me know what you'd like help with next."],
    [/^(bye|goodbye|see you|see ya)$/, "See you! Come back whenever you have another question."],
    [/^(tell me a joke|make me laugh)$/, "Why did the computer go to the doctor? Because it had a virus. 😄"],
    [/^(are you human|are you a real person)$/, "I'm an AI assistant, not a person. I generate responses using a small model running in your browser."],
    [/^(are you free|does this cost money|is this free)$/, "MathMentor's current local AI is designed to run in your browser without a paid AI API. The first model download uses internet data, and browser storage is needed to cache it."]
  ];
  for (const [pattern, answer] of exact) if (pattern.test(q)) return answer;

  const definitions = [
    [/^(what is|whats|define) (photosynthesis)$/, "Photosynthesis is the process plants use to make sugars from water and carbon dioxide using energy from sunlight. It releases oxygen as a by-product."],
    [/^(what is|whats|define) (gravity)$/, "Gravity is the attraction between objects that have mass. Earth's gravity pulls objects toward its centre and keeps us on the ground."],
    [/^(what is|whats|define) (artificial intelligence|ai)$/, "Artificial intelligence (AI) is technology that lets computers perform tasks that usually require human-like abilities, such as understanding language, recognizing patterns, and solving problems."],
    [/^(what is|whats|define) (a computer)$/, "A computer is an electronic device that takes in data, processes it according to instructions, can store information, and produces results."],
    [/^(what is|whats|define) (the internet)$/, "The internet is a worldwide network of connected computer networks that exchange information using shared communication standards."],
    [/^(what is|whats|define) (an atom)$/, "An atom is the basic unit of a chemical element. It has a nucleus containing protons and usually neutrons, with electrons around the nucleus."],
    [/^(what is|whats|define) (energy)$/, "Energy is the capacity to cause change or do work. It appears in forms such as motion, heat, light, chemical energy, and electrical energy."],
    [/^(what is|whats|define) (democracy)$/, "Democracy is a system of government in which people have a role in choosing leaders and influencing decisions, often through voting."],
    [/^(what is|whats|define) (climate change)$/, "Climate change means long-term changes in Earth's temperatures and weather patterns. Recent global warming is mainly driven by human activities that release greenhouse gases."],
    [/^(what is|whats|define) (a fraction)$/, "A fraction represents part of a whole. Its top number (numerator) tells how many parts are selected, and its bottom number (denominator) tells how many equal parts make the whole."]
  ];
  for (const [pattern, answer] of definitions) if (pattern.test(q)) return answer;

  return null;
}

async function generate(messages, onProgress) {
  const commonAnswer = answerCommonQuestion(messages);
  if (commonAnswer) return commonAnswer;

  const pipe = await load();
  const safeMessages = (Array.isArray(messages) ? messages : [])
    .filter((item) => item && ["user", "assistant"].includes(item.role) && typeof item.content === "string")
    .slice(-8)
    .map((item) => ({ role: item.role, content: item.content.slice(0, 1200) }));

  const system = {
    role: "system",
    content: "You are MathMentor, a helpful all-purpose assistant for students. Respond directly to the latest message. Treat greetings and simple social messages naturally. For ordinary questions, answer the question first, then briefly explain. Use simple, clear language and examples when useful. For maths, show correct steps and check the result. For science and general knowledge, distinguish facts from guesses. Never invent sources, live information, or personal experiences. If the question is unclear, ask one focused follow-up. If you do not know, say so rather than giving an unrelated answer. Keep the response useful and concise. Be respectful and age-appropriate."
  };

  if (typeof onProgress === "function") onProgress("Thinking locally on your device…");
  const output = await pipe([system, ...safeMessages], {
    max_new_tokens: 240,
    do_sample: false,
    repetition_penalty: 1.12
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
  model: MODEL_ID
};
