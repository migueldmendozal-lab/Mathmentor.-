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

async function generate(messages, onProgress) {
  const pipe = await load();
  const safeMessages = (Array.isArray(messages) ? messages : [])
    .filter((item) => item && ["user", "assistant"].includes(item.role) && typeof item.content === "string")
    .slice(-5)
    .map((item) => ({ role: item.role, content: item.content.slice(0, 1600) }));

  const system = {
    role: "system",
    content: "You are MathMentor, a friendly all-purpose study assistant. Give accurate, age-appropriate answers. Explain clearly and step by step when useful. Do not invent facts or claim to browse the internet. If unsure, say so. Keep answers concise but useful."
  };

  if (typeof onProgress === "function") onProgress("Thinking locally on your device…");
  const output = await pipe([system, ...safeMessages], {
    max_new_tokens: 160,
    do_sample: true,
    temperature: 0.45,
    top_p: 0.9,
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
  model: MODEL_ID
};
