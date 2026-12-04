/**
 * Cloud chat is intentionally disabled.
 * General text generation now runs in the browser via /ai/local-ai.js.
 * This endpoint remains as a clear compatibility response for old clients.
 */
module.exports = function handler(req, res) {
  res.setHeader("Content-Type", "application/json; charset=utf-8");
  res.setHeader("Cache-Control", "no-store");
  if (req.method !== "POST") {
    res.setHeader("Allow", "POST");
    res.statusCode = 405;
    return res.end(JSON.stringify({ error: "Use POST." }));
  }
  res.statusCode = 410;
  return res.end(JSON.stringify({
    error: "Cloud AI is disabled. Load MathMentor's on-device model in the browser.",
    mode: "local-first"
  }));
};
