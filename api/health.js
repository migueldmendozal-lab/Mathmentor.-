module.exports = function handler(req, res) {
  res.setHeader("Content-Type", "application/json; charset=utf-8");
  res.setHeader("Cache-Control", "no-store");
  if (req.method !== "GET") {
    res.setHeader("Allow", "GET");
    res.statusCode = 405;
    return res.end(JSON.stringify({ error: "Use GET." }));
  }
  res.statusCode = 200;
  res.end(JSON.stringify({
    ok: true,
    app: "MathMentor",
    architecture: "local-first",
    ai: "browser-local",
    backend: "stateless-tools",
    externalAiProvider: false
  }));
};
