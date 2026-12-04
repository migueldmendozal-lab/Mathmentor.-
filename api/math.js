function evaluate(expression) {
  if (typeof expression !== "string" || !expression.trim() || expression.length > 120) {
    throw new Error("Enter a math expression up to 120 characters.");
  }
  const tokens = expression.match(/\s*(?:\d+(?:\.\d*)?|\.\d+|[()+\-*/^])/g);
  if (!tokens || tokens.join("").replace(/\s/g, "") !== expression.replace(/\s/g, "")) {
    throw new Error("Use numbers, parentheses, and + − × ÷ or ^ only.");
  }
  const values = tokens.map((token) => token.trim()).filter(Boolean);
  let index = 0;
  function primary() {
    const token = values[index++];
    if (token === "+") return primary();
    if (token === "-") return -primary();
    if (token === "(") {
      const value = addSub();
      if (values[index++] !== ")") throw new Error("Missing closing parenthesis.");
      return value;
    }
    if (!token || !/^\d+(?:\.\d*)?$|^\.\d+$/.test(token)) {
      throw new Error("Expected a number.");
    }
    return Number(token);
  }
  function power() {
    const base = primary();
    if (values[index] === "^") {
      index++;
      const exponent = power();
      if (Math.abs(exponent) > 100) throw new Error("Exponent is too large.");
      return Math.pow(base, exponent);
    }
    return base;
  }
  function mulDiv() {
    let value = power();
    while (values[index] === "*" || values[index] === "/") {
      const op = values[index++];
      const next = power();
      if (op === "/" && next === 0) throw new Error("Cannot divide by zero.");
      value = op === "*" ? value * next : value / next;
    }
    return value;
  }
  function addSub() {
    let value = mulDiv();
    while (values[index] === "+" || values[index] === "-") {
      const op = values[index++];
      const next = mulDiv();
      value = op === "+" ? value + next : value - next;
    }
    return value;
  }
  const result = addSub();
  if (index !== values.length || !Number.isFinite(result)) {
    throw new Error("That expression could not be evaluated.");
  }
  return Number(result.toPrecision(12));
}
module.exports = function handler(req, res) {
  res.setHeader("Content-Type", "application/json; charset=utf-8");
  res.setHeader("Cache-Control", "no-store");
  if (req.method !== "POST") {
    res.setHeader("Allow", "POST");
    res.statusCode = 405;
    return res.end(JSON.stringify({ error: "Use POST." }));
  }
  const origin = req.headers.origin;
  const host = req.headers.host;
  if (origin && host) {
    try {
      if (new URL(origin).host !== host) {
        res.statusCode = 403;
        return res.end(JSON.stringify({ error: "Cross-site requests are not allowed." }));
      }
    } catch {
      res.statusCode = 403;
      return res.end(JSON.stringify({ error: "Invalid origin." }));
    }
  }
  try {
    const answer = evaluate(req.body && req.body.expression);
    res.statusCode = 200;
    return res.end(JSON.stringify({ answer }));
  } catch (error) {
    res.statusCode = 400;
    return res.end(JSON.stringify({ error: error.message || "Invalid expression." }));
  }
};
