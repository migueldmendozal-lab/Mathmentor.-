Index.html

# MathMentor AI Tutor

The AI tutor uses a Vercel serverless function so the OpenAI API key is never exposed in browser code.

## Deploy the AI tutor

1. Import this GitHub repository into Vercel and deploy it as a project. The `index.html` file is served as the site, and `api/tutor.js` becomes the `/api/tutor` endpoint.
2. In the Vercel project, open **Settings → Environment Variables**.
3. Add `OPENAI_API_KEY` with your own OpenAI API key. Keep this value private; never put it in `index.html`, GitHub commits, or public client-side code.
4. Optionally add `OPENAI_MODEL` to select an API model available to your account. The default is `gpt-5.4-mini`, which supports image input.
5. Redeploy the project after adding environment variables.

The AI chat supports text questions and uploaded math photos (JPG, PNG, and WebP). The browser resizes photos before sending them; the server validates the image and sends it to the vision-capable model together with the question. Students should avoid uploading photos that show names or other personal details.

The AI chat requires a deployed serverless endpoint and an API key with available API billing/usage. A static GitHub Pages deployment alone cannot run this server-side endpoint. The rest of the website continues to work without the tutor configured.
