# MathMentor 2.8

MathMentor is a responsive mathematics learning platform with 33 course tracks, an AI tutor, photo-based math help, adaptive practice, quizzes, calculators, graphing, learner achievements, and optional cloud progress sync.

## Features

- **33 mathematics courses** with topic lists, progress tracking, read-aloud support, worked-example guidance, and AI-generated topic lessons.
- **AI Math Tutor** for adaptive step-by-step explanations, worked solutions, checking student work, and math worksheet photos; replies follow the learner's language when possible.
- **Practice Center** with arithmetic, fractions, percentages, algebra, hints, worked solutions, and difficulty settings.
- **Quiz and exam center** with 5-question quizzes, 10-question exams, multiple-choice questions, answer review, and XP rewards.
- **Scientific calculator and graphing lab** (powered by Math.js) for common expressions and function plots, with repaired graph rendering.
- **Learning path and achievements** with XP, topic milestones, quiz milestones, and next-topic recommendations.
- **Local learner profile and progress backups** (JSON export/import).
- **Installable offline-friendly app** with network-first page updates and cached fallback when offline.
- **Optional email accounts and cloud sync** using Supabase Auth and a row-level-secured progress table.

## Run the website

The learning catalog, local progress, practice, quiz system, profile, and backup tools work as a static website. The scientific calculator and graphing load Math.js in the browser; the account integration loads the Supabase JavaScript client from its official CDN. A working network connection is needed for those libraries.

## Configure the AI tutor and AI lesson builder

The AI tutor uses the Vercel serverless function at `api/tutor.js` so the OpenAI API key is not exposed in browser code.

1. Import this GitHub repository into Vercel and deploy it as a project. The `index.html` file is served as the site, and `api/tutor.js` becomes `/api/tutor`.
2. In Vercel, open **Settings → Environment Variables**.
3. Add `OPENAI_API_KEY` as a server-side environment variable. Keep it private; never put it in `index.html` or public GitHub code.
4. Optionally set `OPENAI_MODEL` to a model available to your project. The default is `gpt-5.4-mini` and supports image input.
5. Redeploy after setting environment variables.

The AI features require the deployed API endpoint and an API key with available API usage. A static GitHub Pages deployment alone cannot run the serverless endpoint.

## Configure optional accounts and cloud progress

Cloud accounts are optional. The site saves progress locally until Supabase is configured.

1. Create a Supabase project.
2. Open **SQL Editor** and run `supabase/schema.sql`.
3. The Supabase project URL and **public publishable/anon key** are configured in the Supabase section embedded in `index.html`. Only use a public browser key there; never put a service-role or secret key in the website.
4. The anon key is intended for browser use. Do not use a service-role key in the website. The supplied SQL enables Row Level Security and restricts every progress row to its signed-in owner.
5. In Supabase, confirm the `student_progress` table is exposed to the Data API. Redeploy the site after changing the embedded public configuration. Students can create an account, sign in, and use **Sync progress now**.

Do not upload personal details in worksheet photos. Anyone under the required age for an online service should use it with a parent/guardian or school guidance and follow the service's age requirements.

## Progress backup

Open **Account → Progress backup** to export a JSON backup. On another device, import that backup or sign in to a configured Supabase account and sync.
