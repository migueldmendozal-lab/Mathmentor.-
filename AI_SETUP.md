# MathMentor Cloud AI Setup

MathMentor keeps its browser-based subject library and math solvers as a fallback. The optional cloud tutor adds general-purpose answers for questions outside those local patterns.

## Vercel environment variables

Add these to the **Preview** environment for the `feature/mathmentor-1b-training` branch:

- `AI_GATEWAY_MODEL`: an exact language-model ID from the live catalog at https://ai-gateway.vercel.sh/v1/models.
- Authentication: Vercel deployments can use `VERCEL_OIDC_TOKEN` automatically. If that is unavailable, add `AI_GATEWAY_API_KEY` in Vercel Environment Variables. Never put a key in GitHub or browser code.

Do not add secrets to this repository. Do not enable Production variables until the preview has been tested and approved.

## Cost and privacy

Cloud requests may incur AI Gateway usage charges. Review the model's current input/output prices and set an appropriate Vercel AI Gateway budget before enabling it. The API sends the current question and a short recent conversation history to the selected model provider. The endpoint does not intentionally store conversation content.

## Behavior

- Cloud AI is attempted first when configured.
- The existing local knowledge library and math solvers remain the fallback if cloud AI is unavailable.
- The cloud endpoint accepts text only. Worksheet images still need to be described or typed into the chat.
- The endpoint limits message size, conversation length, and request rate. Its in-memory rate limit is best-effort and is not a substitute for a persistent abuse-prevention service.
