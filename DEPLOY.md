# Deploying repograg to Hugging Face Spaces

Tested locally: frontend build, Python dependency install (including
sqlite-vec + sentence-transformers + fastapi + google-genai together), the
express.js showcase clone, both index builds, and a live query through the
actual FastAPI server — all confirmed working end to end before writing this.

## 1. Create the Space

1. Go to https://huggingface.co/new-space
2. Owner: your account. Space name: `repograg` (or whatever you like).
3. SDK: **Docker** (not "Static" or "Gradio" — this app is a custom FastAPI service).
4. Hardware: start on the free **CPU basic** tier.
5. Visibility: Public (so it's linkable from your resume/portfolio).
6. Click "Create Space".

## 2. Push your code to the Space

The Space is its own git repo, separate from GitHub. Add it as a second remote
in your existing local repo:

```bash
cd ~/Desktop/RepogRAG/repograg
git remote add space https://huggingface.co/spaces/<your-username>/repograg
git push space main
```

You'll be prompted for credentials — use a Hugging Face **access token** (not
your password): create one at https://huggingface.co/settings/tokens with
"write" scope, use your HF username + that token as the password.

## 3. Add the Space metadata header

HF Spaces requires a specific YAML block at the very top of `README.md` in
*that repo* (this is separate from your GitHub README — editing it on the
Space doesn't touch GitHub). Easiest way: after pushing, go to your Space's
page → "Files" tab → edit `README.md` in the browser and add this at the very
top, above everything else:

```yaml
---
title: RepogRAG
emoji: 🔍
colorFrom: blue
colorTo: purple
sdk: docker
app_port: 7860
pinned: false
---
```

Save — this triggers a rebuild.

## 4. (Optional) Enable LLM answers

Without an API key the UI still works — it shows retrieval results with
citations, just no generated prose answer. To enable full answers:

1. Get a Gemini API key from Google AI Studio: https://aistudio.google.com/apikey
   (free tier — no card required; the default `gemini-2.5-flash-lite` model
   allows 1,000 requests/day as of mid-2026).
2. In your Space → Settings → "Variables and secrets" → add a **secret**
   named `GEMINI_API_KEY` with your key as the value.
3. This triggers a rebuild automatically.

Never put the key directly in code or in a Dockerfile ENV line — secrets are
the only safe place for it.

## 5. Watch the build

Your Space page shows build logs in real time. Expect:
- ~1-2 min: frontend build (npm ci + vite build)
- ~1-2 min: pip install of the full stack
- ~1 min: cloning express.js for the second showcase repo
- ~2-4 min: downloading the embedding model (~320MB, first time only) and
  building both indexes

Total first build: roughly 8-12 minutes. Subsequent pushes are faster if only
your source changed (Docker layer caching skips the frontend/pip layers).

## 6. If the build fails

Common issues and fixes:

- **OOM during the embedding step**: CPU basic gives more headroom than
  Render's free tier, but if you still hit it, upgrade to the next CPU tier
  in Space settings (still free or very cheap) — it's a one-click change,
  no code changes needed.
- **git clone of express fails**: transient network issue on HF's build
  infra — just restart the Space (Settings → "Factory reboot" or push an
  empty commit to retrigger).
- **`sqlite-vec` load error at runtime**: means the base image's SQLite
  wasn't built with extension loading enabled. `python:3.11-slim` (what the
  Dockerfile uses) supports this out of the box, so this would only happen if
  you change the base image — don't switch it without checking this first.

## 7. After it's live

Your app will be at `https://huggingface.co/spaces/<your-username>/repograg`.
Add this link to your resume/portfolio — it's a live, working ML system, not
just a GitHub repo people have to clone and run themselves.

Two limitations to know. First, the Space's filesystem is ephemeral:
repos indexed on demand via "paste a GitHub URL" live under
`/app/dynamic_repos` and are wiped on every restart, redeploy, or
wake-from-sleep. That's expected behavior, not data loss — only the baked-in
showcase indexes persist. Second, HF Spaces free CPU tier sleeps after a period of
inactivity, same tradeoff as Render's free tier, but wakes up in roughly the
same 30-60s ballpark on first request. If you're demoing live to someone
(interview, recruiter call), open the link a minute or two before you need it.
