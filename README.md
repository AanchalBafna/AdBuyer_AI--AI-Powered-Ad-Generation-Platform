# Adbuyer AI

Adbuyer AI is a Flask-based web app for creating ad banner ideas from a simple 5-step workflow. It uses:




---

## Quick Start (Windows)

1) Prerequisites
- Python 3.10+
- Git (optional)

2) Create and activate a virtual environment
```powershell
python -m venv .venv
.\.venv\Scripts\activate
```

3) Install dependencies
```powershell
pip install -r requirements.txt
```

4) Configure environment
- Create a `.env` file in the project root with the keys below
- Or set these in your environment

```
HF_TOKEN=your_huggingface_token
GEMINI_API_KEY=your_gemini_key
# optional overrides
DB_PATH=users.db
QWEN_MODEL=black-forest-labs/FLUX.1-Kontext-dev
FLASK_DEBUG=1
```

5) Run the app
```powershell
python app.py
```
- App runs by default on http://127.0.0.1:5001

---

## Project Structure

- `app.py` — Flask app, API endpoints, generation pipeline, DB init/migrations
- `templates/front.html` — Landing Page , UI
- `static/gallery` — Saved ad images (uploaded originals or generated)
- `users.db` — SQLite database (auto-created)

---

## 5-Step Ad Creation Workflow

1) Product
- Upload product image
- Product name
- Product description (design prompt). Used verbatim as the image-generation prompt. Can be minimal; if empty, the system infers a compact prompt from other fields.

2) Goal
- Choose primary goal (sales, traffic, awareness, offer)

3) Style & Audience
- Choose tone/style
- Target audience

4) CTA
- Call to action
- Optional: phone, website

5) Platform
- Select platform(s) to guide sizing/layout and caption context



---

---

## Market Strategy

- Purpose
  - Generate a concise, actionable marketing strategy brief using your inputs from the 5-step flow (product, goal, tone, audience, offer, platforms) and any brand details.
- How it works
  - The backend builds a structured prompt and calls the Strategy endpoint to produce sections such as Key Objective, Messaging Angles, Channel Mix, Simple Budget Split, and 1–2 KPIs per channel.
- Where to access
  - From the UI where the Strategy tool is enabled, or via the API endpoint below.
- Output format
  - Plain text with short sections and bullet points suitable for quick review and execution.

## Target Audience

- Where to set
  - Step 3 (Style & Audience) lets you specify the primary audience the ad is targeting.
- Why it matters
  - Audience signals inform both the image style (indirectly, when description is minimal) and the caption tone/word choice.
- Tips and examples
  - Examples: “Budget-conscious college students in urban areas”, “Parents of toddlers”, “IT decision-makers at mid-size SaaS firms”.
  - Keep it brief but specific. Mention segment, life stage or role, and any key context.
- Effects in the app 
  - Image generation: If your Product Description is empty, the audience helps the fallback prompt guide the visual direction.
  - Caption generation: Audience influences tone, benefits highlighted, and CTA phrasing.

---

## API Endpoints (Summary)

Auth
- POST `/api/auth/register` — Register user
- POST `/api/auth/login` — Login user
- POST `/api/auth/logout` — Logout user

Ads
- POST `/api/generate_ad` — Create an ad. Expects multipart form with the 5-step fields and optional uploaded image. Returns JSON with `image_url` and caption.
- GET `/api/inspiration` — Lists latest ads with `{ id, src, title, created_at }`. `id` is present for DB-backed items.
- GET `/api/ads/history` — List of past ads for the current user
- DELETE `/api/ads/:id` — Delete a specific ad by id (owner-only)

Strategy (if enabled in UI)
- POST `/api/strategy/predict` — Generates a marketing strategy brief based on brand kit and goals

---

## Environment Variables

- `HF_TOKEN` — Hugging Face token with access/billing enabled for the selected BlackForest model
- `GEMINI_API_KEY` — Google Gemini API key
- `DB_PATH` — (optional) SQLite path; default `users.db`
- `QWEN_MODEL` — BlackForest model id; default `black-forest-labs/FLUX.1-Kontext-dev`



---

## Troubleshooting

- Image model returns "Payment Required"
  - Ensure `HF_TOKEN` is valid and has billing/access to `black-forest-labs/FLUX.1-Kontext-dev`
  - When this occurs, the app will store the original uploaded image (resized) as a fallback

- Captions look generic or echo text
  - Verify `GEMINI_API_KEY`
  - Provide more context in steps (goal, tone, audience, offer)

- Session/logouts on refresh
  - App sets session cookies with a 7-day lifetime
  - Ensure you’re accessing via the same origin (http://127.0.0.1:5001)



---

## License

Private project. All rights reserved.
