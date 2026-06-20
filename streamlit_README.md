# NarrativeNexus — Dynamic Text Analysis Platform

A live web app for topic modeling, sentiment analysis, and text summarization.
Built with Streamlit + scikit-learn + NLTK.

## 🚀 Deploy on Streamlit Community Cloud (free)

### Step 1 — Push to GitHub
1. Create a new GitHub repository (e.g. `narrativenexus`)
2. Upload these 3 files to the repo root:
   - `app.py`
   - `requirements.txt`
   - `README.md` (this file)

   You can do this via GitHub's web UI: **Add file → Upload files** — no git command line needed.

### Step 2 — Deploy on Streamlit Cloud
1. Go to **https://share.streamlit.io**
2. Sign in with your GitHub account
3. Click **"New app"**
4. Select:
   - Repository: `your-username/narrativenexus`
   - Branch: `main`
   - Main file path: `app.py`
5. Click **"Deploy"**

That's it. In about 1–2 minutes you'll get a live URL like:
```
https://narrativenexus-yourname.streamlit.app
```

Share that link with your mentor — it's a real, running app, not a static page.

## 🖥 Run locally first (optional, to test before deploying)

```bash
pip install -r requirements.txt
streamlit run app.py
```

Then open the local URL it prints (usually `http://localhost:8501`).

## 📦 What's inside `app.py`

| Module | What it does |
|---|---|
| `InputHandler` | Loads text from pasted input, .csv, .txt, or .docx |
| `Preprocessor` | Cleans, tokenizes, removes stopwords, lemmatizes |
| `TopicModeler` | LDA topic modeling to discover hidden themes |
| `SentimentAnalyzer` | Lexicon-based positive/negative/neutral classification (fully offline, no API keys) |
| `Summarizer` | Extractive summarization using TF-IDF sentence scoring |
| `build_dashboard()` | Generates the 6-panel visual dashboard |
| `build_report()` | Generates a downloadable text report |

## 🎛 Features in the app

- **3 input modes**: paste text directly, upload a file, or run on a built-in sample dataset
- **Adjustable topic count** via sidebar slider
- **4 tabs**: Overview (metrics + topics + summary), Dashboard (charts), Documents (table + CSV download), Report (downloadable .txt)
- Fully self-contained — no external API calls, no internet dependency at runtime (NLTK data downloads once on first launch)

## ⚙️ Troubleshooting

- **"ModuleNotFoundError"** → make sure `requirements.txt` is in the repo root and matches exactly
- **App stuck on "Installing requirements"** → first deploy can take 1-2 minutes while NLTK data downloads; subsequent reloads are fast
- **Want to update the app?** → just push new commits to GitHub; Streamlit Cloud auto-redeploys
