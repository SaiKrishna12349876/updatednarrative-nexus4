"""
╔══════════════════════════════════════════════════════════════╗
║     NarrativeNexus — Dynamic Text Analysis Platform          ║
║     Streamlit Web App | Gurram Sai Krishna                   ║
╚══════════════════════════════════════════════════════════════╝

Deploy on Streamlit Community Cloud:
  1. Push this folder to a GitHub repo
  2. Go to share.streamlit.io -> New app -> select repo -> main file: app.py
  3. Done — live URL in ~2 minutes
"""

import os
import re
import io
import warnings
from collections import Counter

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation, NMF

warnings.filterwarnings("ignore")

import nltk
for pkg in ['punkt', 'stopwords', 'wordnet', 'omw-1.4', 'punkt_tab']:
    try:
        nltk.download(pkg, quiet=True)
    except Exception:
        pass

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.stem import WordNetLemmatizer

try:
    from wordcloud import WordCloud
    HAS_WORDCLOUD = True
except ImportError:
    HAS_WORDCLOUD = False

try:
    import docx
    HAS_DOCX = True
except ImportError:
    HAS_DOCX = False


# ═══════════════════════════════════════════════════════════════════════════
# PAGE CONFIG
# ═══════════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="NarrativeNexus — Text Analysis Platform",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

CUSTOM_CSS = """
<style>
    .stApp { background-color: #0d1117; }
    h1, h2, h3, h4, p, span, label, .stMarkdown { color: #e6edf3 !important; }
    [data-testid="stSidebar"] { background-color: #161b22; }
    .stButton button {
        background: linear-gradient(135deg, #58a6ff, #bc8cff);
        color: #000; font-weight: 700; border: none; border-radius: 10px;
        padding: 10px 24px;
    }
    .stButton button:hover { transform: translateY(-1px); box-shadow: 0 6px 20px rgba(88,166,255,0.3); }
    .metric-card {
        background: #161b22; border: 1px solid #30363d; border-radius: 12px;
        padding: 18px; text-align: center;
    }
    div[data-testid="stMetricValue"] { color: #58a6ff; }
    .stTextArea textarea { background-color: #0d1117 !important; color: #e6edf3 !important; }
    .stTabs [data-baseweb="tab"] { color: #8b949e; }
    .stTabs [aria-selected="true"] { color: #58a6ff !important; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════
# MODULE 1 — INPUT HANDLING
# ═══════════════════════════════════════════════════════════════════════════

class InputHandler:
    """Handles loading text data from .txt, .csv, and .docx files."""

    def load_csv(self, file) -> pd.DataFrame:
        data = pd.read_csv(file)
        if 'text' not in data.columns:
            data = data.rename(columns={data.columns[0]: 'text'})
        if 'id' not in data.columns:
            data.insert(0, 'id', range(1, len(data) + 1))
        if 'source' not in data.columns:
            data['source'] = 'uploaded_csv'
        return data[['id', 'text', 'source']].dropna(subset=['text'])

    def load_txt(self, file) -> pd.DataFrame:
        content = file.read().decode('utf-8')
        lines = [l.strip() for l in content.splitlines() if l.strip()]
        return pd.DataFrame({'id': range(1, len(lines) + 1), 'text': lines, 'source': 'uploaded_txt'})

    def load_docx(self, file) -> pd.DataFrame:
        if not HAS_DOCX:
            raise ImportError("python-docx not installed.")
        doc = docx.Document(file)
        paras = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        return pd.DataFrame({'id': range(1, len(paras) + 1), 'text': paras, 'source': 'uploaded_docx'})

    def load_raw_text(self, text: str) -> pd.DataFrame:
        sentences = re.split(r'(?<=[.!?])\s+', text.strip())
        sentences = [s.strip() for s in sentences if s.strip()]
        return pd.DataFrame({'id': range(1, len(sentences) + 1), 'text': sentences, 'source': 'pasted_text'})


# ═══════════════════════════════════════════════════════════════════════════
# MODULE 2 — PREPROCESSING
# ═══════════════════════════════════════════════════════════════════════════

class Preprocessor:
    """Cleans, tokenizes, and lemmatizes text data."""

    def __init__(self):
        self.stop_words = set(stopwords.words('english'))
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words.update(['said', 'also', 'would', 'could', 'may', 'one',
                                 'new', 'like', 'use', 'used', 'using', 'us',
                                 'get', 'make', 'many', 'much', 'even', 'well'])

    def clean_text(self, text: str) -> str:
        text = text.lower()
        text = re.sub(r'http\S+|www\S+', '', text)
        text = re.sub(r'[^a-z\s]', ' ', text)
        text = re.sub(r'\s+', ' ', text).strip()
        return text

    def process(self, data: pd.DataFrame) -> pd.DataFrame:
        data = data.copy()
        data['cleaned'] = data['text'].astype(str).apply(self.clean_text)
        data['tokens'] = data['cleaned'].apply(word_tokenize)
        data['tokens'] = data['tokens'].apply(
            lambda toks: [t for t in toks if t not in self.stop_words and len(t) > 2])
        data['tokens'] = data['tokens'].apply(
            lambda toks: [self.lemmatizer.lemmatize(t) for t in toks])
        data['processed'] = data['tokens'].apply(lambda t: ' '.join(t))
        return data


# ═══════════════════════════════════════════════════════════════════════════
# MODULE 3 — TOPIC MODELING
# ═══════════════════════════════════════════════════════════════════════════

class TopicModeler:
    """Trains LDA and NMF models and extracts top topics."""

    def __init__(self, n_topics: int = 5, n_top_words: int = 8):
        self.n_topics = n_topics
        self.n_top_words = n_top_words
        self.lda_model = None
        self.lda_vectorizer = None

    def fit_lda(self, docs: list):
        self.lda_vectorizer = CountVectorizer(
            max_df=0.95, min_df=1, max_features=500, stop_words='english')
        X = self.lda_vectorizer.fit_transform(docs)
        n_comp = min(self.n_topics, X.shape[0])
        self.lda_model = LatentDirichletAllocation(
            n_components=n_comp, random_state=42, max_iter=20, learning_method='online')
        self.lda_model.fit(X)
        return self.lda_model, X

    def get_topics(self, model, vectorizer, label='Topic') -> dict:
        feature_names = vectorizer.get_feature_names_out()
        topics = {}
        for idx, comp in enumerate(model.components_):
            top_idx = comp.argsort()[:-self.n_top_words - 1:-1]
            top_words = [feature_names[i] for i in top_idx]
            topics[f"{label} {idx + 1}"] = top_words
        return topics

    def assign_topics(self, docs: list) -> list:
        X = self.lda_vectorizer.transform(docs)
        dist = self.lda_model.transform(X)
        return dist.argmax(axis=1).tolist()


# ═══════════════════════════════════════════════════════════════════════════
# MODULE 4 — SENTIMENT ANALYSIS (offline lexicon-based)
# ═══════════════════════════════════════════════════════════════════════════

class SentimentAnalyzer:
    """Classifies text as positive, negative, or neutral. Fully offline."""

    POSITIVE_WORDS = {
        'good', 'great', 'excellent', 'amazing', 'wonderful', 'fantastic', 'positive',
        'happy', 'success', 'successful', 'improve', 'improving', 'improved', 'better',
        'best', 'effective', 'innovative', 'breakthrough', 'promising', 'thrilled',
        'excited', 'love', 'gain', 'growth', 'surge', 'incredible', 'remarkable',
        'optimize', 'progress', 'strong', 'boost', 'benefit', 'beneficial', 'advance',
        'advanced', 'opportunity', 'celebrate', 'hope', 'hopeful', 'win', 'winning',
        'efficient', 'accurate', 'precision', 'revolutionize', 'revolutionary',
        'popular', 'expand', 'expanding', 'thriving', 'optimistic'
    }

    NEGATIVE_WORDS = {
        'bad', 'terrible', 'awful', 'negative', 'fail', 'failure', 'crisis', 'threat',
        'threatening', 'danger', 'dangerous', 'devastating', 'alarming', 'concern',
        'concerned', 'problem', 'issue', 'stress', 'stressful', 'volatile', 'breach',
        'criticism', 'criticize', 'warning', 'poor', 'loss', 'shortage', 'violence',
        'disaster', 'severe', 'collapse', 'decline', 'drop', 'risk', 'worry', 'fear',
        'scrutiny', 'damage', 'struggle', 'struggling', 'hardship', 'disrupt',
        'disruption', 'tension', 'pressure', 'displaced', 'destroy', 'destroying',
        'destroyed', 'exposed', 'vulnerable'
    }

    def analyze(self, text: str) -> dict:
        words = re.findall(r"[a-zA-Z']+", text.lower())
        if not words:
            return {'polarity': 0.0, 'subjectivity': 0.0, 'sentiment': 'neutral'}

        pos_hits = sum(1 for w in words if w in self.POSITIVE_WORDS)
        neg_hits = sum(1 for w in words if w in self.NEGATIVE_WORDS)

        polarity = round((pos_hits - neg_hits) / len(words), 4)
        subjectivity = round((pos_hits + neg_hits) / len(words), 4)

        if polarity > 0.015:
            label = 'positive'
        elif polarity < -0.015:
            label = 'negative'
        else:
            label = 'neutral'

        return {'polarity': polarity, 'subjectivity': subjectivity, 'sentiment': label}

    def analyze_batch(self, data: pd.DataFrame) -> pd.DataFrame:
        results = data['text'].astype(str).apply(self.analyze)
        data = data.copy()
        data['polarity'] = results.apply(lambda r: r['polarity'])
        data['subjectivity'] = results.apply(lambda r: r['subjectivity'])
        data['sentiment'] = results.apply(lambda r: r['sentiment'])
        return data


# ═══════════════════════════════════════════════════════════════════════════
# MODULE 5 — SUMMARIZATION
# ═══════════════════════════════════════════════════════════════════════════

class Summarizer:
    """Extractive summarizer using TF-IDF sentence scoring."""

    def extractive_summary(self, text: str, n_sentences: int = 3) -> str:
        sentences = sent_tokenize(text)
        if len(sentences) <= n_sentences:
            return text

        stop = set(stopwords.words('english'))
        words = [w.lower() for w in word_tokenize(text)
                 if w.isalpha() and w.lower() not in stop]
        freq = Counter(words)
        max_f = max(freq.values()) if freq else 1
        freq = {w: f / max_f for w, f in freq.items()}

        scores = {}
        for s in sentences:
            score = sum(freq.get(w.lower(), 0) for w in word_tokenize(s) if w.isalpha())
            scores[s] = score / (len(word_tokenize(s)) + 1)

        top = sorted(scores, key=scores.get, reverse=True)[:n_sentences]
        return ' '.join(s for s in sentences if s in top)

    def summarize_corpus(self, data: pd.DataFrame, n: int = 3) -> str:
        combined = ' '.join(data['text'].astype(str).tolist())
        return self.extractive_summary(combined, n_sentences=n)


# ═══════════════════════════════════════════════════════════════════════════
# CACHED PIPELINE RUNNER
# ═══════════════════════════════════════════════════════════════════════════

@st.cache_data(show_spinner=False)
def run_pipeline(df: pd.DataFrame, n_topics: int):
    preprocessor = Preprocessor()
    df = preprocessor.process(df)

    modeler = TopicModeler(n_topics=n_topics)
    docs = df['processed'].tolist()
    docs = [d if d.strip() else 'empty' for d in docs]  # avoid empty-doc errors
    modeler.fit_lda(docs)
    topics = modeler.get_topics(modeler.lda_model, modeler.lda_vectorizer, 'Topic')
    df['topic'] = modeler.assign_topics(docs)

    analyzer = SentimentAnalyzer()
    df = analyzer.analyze_batch(df)

    summarizer = Summarizer()
    summary = summarizer.summarize_corpus(df, n=3)

    return df, topics, summary


def build_dashboard(df: pd.DataFrame, topics: dict):
    DARK = '#161b22'
    PALETTE = {'positive': '#2ecc71', 'neutral': '#3498db', 'negative': '#e74c3c'}

    fig = plt.figure(figsize=(16, 10), facecolor='#0d1117')
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.5, wspace=0.35)

    # 1. Sentiment pie
    ax1 = fig.add_subplot(gs[0, 0]); ax1.set_facecolor(DARK)
    sc = df['sentiment'].value_counts()
    colors = [PALETTE.get(s, '#95a5a6') for s in sc.index]
    ax1.pie(sc.values, labels=sc.index, colors=colors, autopct='%1.0f%%',
            startangle=90, textprops={'color': 'white', 'fontsize': 10})
    ax1.set_title('Sentiment Distribution', color='white', fontsize=12)

    # 2. Sentiment bar
    ax2 = fig.add_subplot(gs[0, 1]); ax2.set_facecolor(DARK)
    bars = ax2.bar(sc.index, sc.values, color=colors, width=0.5)
    for bar, v in zip(bars, sc.values):
        ax2.text(bar.get_x() + bar.get_width()/2, v + 0.1, str(v),
                  ha='center', color='white', fontsize=10, fontweight='bold')
    ax2.set_title('Sentiment Count', color='white', fontsize=12)
    ax2.tick_params(colors='white'); ax2.spines[:].set_visible(False)

    # 3. Polarity histogram
    ax3 = fig.add_subplot(gs[0, 2]); ax3.set_facecolor(DARK)
    ax3.hist(df['polarity'], bins=10, color='#58a6ff', edgecolor='#0d1117', alpha=0.85)
    ax3.axvline(0, color='#e74c3c', linestyle='--', linewidth=1.3)
    ax3.set_title('Polarity Distribution', color='white', fontsize=12)
    ax3.tick_params(colors='white'); ax3.spines[:].set_visible(False)

    # 4. Top keywords
    ax4 = fig.add_subplot(gs[1, 0]); ax4.set_facecolor(DARK)
    all_words = ' '.join(df['processed'].dropna().tolist()).split()
    top_words = Counter(all_words).most_common(10)
    if top_words:
        words_list, counts_list = zip(*top_words)
        cmap = matplotlib.colormaps['Blues'].resampled(len(words_list) + 4)
        bar_colors = [cmap(i + 3) for i in range(len(words_list))]
        ax4.barh(list(words_list)[::-1], list(counts_list)[::-1], color=bar_colors[::-1])
    ax4.set_title('Top Keywords', color='white', fontsize=12)
    ax4.tick_params(colors='white'); ax4.spines[:].set_visible(False)

    # 5. Topics
    ax5 = fig.add_subplot(gs[1, 1]); ax5.set_facecolor(DARK); ax5.axis('off')
    ax5.set_title('Discovered Topics', color='white', fontsize=12)
    tc = ['#58a6ff', '#3fb950', '#d29922', '#f78166', '#bc8cff']
    for i, (name, words) in enumerate(list(topics.items())[:5]):
        ax5.text(0.02, 0.9 - i * 0.18, f"● {name}:", transform=ax5.transAxes,
                  color=tc[i % len(tc)], fontsize=9, fontweight='bold')
        ax5.text(0.02, 0.84 - i * 0.18, ', '.join(words[:5]), transform=ax5.transAxes,
                  color='#c9d1d9', fontsize=8)

    # 6. Word cloud
    ax6 = fig.add_subplot(gs[1, 2]); ax6.set_facecolor(DARK)
    all_text = ' '.join(df['processed'].dropna().tolist())
    if HAS_WORDCLOUD and all_text.strip():
        wc = WordCloud(width=380, height=200, background_color=DARK,
                        colormap='Blues', max_words=50).generate(all_text)
        ax6.imshow(wc, interpolation='bilinear')
        ax6.axis('off')
    else:
        ax6.text(0.5, 0.5, 'No word cloud', ha='center', va='center',
                  color='#8b949e', transform=ax6.transAxes)
        ax6.axis('off')
    ax6.set_title('Word Cloud', color='white', fontsize=12)

    fig.patch.set_facecolor('#0d1117')
    return fig


def build_report(df: pd.DataFrame, topics: dict, summary: str) -> str:
    lines = []
    lines.append("=" * 60)
    lines.append("  NarrativeNexus — Automated Analysis Report")
    lines.append("=" * 60)
    lines.append(f"\nDocuments Analyzed : {len(df)}")
    lines.append(f"Sources            : {', '.join(df['source'].unique())}")

    sc = df['sentiment'].value_counts()
    lines.append("\n── Sentiment Summary ──────────────────────")
    for s, c in sc.items():
        pct = round(c / len(df) * 100, 1)
        bar = '█' * int(pct / 4)
        lines.append(f"  {s:<10} {bar:<25} {c:>3} ({pct}%)")

    lines.append(f"\n  Avg Polarity : {df['polarity'].mean():.3f}")

    lines.append("\n── Discovered Topics ──────────────────────")
    for name, words in list(topics.items())[:5]:
        lines.append(f"  {name:<10} → {', '.join(words[:6])}")

    lines.append("\n── Corpus Summary ─────────────────────────")
    lines.append(f"  {summary}")

    lines.append("\n── Actionable Insights ────────────────────")
    neg_pct = sc.get('negative', 0) / len(df) * 100
    if neg_pct > 30:
        lines.append("  ⚠ High negative content. Consider response strategy.")
    lines.append("  ✔ Clear thematic clusters detected.")
    lines.append("  ✔ Sentiment guides audience targeting.")
    lines.append("\n" + "=" * 60)
    return '\n'.join(lines)


# ═══════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("## 🧠 NarrativeNexus")
    st.caption("Dynamic Text Analysis Platform")
    st.markdown("---")

    input_mode = st.radio("Choose input method:", ["📝 Paste Text", "📁 Upload File", "🎲 Use Sample Dataset"])

    n_topics = st.slider("Number of topics to discover", min_value=2, max_value=8, value=5)

    st.markdown("---")
    st.markdown("**Pipeline Modules**")
    st.caption("1️⃣ Input Handling\n\n2️⃣ Preprocessing\n\n3️⃣ Topic Modeling (LDA)\n\n4️⃣ Sentiment Analysis\n\n5️⃣ Summarization\n\n6️⃣ Visualization")
    st.markdown("---")
    st.caption("Built by Gurram Sai Krishna | Internship Project")


# ═══════════════════════════════════════════════════════════════════════════
# MAIN PAGE
# ═══════════════════════════════════════════════════════════════════════════

st.title("🧠 NarrativeNexus")
st.markdown("##### Dynamic Text Analysis Platform — Topic Modeling, Sentiment Analysis & Summarization")
st.markdown("---")

handler = InputHandler()
raw_df = None

if input_mode == "📝 Paste Text":
    text_input = st.text_area(
        "Paste your text below (articles, reviews, social posts, reports...)",
        height=180,
        placeholder="Artificial intelligence is transforming industries. Machine learning models are achieving breakthrough accuracy in medical diagnosis. However, concerns about data privacy and algorithmic bias remain significant challenges..."
    )
    if st.button("🚀 Analyze Text") and text_input.strip():
        raw_df = handler.load_raw_text(text_input)

elif input_mode == "📁 Upload File":
    uploaded = st.file_uploader("Upload a .csv, .txt, or .docx file", type=['csv', 'txt', 'docx'])
    if uploaded and st.button("🚀 Analyze File"):
        ext = uploaded.name.split('.')[-1].lower()
        try:
            if ext == 'csv':
                raw_df = handler.load_csv(uploaded)
            elif ext == 'txt':
                raw_df = handler.load_txt(uploaded)
            elif ext == 'docx':
                raw_df = handler.load_docx(uploaded)
        except Exception as e:
            st.error(f"Error loading file: {e}")

else:  # Sample dataset
    if st.button("🚀 Run on Sample Dataset"):
        sample_data = [
            ("Artificial intelligence is revolutionizing healthcare by enabling faster and more accurate diagnoses. Machine learning models can now detect cancer from medical images with remarkable precision.", "medical"),
            ("The stock market saw significant gains today as tech companies reported strong quarterly earnings. Investors are optimistic about the future of AI-driven businesses.", "finance"),
            ("Climate change continues to pose an existential threat to biodiversity. Scientists warn that immediate action is required to prevent irreversible damage to ecosystems.", "environment"),
            ("The new smartphone features an incredible camera system with AI-powered photo enhancement. Users are thrilled with the battery life and sleek design.", "tech"),
            ("Rising inflation is causing financial stress for millions of families. The government is under pressure to implement economic relief measures.", "finance"),
            ("Researchers have developed a breakthrough vaccine that could prevent multiple strains of influenza. Clinical trials show 95% effectiveness with minimal side effects.", "medical"),
            ("Electric vehicles are becoming increasingly popular as battery technology improves. Many consumers are making the switch to reduce their carbon footprint.", "environment"),
            ("A major cybersecurity breach exposed the personal data of millions of users. The company is facing severe criticism for inadequate data protection measures.", "tech"),
            ("Deforestation in the Amazon rainforest has reached alarming levels. Environmental activists are calling for stronger international policies to protect natural habitats.", "environment"),
            ("Medical researchers are making progress in developing treatments for Alzheimer's disease. New drug trials show promising results in slowing cognitive decline.", "medical"),
            ("Global trade tensions are impacting supply chains and driving up prices for consumers. Economists predict continued volatility in commodity markets.", "finance"),
            ("Renewable energy investments have surged as governments commit to net-zero carbon emissions. Solar and wind power are becoming cost-competitive with fossil fuels.", "environment"),
            ("Social media platforms are facing increased regulatory scrutiny over data privacy and misinformation. Users are growing concerned about how their data is being used.", "tech"),
            ("A new study reveals that regular exercise can significantly reduce the risk of heart disease and stroke. Doctors recommend at least 30 minutes of physical activity daily.", "medical"),
            ("Cryptocurrency markets remain volatile as regulatory uncertainty continues. Bitcoin dropped sharply after government announcements of potential restrictions.", "finance"),
        ]
        raw_df = pd.DataFrame(sample_data, columns=['text', 'source'])
        raw_df.insert(0, 'id', range(1, len(raw_df) + 1))


# ═══════════════════════════════════════════════════════════════════════════
# RUN PIPELINE & DISPLAY RESULTS
# ═══════════════════════════════════════════════════════════════════════════

if raw_df is not None and len(raw_df) > 0:
    with st.spinner("Running NLP pipeline — preprocessing, topic modeling, sentiment analysis..."):
        df, topics, summary = run_pipeline(raw_df, n_topics)

    st.success(f"✅ Analysis complete — {len(df)} document(s) processed")

    tab1, tab2, tab3, tab4 = st.tabs(["📊 Overview", "🖥 Dashboard", "📄 Documents", "📋 Report"])

    with tab1:
        col1, col2, col3, col4 = st.columns(4)
        sc = df['sentiment'].value_counts()
        col1.metric("Documents", len(df))
        col2.metric("Positive", sc.get('positive', 0))
        col3.metric("Negative", sc.get('negative', 0))
        col4.metric("Avg Polarity", f"{df['polarity'].mean():.3f}")

        st.markdown("#### 🔍 Discovered Topics")
        topic_cols = st.columns(min(len(topics), 5))
        for i, (name, words) in enumerate(list(topics.items())[:5]):
            with topic_cols[i % len(topic_cols)]:
                st.markdown(f"**{name}**")
                st.caption(", ".join(words[:6]))

        st.markdown("#### 📝 Auto-Generated Summary")
        st.info(summary)

    with tab2:
        fig = build_dashboard(df, topics)
        st.pyplot(fig)

    with tab3:
        st.markdown("#### Document-level Results")
        display_df = df[['id', 'text', 'sentiment', 'polarity', 'topic', 'source']]
        st.dataframe(display_df, use_container_width=True, height=400)

        csv_buf = io.StringIO()
        display_df.to_csv(csv_buf, index=False)
        st.download_button("⬇️ Download Results CSV", csv_buf.getvalue(),
                            file_name="narrativenexus_results.csv", mime="text/csv")

    with tab4:
        report_text = build_report(df, topics, summary)
        st.code(report_text, language=None)
        st.download_button("⬇️ Download Report (.txt)", report_text,
                            file_name="narrativenexus_report.txt", mime="text/plain")

else:
    st.info("👈 Choose an input method in the sidebar, then click the analyze button to get started.")

    st.markdown("### What this platform does")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**🔍 Topic Modeling**")
        st.caption("Discovers hidden themes using LDA — no manual labeling needed.")
    with c2:
        st.markdown("**💬 Sentiment Analysis**")
        st.caption("Classifies text as positive, negative, or neutral.")
    with c3:
        st.markdown("**📋 Auto Summarization**")
        st.caption("Extracts the most important sentences automatically.")
