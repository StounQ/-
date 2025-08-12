import argparse
import json
import re
import sqlite3
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

from googleapiclient.discovery import build
import nltk
from nltk.corpus import stopwords

# Ensure stopwords are available
try:
    nltk.data.find("corpora/stopwords")
except LookupError:  # pragma: no cover - only downloads if missing
    nltk.download("stopwords")


###############################################################################
# Data collection
###############################################################################

def load_api_key(config_path: Path) -> str:
    """Load API key from JSON config file."""
    with config_path.open("r", encoding="utf-8") as f:
        return json.load(f)["api_key"]


def get_youtube_client(api_key: str):
    return build("youtube", "v3", developerKey=api_key)


def fetch_trending_videos(service, region: str, max_results: int) -> List[dict]:
    request = service.videos().list(
        part="snippet,contentDetails,statistics",
        chart="mostPopular",
        regionCode=region,
        maxResults=max_results,
    )
    response = request.execute()
    return response.get("items", [])


###############################################################################
# Database helpers
###############################################################################

SCHEMA = """
CREATE TABLE IF NOT EXISTS videos (
    video_id TEXT PRIMARY KEY,
    title TEXT,
    description TEXT,
    channel_title TEXT,
    tags TEXT,
    category_id TEXT,
    published_at TEXT
);

CREATE TABLE IF NOT EXISTS trending_snapshots (
    video_id TEXT,
    region TEXT,
    view_count INTEGER,
    like_count INTEGER,
    comment_count INTEGER,
    collected_at TEXT,
    PRIMARY KEY (video_id, region, collected_at)
);
"""


def init_db(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.executescript(SCHEMA)
    return conn


def save_videos(conn: sqlite3.Connection, videos: List[dict], region: str) -> None:
    now = datetime.utcnow().isoformat()
    for v in videos:
        vid = v["id"]
        snippet = v["snippet"]
        stats = v.get("statistics", {})
        tags = ",".join(snippet.get("tags", []))
        conn.execute(
            """
            INSERT OR IGNORE INTO videos(video_id, title, description, channel_title,
                                         tags, category_id, published_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                vid,
                snippet.get("title", ""),
                snippet.get("description", ""),
                snippet.get("channelTitle", ""),
                tags,
                snippet.get("categoryId", ""),
                snippet.get("publishedAt", ""),
            ),
        )
        conn.execute(
            """
            INSERT OR REPLACE INTO trending_snapshots
            (video_id, region, view_count, like_count, comment_count, collected_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                vid,
                region,
                int(stats.get("viewCount", 0)),
                int(stats.get("likeCount", 0)),
                int(stats.get("commentCount", 0)),
                now,
            ),
        )
    conn.commit()


###############################################################################
# Phrase extraction and scoring
###############################################################################

WORD_RE = re.compile(r"[\w']+")


def rake_phrases(texts: Iterable[str], language: str) -> Counter:
    """Simplified RAKE implementation returning phrase scores."""
    stop_words = set(stopwords.words(language))

    # Candidate phrases split on stop words
    phrases: List[List[str]] = []
    for text in texts:
        words = [w.lower() for w in WORD_RE.findall(text)]
        phrase: List[str] = []
        for w in words:
            if w in stop_words:
                if phrase:
                    phrases.append(phrase)
                    phrase = []
            else:
                phrase.append(w)
        if phrase:
            phrases.append(phrase)

    # Word scores
    freq: Counter = Counter()
    degree: Counter = Counter()
    for p in phrases:
        degree.update({w: len(p) - 1 for w in p})
        freq.update(p)

    word_score: Dict[str, float] = {}
    for w in freq:
        word_score[w] = (degree[w] + freq[w]) / freq[w]

    # Phrase score = sum of word scores
    phrase_scores = Counter()
    for p in phrases:
        score = sum(word_score[w] for w in p)
        phrase_scores[' '.join(p)] += score

    return phrase_scores


def extract_top_phrases(conn: sqlite3.Connection, days: int, language: str, top_n: int) -> List[Tuple[str, float]]:
    since = (datetime.utcnow() - timedelta(days=days)).isoformat()
    cur = conn.execute(
        """
        SELECT v.title, v.description, s.view_count
        FROM videos v
        JOIN trending_snapshots s ON v.video_id = s.video_id
        WHERE s.collected_at >= ?
        """,
        (since,),
    )
    texts = []
    weights = []
    for title, desc, views in cur:
        texts.append(f"{title} {desc}")
        weights.append(int(views))

    phrases = rake_phrases(texts, language)
    # Weight phrases by summed view counts for videos containing them
    weighted: defaultdict = defaultdict(float)
    for text, view in zip(texts, weights):
        lower = text.lower()
        for phrase in phrases:
            if phrase in lower:
                weighted[phrase] += phrases[phrase] * view
    return Counter(weighted).most_common(top_n)


def cluster_phrases(phrases: List[str], n_clusters: int) -> Dict[int, List[str]]:
    """Cluster phrases into groups using KMeans. Returns cluster -> phrases."""
    try:  # Lazy import to avoid heavy dependency if not needed
        from sklearn.cluster import KMeans
        from sklearn.feature_extraction.text import TfidfVectorizer
    except Exception:  # pragma: no cover - optional feature
        return {0: phrases}

    tfidf = TfidfVectorizer().fit_transform(phrases)
    km = KMeans(n_clusters=n_clusters, n_init=10)
    labels = km.fit_predict(tfidf)
    clusters: Dict[int, List[str]] = defaultdict(list)
    for label, phrase in zip(labels, phrases):
        clusters[label].append(phrase)
    return clusters


###############################################################################
# CLI
###############################################################################

def cmd_collect(args: argparse.Namespace) -> None:
    api_key = load_api_key(Path(args.config))
    service = get_youtube_client(api_key)
    conn = init_db(Path(args.db))
    for region in args.regions.split(','):
        videos = fetch_trending_videos(service, region.strip(), args.max_results)
        save_videos(conn, videos, region.strip())
    print("Data collection completed.")


def cmd_topics(args: argparse.Namespace) -> None:
    conn = init_db(Path(args.db))
    top = extract_top_phrases(conn, args.days, args.language, args.top)
    print(f"Top phrases for last {args.days} days:")
    for idx, (phrase, score) in enumerate(top, 1):
        print(f"{idx:2d}. {phrase} (score: {score:.2f})")
    if args.clusters:
        cluster_map = cluster_phrases([p for p, _ in top], args.clusters)
        print("\nClustered topics:")
        for cid, phs in cluster_map.items():
            joined = ", ".join(phs)
            print(f"[{cid}] {joined}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="YouTube trend analyzer")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_collect = sub.add_parser("collect", help="Collect trending data")
    p_collect.add_argument("--regions", default="US", help="Comma-separated region codes")
    p_collect.add_argument("--max-results", type=int, default=50)
    p_collect.add_argument("--db", default="trends.db")
    p_collect.add_argument("--config", default="config.json")
    p_collect.set_defaults(func=cmd_collect)

    p_topics = sub.add_parser("topics", help="Show top phrases")
    p_topics.add_argument("--db", default="trends.db")
    p_topics.add_argument("--days", type=int, default=7)
    p_topics.add_argument("--language", default="english")
    p_topics.add_argument("--top", type=int, default=20)
    p_topics.add_argument("--clusters", type=int, default=0, help="Cluster phrases if >0")
    p_topics.set_defaults(func=cmd_topics)

    return p


def main(argv: List[str] = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":  # pragma: no cover
    main()
