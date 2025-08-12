from collections import Counter, defaultdict
from pathlib import Path

from flask import Flask, render_template, request

from trend_analyzer import (
    fetch_trending_videos,
    get_youtube_client,
    load_api_key,
    rake_phrases,
)

app = Flask(__name__)

# Load API key and initialize YouTube client once at startup
API_KEY = load_api_key(Path("config.json"))
SERVICE = get_youtube_client(API_KEY)


def extract_topics(videos, language: str, top_n: int = 25):
    """Return weighted top phrases from a list of video resources."""
    texts = []
    views = []
    for v in videos:
        snippet = v["snippet"]
        stats = v.get("statistics", {})
        texts.append(f"{snippet.get('title', '')} {snippet.get('description', '')}")
        views.append(int(stats.get("viewCount", 0)))

    phrase_scores = rake_phrases(texts, language)
    weighted = defaultdict(float)
    for text, view in zip(texts, views):
        lower = text.lower()
        for phrase, score in phrase_scores.items():
            if phrase in lower:
                weighted[phrase] += score * view
    return Counter(weighted).most_common(top_n)


@app.route("/", methods=["GET", "POST"])
def index():
    region = request.form.get("region", "US")
    language = request.form.get("language", "english")
    top_n = max(20, int(request.form.get("top_n", 25)))
    topics = []
    error = None

    if request.method == "POST":
        try:
            videos = fetch_trending_videos(SERVICE, region, 50)
            topics = extract_topics(videos, language, top_n)
        except Exception as exc:  # pragma: no cover - API/network errors
            error = str(exc)

    return render_template(
        "index.html",
        topics=topics,
        region=region,
        language=language,
        top_n=top_n,
        error=error,
    )


if __name__ == "__main__":  # pragma: no cover
    app.run(debug=True)
