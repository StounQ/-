# YouTube Trend Analyzer

This repository contains a Python script that collects trending video data from YouTube and recommends topics based on frequent key phrases. Data is stored in an SQLite database so the script can analyze historical trends across multiple regions.

## Features

* Fetch trending videos for one or more regions using the YouTube Data API v3.
* Store video metadata and statistics in `trends.db` (SQLite).
* Extract key phrases from titles and descriptions using a simplified RAKE algorithm.
* Weight phrases by view counts and optionally cluster similar phrases with KMeans.
* Command line interface with subcommands for data collection and topic recommendation.

## Setup

1. Install Python 3.9+ and create a virtual environment (recommended).
2. Install dependencies:
   ```bash
   pip install google-api-python-client nltk scikit-learn
   python -m nltk.downloader stopwords
   ```
3. Obtain a YouTube Data API key from Google Cloud Console and save it in `config.json`:
   ```json
   {
     "api_key": "YOUR_API_KEY"
   }
   ```
4. Optional: add `config.json` and `trends.db` to your `.gitignore`.

## Usage

### Collect trending data

Fetch trending videos for multiple regions and store them in the database:

```bash
python trend_analyzer.py collect --regions US,RU,GB --max-results 50
```

### Show recommended topics

Analyze phrases from the last 7 days (default) and show top 20 topics:

```bash
python trend_analyzer.py topics --days 7 --top 20 --clusters 5
```

The `--clusters` option groups similar phrases using KMeans (requires `scikit-learn`).

### Web interface

For a quick browser-based overview of hot topics, run the Flask application:

```bash
pip install flask google-api-python-client nltk
python -m nltk.downloader stopwords  # if not downloaded already
python app.py
```

Open <http://127.0.0.1:5000/> and choose a region and language. The page
displays 20+ weighted phrases gathered from current trending videos to help
select the hottest themes. This web tool offers no guarantee that any
particular video will go viral, but it can highlight popular topics worth
exploring.

---

This tool surfaces popular topics but **cannot guarantee** that any particular video will go viral. Success depends on content quality, timing, and many other factors.
