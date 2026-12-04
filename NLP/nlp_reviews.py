import json
from pathlib import Path
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import word_tokenize
import pandas as pd
import requests
from textblob import TextBlob


def ensure_nltk_data():
    for pkg in ("punkt_tab", "stopwords", "wordnet"):
        try:
            nltk.data.find(f"corpora/{pkg}" if pkg != "punkt_tab" else f"tokenizers/{pkg}")
        except LookupError:
            nltk.download(pkg, quiet=True)


def fetch_ifixit_reviews(limit_guides: int = 15) -> list[dict]:
    resp = requests.get(f"https://www.ifixit.com/api/2.0/guides?limit={limit_guides}", timeout=15)
    resp.raise_for_status()
    guides = resp.json()

    reviews = []
    for guide in guides:
        guide_id = guide.get("guideid")
        if not guide_id:
            continue
        detail = requests.get(f"https://www.ifixit.com/api/2.0/guides/{guide_id}", timeout=15)
        if detail.status_code != 200:
            continue
        for c in detail.json().get("comments", []):
            text = (c.get("text_raw") or "").strip()
            if text:
                reviews.append(
                    {
                        "guide_id": guide_id,
                        "comment_id": c.get("commentid"),
                        "author": (c.get("author") or {}).get("username", ""),
                        "text": text,
                    }
                )
    return reviews


def preprocess_text(text: str, stop_words: set[str], stemmer: PorterStemmer, lemmatizer: WordNetLemmatizer) -> dict:
    tokens = [t.lower() for t in word_tokenize(text) if t.isalpha()]
    filtered = [t for t in tokens if t not in stop_words]
    stemmed = [stemmer.stem(t) for t in filtered]
    lemmatized = [lemmatizer.lemmatize(t) for t in filtered]
    return {
        "tokens": tokens,
        "no_stopwords": filtered,
        "stemmed": stemmed,
        "lemmatized": lemmatized,
    }


def get_sentiment(text: str) -> tuple[str, float]:
    polarity = TextBlob(text).sentiment.polarity
    if polarity > 0:
        return "positive", polarity
    if polarity < 0:
        return "negative", polarity
    return "neutral", polarity


def main():
    ensure_nltk_data()
    stop_words = set(stopwords.words("english"))
    stemmer = PorterStemmer()
    lemmatizer = WordNetLemmatizer()

    reviews = fetch_ifixit_reviews(limit_guides=15)
    results = []
    counts = {"positive": 0, "neutral": 0, "negative": 0}

    for item in reviews:
        processed = preprocess_text(item["text"], stop_words, stemmer, lemmatizer)
        sentiment, polarity = get_sentiment(item["text"])
        counts[sentiment] += 1
        results.append(
            {
                **item,
                **processed,
                "sentiment": sentiment,
                "polarity": round(polarity, 4),
            }
        )

    out_dir = Path(__file__).resolve().parent
    json_path = out_dir / "reviews.json"
    csv_path = out_dir / "reviews.csv"

    json_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame(results).to_csv(csv_path, index=False, encoding="utf-8")

    print(f"Зібрано відгуків: {len(results)}")
    print(f"Збережено у {json_path.name} та {csv_path.name}")
    print(
        f"Тональність (TextBlob): "
        f"позитивних={counts['positive']}, "
        f"нейтральних={counts['neutral']}, "
        f"негативних={counts['negative']}"
    )


if __name__ == "__main__":
    main()
