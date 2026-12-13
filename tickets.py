"""Task 3: Support ticket NLP classification with confidence-based human escalation."""

import re
import sys

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

CATEGORIES = [
    "billing",
    "installation",
    "no_connection",
    "slow_speed",
]


def clean_text(text):
    """Lowercase text, keep only a-z/0-9/spaces, collapse spaces, and strip ends."""
    lowered = str(text).lower()
    alnum_only = re.sub(r"[^a-z0-9 ]", " ", lowered)
    return re.sub(r"\s+", " ", alnum_only).strip()


def build_text_model():
    """Return the TF-IDF (1-2 grams) + MultinomialNB(alpha=0.1) classification Pipeline."""
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    preprocessor=clean_text,
                    ngram_range=(1, 2),
                ),
            ),
            ("nb", MultinomialNB(alpha=0.1)),
        ]
    )


def train_and_evaluate(df):
    """Split tickets 75/25 stratified, train on train rows, and evaluate on test rows."""
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"],
        df["category"],
        test_size=0.25,
        stratify=df["category"],
        random_state=42,
    )

    model = build_text_model().fit(X_train, y_train)
    y_pred = model.predict(X_test)

    metrics = {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 3),
        "macro_f1": round(float(f1_score(y_test, y_pred, average="macro", zero_division=0)), 3),
    }
    return model, metrics, X_test, y_test


# AI-assisted (Gemini), checked by me
def top_words(model, category, n=5):
    """Return top n words or bigrams for a category sorted by log probability then A-Z."""
    nb = model.named_steps["nb"]
    tfidf = model.named_steps["tfidf"]
    class_idx = list(nb.classes_).index(category)
    log_probs = nb.feature_log_prob_[class_idx]
    feature_names = tfidf.get_feature_names_out()

    ranked = sorted(
        zip(log_probs, feature_names),
        key=lambda item: (-float(item[0]), str(item[1])),
    )
    return [str(word) for _, word in ranked[:n]]


def predict_ticket(model, text, min_confidence=0.5):
    """Predict ticket category and rounded confidence, escalating to needs_human if unsure."""
    probs = model.predict_proba([text])[0]
    best_idx = int(probs.argmax())
    best_prob = float(probs[best_idx])
    best_category = str(model.named_steps["nb"].classes_[best_idx])

    rounded_prob = round(best_prob, 2)
    if best_prob < min_confidence:
        return ("needs_human", rounded_prob)
    return (best_category, rounded_prob)


def main(argv=None):
    """Train on all tickets and classify the CLI ticket text, or print usage cleanly."""
    args = sys.argv[1:] if argv is None else list(argv)
    if not args or not " ".join(args).strip():
        print('Usage: python tickets.py "<ticket text>"', file=sys.stderr)
        return 1

    ticket_text = " ".join(args)
    df = pd.read_csv("data/tickets.csv")
    model = build_text_model().fit(df["text"], df["category"])

    category, prob = predict_ticket(model, ticket_text)
    if category == "needs_human":
        print(f"needs_human ({prob:.2f}) - send to a support agent")
    else:
        print(f"{category} ({prob:.2f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
