import re
from pathlib import Path
from typing import Iterable, List, Set

import emoji
import jieba
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from wordcloud import WordCloud


DATA_PATH = Path("data/douban_comments.csv")
# 支持多个停用词文件，按顺序加载并合并
STOPWORD_PATHS = [
    Path("stopwords.txt"),
    Path("data/chineseStopWords.txt"),
]
TFIDF_OUTPUT = Path("data/tfidf_top_words.csv")
WORDCLOUD_OUTPUT = Path("data/wordcloud.png")

# 基础停用词
BASE_STOPWORDS: Set[str] = {
    "的",
    "了",
    "和",
    "是",
    "在",
    "也",
    "就",
    "都",
    "很",
    "又",
    "还",
    "把",
    "被",
    "但",
    "而",
    "如果",
    "因为",
    "所以",
    "对于",
    "没有",
    "不是",
    "一个",
    "我们",
    "你",
    "我",
    "他",
    "她",
    "它",
    "他们",
    "自己",
    "什么",
    "这样",
    "这种",
    "那个",
    "这个",
    "就是",
    "非常",
    "真的",
    "觉得",
    "还有",
}


def _read_stopfile(path: Path) -> List[str]:
    # 尝试 UTF-8，其次 gb18030，避免因编码报错中断
    encodings = ["utf-8", "utf-8-sig", "gb18030"]
    for enc in encodings:
        try:
            with path.open("r", encoding=enc, errors="ignore") as f:
                return [line.strip() for line in f if line.strip()]
        except Exception:
            continue
    return []


def load_stopwords(paths: List[Path] | None = None) -> Set[str]:
    stopwords = set(BASE_STOPWORDS)
    for p in paths or []:
        if p.exists():
            stopwords.update(_read_stopfile(p))
    return stopwords


def strip_emoji(text: str) -> str:
    try:
        return emoji.replace_emoji(text, replace="")
    except Exception:
        # Fallback if emoji package version differs
        return "".join(ch for ch in text if ch not in emoji.EMOJI_DATA)


def clean_text(text: str) -> str:
    text = str(text)
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = strip_emoji(text)
    text = re.sub(r"[^\u4e00-\u9fa5a-zA-Z0-9\s]", " ", text)
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def tokenize(text: str) -> List[str]:
    return [token.strip() for token in jieba.cut(text) if token.strip()]


def remove_stopwords(tokens: Iterable[str], stopwords: Set[str]) -> List[str]:
    return [tok for tok in tokens if tok not in stopwords and len(tok) > 1]


def compute_tfidf(tokenized_docs: List[str]) -> pd.DataFrame:
    vectorizer = TfidfVectorizer(
        tokenizer=lambda x: x.split(),
        lowercase=False,
        token_pattern=r"(?u)\b\w+\b",
    )
    tfidf_matrix = vectorizer.fit_transform(tokenized_docs)
    terms = vectorizer.get_feature_names_out()
    scores = tfidf_matrix.sum(axis=0).A1
    tfidf_df = (
        pd.DataFrame({"term": terms, "score": scores})
        .sort_values("score", ascending=False)
        .reset_index(drop=True)
    )
    return tfidf_df


def build_wordcloud(freqs: dict, font_path: str | None = None) -> WordCloud:
    font_path = font_path or r"C:\Windows\Fonts\simhei.ttf"
    wc = WordCloud(
        font_path=font_path,
        background_color="white",
        width=1200,
        height=800,
        max_words=200,
    )
    return wc.generate_from_frequencies(freqs)


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Data file not found: {DATA_PATH}. Run douban.py first.")

    df = pd.read_csv(DATA_PATH)
    df = df.dropna(subset=["comment"])
    df["comment"] = df["comment"].astype(str).apply(clean_text)
    df = df[df["comment"].ne("")].drop_duplicates(subset=["comment"])

    stopwords = load_stopwords(STOPWORD_PATHS)
    tokens = df["comment"].apply(tokenize).apply(lambda t: remove_stopwords(t, stopwords))
    df["tokens"] = tokens
    df["segmented"] = df["tokens"].apply(lambda t: " ".join(t))

    tfidf_df = compute_tfidf(df["segmented"].tolist())
    TFIDF_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    tfidf_df.to_csv(TFIDF_OUTPUT, index=False, encoding="utf-8-sig")
    print(f"Saved TF-IDF scores to {TFIDF_OUTPUT}")

    top_words = dict(tfidf_df.head(100).itertuples(index=False, name=None))
    wc = build_wordcloud(top_words)
    wc.to_file(WORDCLOUD_OUTPUT)
    print(f"Saved wordcloud to {WORDCLOUD_OUTPUT}")


if __name__ == "__main__":
    main()
