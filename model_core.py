# -*- coding: utf-8 -*-
"""
情感分析核心模块：中文分词 -> TF-IDF 特征 -> 逻辑回归分类器（朴素贝叶斯为对照基线）。
train.py 与 app.py 共用本模块，保证训练与推理使用同一套分词与特征管线。
"""
import os
import re
import csv
import joblib
import jieba
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CORPUS_PATH = os.path.join(BASE_DIR, "data", "corpus.csv")
MODEL_PATH = os.path.join(BASE_DIR, "model", "sentiment_model.pkl")

# 标签含义：1 正面，0 负面
LABEL_MAP = {1: "正面", 0: "负面"}
# 常见停用符号与无意义单字，分词后统一过滤
STOPWORDS = set(["的", "了", "很", "也", "都", "就", "还", "在", "是", "我",
                 "你", "他", "她", "它", "和", "与", "及", "啊", "吧", "呢",
                 "哦", "哈", "呀", "嘛", "这", "那", "个", "些", "上", "下"])


def tokenize(text):
    """中文分词：jieba 切词后去除标点、空白与停用词，返回空格拼接字符串。"""
    text = re.sub(r"[^\u4e00-\u9fa5a-zA-Z0-9]", " ", str(text))
    words = [w for w in jieba.lcut(text) if w.strip() and w not in STOPWORDS]
    return " ".join(words)


def load_corpus(path=CORPUS_PATH):
    """读取 CSV 语料，返回 (文本列表, 标签列表)。"""
    texts, labels = [], []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("text") and row.get("label") is not None:
                texts.append(row["text"])
                labels.append(int(row["label"]))
    return texts, labels


def build_pipeline():
    """构建 TF-IDF + 逻辑回归的 sklearn 管线（朴素贝叶斯作为对照基线）。"""
    return Pipeline([
        ("tfidf", TfidfVectorizer(tokenizer=tokenize, token_pattern=None,
                                   ngram_range=(1, 1), min_df=1)),
        ("clf", LogisticRegression(max_iter=1000, C=1.0)),
    ])


def train_and_save():
    """训练模型并持久化到 MODEL_PATH，返回训练好的管线。"""
    texts, labels = load_corpus()
    pipe = build_pipeline()
    pipe.fit(texts, labels)
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump(pipe, MODEL_PATH)
    return pipe, len(texts)


def load_model():
    """若模型文件已存在则直接加载，否则现场训练后保存。"""
    if os.path.exists(MODEL_PATH):
        return joblib.load(MODEL_PATH)
    pipe, _ = train_and_save()
    return pipe


def predict(pipe, text):
    """对单条文本预测，返回标签、正负类概率与判分词。"""
    label = int(pipe.predict([text])[0])
    proba = pipe.predict_proba([text])[0]
    classes = list(pipe.named_steps["clf"].classes_)
    prob_map = {int(c): round(float(p), 4) for c, p in zip(classes, proba)}
    pos = prob_map.get(1, 0.0)
    neg = prob_map.get(0, 0.0)
    # 取输入分词中权重较高的词作为展示关键词
    words = [w for w in tokenize(text).split() if len(w) > 1]
    return {
        "label": LABEL_MAP[label],
        "label_id": label,
        "prob_positive": pos,
        "prob_negative": neg,
        "keywords": words[:8],
    }
