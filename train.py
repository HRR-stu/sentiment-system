# -*- coding: utf-8 -*-
"""离线训练脚本：读取语料 -> 训练 TF-IDF + 朴素贝叶斯 -> 保存模型。"""
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from model_core import train_and_save, load_corpus, build_pipeline, MODEL_PATH


def main():
    texts, labels = load_corpus()
    print(f"语料总量：{len(texts)} 条（正面 {sum(labels)}，负面 {len(labels)-sum(labels)}）")

    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels)

    pipe = build_pipeline()
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    print(f"测试集准确率：{accuracy_score(y_test, pred):.4f}")
    print(classification_report(y_test, pred, target_names=["负面", "正面"]))

    # 用全部语料重新训练并落盘，供 Web 服务加载
    pipe, total = train_and_save()
    print(f"模型已保存至：{MODEL_PATH}（基于全部 {total} 条语料训练）")


if __name__ == "__main__":
    main()
