# -*- coding: utf-8 -*-
"""Flask 后台：提供情感分析 Web 接口。
启动：python app.py  ->  浏览器访问 http://127.0.0.1:5000
"""
from flask import Flask, render_template, request, jsonify
from model_core import load_model, predict

app = Flask(__name__)
# 启动时加载模型（模型文件不存在则现场训练）
model = load_model()


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict_api():
    data = request.get_json(silent=True) or request.form
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify({"error": "请输入需要分析的评论文本"}), 400
    result = predict(model, text)
    result["text"] = text
    return jsonify(result)


@app.route("/health")
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
