# 中文商品评论情感分析系统

基于 **TF-IDF + 逻辑回归** 的中文文本情感二分类 Demo，使用 Flask 提供后台接口与前端页面，
普通 CPU 环境即可运行，无需 GPU、无需外部付费 API。

## 一、功能说明

- 输入一条中文商品评论，输出情感标签（正面 / 负面）、正负类概率与判分词。
- 后台：Flask 提供 `/` 页面与 `/predict` 预测接口。
- 模型：jieba 分词 → TF-IDF 特征 → 逻辑回归分类器（多项式朴素贝叶斯为对照基线）。
- 模型文件（`model/*.pkl`）不纳入版本控制，首次启动或运行 `train.py` 时会自动用语料训练生成。

## 二、环境依赖

- Python 3.9+
- 依赖见 `requirements.txt`：

```bash
pip install -r requirements.txt
```

## 三、快速运行

1. 安装依赖：

```bash
pip install -r requirements.txt
```

2.（可选）离线训练并评估模型：

```bash
python train.py
```

3. 启动 Web 服务：

```bash
python app.py
```

4. 浏览器访问：<http://127.0.0.1:5000>

## 四、目录结构

```
sentiment-system/
├── app.py              # Flask 后台入口
├── model_core.py      # 分词、特征管线、训练/保存/预测核心逻辑
├── train.py           # 离线训练与评估脚本
├── requirements.txt   # 依赖清单
├── data/
│   └── corpus.csv     # 训练语料（text,label；1 正面，0 负面）
├── model/             # 训练产物目录（首次运行自动生成 sentiment_model.pkl）
├── templates/
│   └── index.html     # 前端页面
└── static/
    └── style.css      # 页面样式
```

## 五、接口说明

### GET /

返回前端页面。

### POST /predict

请求体（JSON）：

```json
{ "text": "物流很快，包装严实，客服态度非常好" }
```

返回：

```json
{
  "text": "物流很快，包装严实，客服态度非常好",
  "label": "正面",
  "label_id": 1,
  "prob_positive": 0.72,
  "prob_negative": 0.28,
  "keywords": ["物流", "包装", "严实", "客服", "态度"]
}
```

### GET /health

健康检查，返回 `{"status": "ok"}`。

## 六、实验结果（自建语料 232 条）

- 语料：正面 114 条，负面 118 条，按 8:2 分层划分训练集 / 测试集。
- 测试集准确率约 **78.7%**，宏平均 F1 约 **0.79**。
- 5 折交叉验证准确率均值约 **73%**。
- 对照：多项式朴素贝叶斯交叉验证准确率略低于逻辑回归。

> 结果为小样本统计，扩充语料后准确率可进一步提升。

## 七、录屏 Demo（不超过 1 分钟）建议流程

1. 打开终端，执行 `python app.py`，说明服务已在 5000 端口启动。
2. 浏览器打开 <http://127.0.0.1:5000>，展示首页。
3. 点击“正面示例”，展示判为正面、概率条与关键词。
4. 点击“负面示例”，展示判为负面、概率条与关键词。
5. 手动输入一条混合或自定义评论，演示实时预测。
6.（可选）终端调用 `python train.py` 展示离线训练与指标输出。

## 八、上传 GitHub 步骤

```bash
git init
git add .
git commit -m "课程论文：中文商品评论情感分析系统"
git branch -M main
git remote add origin https://github.com/<你的用户名>/<仓库名>.git
git push -u origin main
```

上传后，把论文封面与“参考文献”中的仓库链接替换为你的真实 GitHub 地址。
