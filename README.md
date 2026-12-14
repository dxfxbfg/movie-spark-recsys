# 基于 Spark 的电影数据分析与推荐系统

以 MovieLens 1M 数据集为对象，用 HDFS 存放原始数据、Spark 完成统计分析与推荐计算，结果写入 JSON，再由 Flask + ECharts 提供图形化界面。

## 运行环境

- Hadoop 3.3.6（HDFS）
- Spark 3.5.9（PySpark，local 模式）
- Python 3.10、Flask 3

## 数据准备

从 https://grouplens.org/datasets/movielens/1m/ 下载 `ml-1m.zip`，解压后把三个 `.dat` 文件上传到 HDFS：

```bash
hdfs dfs -mkdir -p /movie
hdfs dfs -put ratings.dat movies.dat users.dat /movie/
```

## 运行分析作业

```bash
cd jobs
spark-submit --master local[4] --driver-memory 4g analyze.py
spark-submit --master local[4] --driver-memory 4g recommend.py
```

两个作业分别写出 `results/stats.json` 与 `results/recommend.json`。
HDFS 地址可用环境变量 `MOVIE_HDFS` 覆盖，默认 `hdfs://localhost:9000/movie`。

## 启动可视化界面

```bash
pip install -r requirements.txt
cd web
python app.py
```

浏览器打开 http://127.0.0.1:5000 ，包含数据概览、榜单与分布、个性化推荐三个页面。

## 结果

| 方法 | Precision@10 | RMSE |
| --- | --- | --- |
| 热门基线 | 0.0413 | — |
| ItemCF（候选 800、邻居 20） | 0.1249 | — |
| ALS rank=10 | 0.0200（过滤后 0.0562） | 0.8802 |
| ALS rank=20 | 0.0290（过滤后 0.0588） | 0.8790 |
| ALS rank=50（过滤冷门片后 0.0620） | 0.0358 | 0.8796 |
