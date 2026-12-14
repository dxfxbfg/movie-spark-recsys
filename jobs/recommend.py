"""电影推荐：ItemCF 协同过滤与 ALS 矩阵分解，并按时间切分做离线评估。"""
import json
import os
from itertools import combinations

from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.recommendation import ALS
from pyspark.sql import Window
from pyspark.sql import functions as F

from common import RESULT_DIR, load_movies, load_ratings, spark_session

TOP_ITEMS = 800       # 参与相似度计算的电影数（按评分数取前 N）
NEIGHBORS = 20        # 每部电影保留的相似邻居数
MIN_COOC = 5          # 共现次数下限，过滤偶然共现
MIN_HOT = 20          # 推荐结果的最低评分人数，用于过滤冷门片
K = 10                # 推荐列表长度


def split_by_time(ratings):
    """每个用户按时间取最后 20% 的评分作为测试集，不足 5 条的整条进训练集。"""
    window = Window.partitionBy("user").orderBy(F.col("ts").desc())
    ranked = ratings.withColumn("rk", F.row_number().over(window)) \
        .withColumn("cnt", F.count("*").over(Window.partitionBy("user")))
    is_test = (F.col("cnt") >= 5) & (F.col("rk") <= F.floor(F.col("cnt") * 0.2))
    test = ranked.filter(is_test).drop("rk", "cnt")
    train = ranked.filter(~is_test).drop("rk", "cnt")
    return train, test


def item_similarity(train, top_items):
    freq = train.groupBy("item").count()
    pairs = (train.filter(F.col("item").isin(top_items))
             .select("user", "item").rdd
             .map(lambda r: (r[0], r[1]))
             .groupByKey()
             .flatMap(lambda kv: combinations(sorted(set(kv[1])), 2))
             .map(lambda p: (p, 1))
             .reduceByKey(lambda a, b: a + b)
             .filter(lambda p: p[1] >= MIN_COOC)
             .map(lambda p: (p[0][0], p[0][1], p[1])))
    cooc = pairs.toDF(["i", "j", "cooc"])

    sim = (cooc
           .join(freq.withColumnRenamed("item", "i").withColumnRenamed("count", "ci"), "i")
           .join(freq.withColumnRenamed("item", "j").withColumnRenamed("count", "cj"), "j")
           .withColumn("sim", F.col("cooc") / F.sqrt(F.col("ci") * F.col("cj")))
           .select("i", "j", "sim"))
    both = sim.union(sim.select(F.col("j").alias("i"), F.col("i").alias("j"), "sim"))

    window = Window.partitionBy("i").orderBy(F.col("sim").desc())
    return both.withColumn("rk", F.row_number().over(window)).filter(F.col("rk") <= NEIGHBORS).drop("rk")


def top_k(frame, k=K):
    window = Window.partitionBy("user").orderBy(F.col("score").desc())
    return frame.withColumn("rk", F.row_number().over(window)).filter(F.col("rk") <= k).drop("rk")


def precision_at_k(recommended, test, users):
    hits = (recommended.select("user", "item").distinct()
            .join(test.select("user", "item").distinct(), ["user", "item"]))
    per_user = hits.groupBy("user").count()
    total = per_user.agg(F.sum("count")).first()[0] or 0
    return round(total / (K * users), 4) if users else 0.0


def itemcf_recommend(train, test, sims, movies, users):
    user_items = train.select("user", "item")
    scores = (user_items.join(sims, user_items.item == sims.i)
              .join(movies.select(F.col("item").alias("i"), F.col("title").alias("why")), "i")
              .select("user", F.col("j").alias("item"), "sim", "why"))
    agg = (scores.groupBy("user", "item")
           .agg(F.sum("sim").alias("score"), F.max_by("why", "sim").alias("why")))
    unseen = agg.join(user_items, ["user", "item"], "left_anti")
    recommended = top_k(unseen)
    prec = precision_at_k(recommended, test, users)
    return recommended, prec


def popularity_baseline(spark, train, test, users):
    """热门基线：直接给所有用户推荐训练集中评分数最多的 10 部电影。"""
    hot = [r["item"] for r in train.groupBy("item").count().orderBy(F.desc("count")).limit(K).collect()]
    rows = [(u["user"], i) for u in test.select("user").distinct().collect() for i in hot]
    rec = spark.createDataFrame(rows, ["user", "item"])
    return precision_at_k(rec, test, users)


def hot_items(train, threshold=MIN_HOT):
    """评分数达到阈值的电影集合，用于过滤推荐结果里的冷门片。"""
    return train.groupBy("item").count().filter(F.col("count") >= threshold).select("item")


def als_grid(train, test):
    evaluator = RegressionEvaluator(metricName="rmse", labelCol="rating", predictionCol="prediction")
    results = []
    models = {}
    for rank in (10, 20, 50):
        als = ALS(userCol="user", itemCol="item", ratingCol="rating", rank=rank,
                  regParam=0.1, maxIter=10, coldStartStrategy="drop", seed=42)
        model = als.fit(train)
        rmse = evaluator.evaluate(model.transform(test))
        rec = model.recommendForAllUsers(200)
        exploded = (rec.select("user", F.explode("recommendations").alias("r"))
                    .select("user", F.col("r.item").alias("item"), F.col("r.rating").alias("score")))
        unseen = exploded.join(train.select("user", "item"), ["user", "item"], "left_anti")
        users = test.select("user").distinct().count()
        prec = precision_at_k(top_k(unseen), test, users)
        unseen_hot = unseen.join(hot_items(train), "item")
        prec_hot = precision_at_k(top_k(unseen_hot), test, users)
        results.append({"rank": rank, "rmse": round(rmse, 4),
                        "precision": prec, "precision_hot": prec_hot})
        models[rank] = model
    return results, models


def main():
    spark = spark_session("MovieRecommend")
    ratings = load_ratings(spark).cache()
    movies = load_movies(spark).cache()

    train, test = split_by_time(ratings)
    train.cache()
    n_train, n_test = train.count(), test.count()
    print("训练集 %d 条，测试集 %d 条" % (n_train, n_test))

    top_items = [r["item"] for r in train.groupBy("item").count()
                 .orderBy(F.desc("count")).limit(TOP_ITEMS).collect()]
    sims = item_similarity(train, top_items).cache()
    print("相似度表规模 %d" % sims.count())

    n_eval_users = test.select("user").distinct().count()
    itemcf_rec, itemcf_prec = itemcf_recommend(train, test, sims, movies, n_eval_users)
    print("ItemCF Precision@10 = %.4f" % itemcf_prec)

    pop_prec = popularity_baseline(spark, train, test, n_eval_users)
    print("热门基线 Precision@10 = %.4f" % pop_prec)

    als_results, models = als_grid(train, test)
    for r in als_results:
        print("ALS rank=%d RMSE=%.4f Precision@10=%.4f" % (r["rank"], r["rmse"], r["precision"]))

    best = max(als_results, key=lambda r: (r["precision_hot"], -r["rmse"]))
    best_model = models[best["rank"]]
    rec = best_model.recommendForAllUsers(200)
    als_all = (rec.select("user", F.explode("recommendations").alias("r"))
               .select("user", F.col("r.item").alias("item"), F.col("r.rating").alias("score")))
    als_all = als_all.join(train.select("user", "item"), ["user", "item"], "left_anti")
    als_all = als_all.join(hot_items(train), "item")
    als_rec = top_k(als_all).cache()

    case_users = [r["user"] for r in train.groupBy("user").count()
                  .filter((F.col("count") >= 150) & (F.col("count") <= 300))
                  .orderBy("user").limit(4).collect()]
    case_users.sort()

    cases = []
    for u in case_users:
        history = [{"title": r["title"], "rating": r["rating"]}
                   for r in (train.filter(F.col("user") == u).join(movies, "item")
                             .orderBy(F.desc("ts")).limit(8).collect())]
        cf = [{"title": r["title"], "score": round(r["score"], 3), "why": r["why"]}
              for r in (itemcf_rec.filter(F.col("user") == u).join(movies, "item")
                        .orderBy(F.desc("score")).collect())]
        al = [{"title": r["title"], "score": round(r["score"], 3)}
              for r in (als_rec.filter(F.col("user") == u).join(movies, "item")
                        .orderBy(F.desc("score")).collect())]
        cases.append({"user": u,
                      "count": train.filter(F.col("user") == u).count(),
                      "history": history, "itemcf": cf, "als": al})

    data = {
        "split": {"train": n_train, "test": n_test},
        "itemcf": {"precision": itemcf_prec, "neighbors": NEIGHBORS,
                   "top_items": TOP_ITEMS, "min_cooc": MIN_COOC},
        "popularity": {"precision": pop_prec},
        "als": als_results,
        "best_rank": best["rank"],
        "cases": cases,
    }
    os.makedirs(RESULT_DIR, exist_ok=True)
    with open(os.path.join(RESULT_DIR, "recommend.json"), "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    print("已写出 results/recommend.json")
    spark.stop()


if __name__ == "__main__":
    main()
