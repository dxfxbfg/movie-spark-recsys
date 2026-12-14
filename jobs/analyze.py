"""统计与榜单分析：评分分布、类型分布、时间趋势、活跃度与热门榜。"""
import json
import os

from pyspark.sql import functions as F

from common import RESULT_DIR, load_movies, load_ratings, load_users, spark_session


def main():
    spark = spark_session("MovieStats")
    ratings = load_ratings(spark).cache()
    movies = load_movies(spark)
    users = load_users(spark)

    n_ratings = ratings.count()
    n_users = ratings.select("user").distinct().count()
    n_movies = ratings.select("item").distinct().count()
    avg_rating = ratings.agg(F.avg("rating")).first()[0]
    sparsity = 100.0 * n_ratings / (n_users * n_movies)

    dist = [{"rating": int(r["rating"]), "count": r["count"]}
            for r in ratings.groupBy("rating").count().orderBy("rating").collect()]

    monthly = [{"month": r["month"], "count": r["count"]}
               for r in ratings.withColumn("month", F.date_format(F.from_unixtime("ts"), "yyyy-MM"))
               .groupBy("month").count().orderBy("month").collect()]

    per_user = ratings.groupBy("user").count().withColumnRenamed("count", "n")
    buckets = [(1, 20, "1-20"), (21, 50, "21-50"), (51, 100, "51-100"),
               (101, 200, "101-200"), (201, 500, "201-500"), (501, 10 ** 9, "500+")]
    activity = []
    for low, high, label in buckets:
        c = per_user.filter((F.col("n") >= low) & (F.col("n") <= high)).count()
        activity.append({"bucket": label, "users": c})

    genre_rows = (ratings.join(movies, "item")
                  .withColumn("genre", F.explode(F.split("genres", "\\|")))
                  .groupBy("genre")
                  .agg(F.count("*").alias("count"), F.round(F.avg("rating"), 3).alias("avg")))
    genres = [{"genre": r["genre"], "count": r["count"], "avg": r["avg"]}
              for r in genre_rows.orderBy(F.desc("count")).collect()]

    with_movies = ratings.join(movies, "item")
    top_movies = [{"item": r["item"], "title": r["title"], "count": r["count"], "avg": round(r["avg"], 3)}
                  for r in with_movies.groupBy("item", "title")
                  .agg(F.count("*").alias("count"), F.avg("rating").alias("avg"))
                  .orderBy(F.desc("count")).limit(20).collect()]

    top_rated = [{"item": r["item"], "title": r["title"], "count": r["count"], "avg": round(r["avg"], 3)}
                 for r in with_movies.groupBy("item", "title")
                 .agg(F.count("*").alias("count"), F.avg("rating").alias("avg"))
                 .filter(F.col("count") >= 100)
                 .orderBy(F.desc("avg"), F.desc("count")).limit(20).collect()]

    joined = ratings.join(users, "user")
    gender = [{"gender": r["gender"], "count": r["count"]}
              for r in joined.groupBy("gender").count().collect()]
    age = [{"age": r["age"], "count": r["count"], "avg": round(r["avg"], 3)}
           for r in joined.groupBy("age")
           .agg(F.count("*").alias("count"), F.avg("rating").alias("avg"))
           .orderBy("age").collect()]

    data = {
        "kpi": {
            "ratings": n_ratings,
            "users": n_users,
            "movies": n_movies,
            "avg_rating": round(avg_rating, 3),
            "sparsity": round(sparsity, 2),
        },
        "rating_dist": dist,
        "monthly": monthly,
        "user_activity": activity,
        "genres": genres,
        "top_movies": top_movies,
        "top_rated": top_rated,
        "gender": gender,
        "age": age,
    }

    os.makedirs(RESULT_DIR, exist_ok=True)
    with open(os.path.join(RESULT_DIR, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)

    print("评分数 %d，用户数 %d，电影数 %d，平均分 %.3f" % (n_ratings, n_users, n_movies, avg_rating))
    print("已写出 results/stats.json")
    spark.stop()


if __name__ == "__main__":
    main()
