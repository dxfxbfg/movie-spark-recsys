import os

from pyspark.sql import SparkSession
from pyspark.sql.types import DoubleType, IntegerType, LongType, StringType, StructField, StructType

HDFS_BASE = os.environ.get("MOVIE_HDFS", "hdfs://localhost:9000/movie")
RESULT_DIR = os.environ.get("MOVIE_RESULTS", os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "results"))


def spark_session(app_name):
    return (SparkSession.builder
            .appName(app_name)
            .master(os.environ.get("SPARK_MASTER", "local[4]"))
            .config("spark.sql.shuffle.partitions", "8")
            .config("spark.ui.showConsoleProgress", "false")
            .getOrCreate())


def load_ratings(spark):
    schema = StructType([
        StructField("user", IntegerType()),
        StructField("item", IntegerType()),
        StructField("rating", DoubleType()),
        StructField("ts", LongType()),
    ])
    rdd = spark.sparkContext.textFile(HDFS_BASE + "/ratings.dat")
    rows = rdd.map(lambda line: line.split("::")) \
        .map(lambda p: (int(p[0]), int(p[1]), float(p[2]), int(p[3])))
    return spark.createDataFrame(rows, schema)


def load_movies(spark):
    schema = StructType([
        StructField("item", IntegerType()),
        StructField("title", StringType()),
        StructField("genres", StringType()),
    ])
    rdd = spark.sparkContext.textFile(HDFS_BASE + "/movies.dat")
    rows = rdd.map(lambda line: line.split("::")) \
        .map(lambda p: (int(p[0]), p[1], p[2]))
    return spark.createDataFrame(rows, schema)


def load_users(spark):
    schema = StructType([
        StructField("user", IntegerType()),
        StructField("gender", StringType()),
        StructField("age", IntegerType()),
        StructField("occupation", IntegerType()),
        StructField("zip", StringType()),
    ])
    rdd = spark.sparkContext.textFile(HDFS_BASE + "/users.dat")
    rows = rdd.map(lambda line: line.split("::")) \
        .map(lambda p: (int(p[0]), p[1], int(p[2]), int(p[3]), p[4]))
    return spark.createDataFrame(rows, schema)
