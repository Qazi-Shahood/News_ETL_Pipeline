# Databricks notebook source
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, udf, to_date
from pyspark.sql.types import StringType, IntegerType, DoubleType
from newsapi.newsapi_client import NewsApiClient
from newspaper import Article, Config
from nltk.corpus import stopwords
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from datetime import date, timedelta
import nltk
from pyspark.sql.types import StructType, StructField, StringType, DateType, IntegerType, DoubleType

# Initialize Spark session
spark = SparkSession.builder.appName("NewsSentimentETL").getOrCreate()

# Download NLTK resources
nltk.download("punkt")
nltk.download("stopwords")
nltk.download("vader_lexicon")

def extract_transform_function():
    today = date.today()
    yesterday = today - timedelta(days=1)

    # Initialize NewsAPI
    newsapi = NewsApiClient(api_key='ff4373852c2343a98303951439854f8c')

    # Fetch articles
    top_headlines = newsapi.get_top_headlines(
        category='entertainment',
        language='en',
        page_size=90,
        page=1
    )
    articles = top_headlines.get('articles', [])

    schema = StructType([
        StructField("source", StringType(), True),
        StructField("title", StringType(), True),
        StructField("date_posted", DateType(), True), 
        StructField("author", StringType(), True),
        StructField("url", StringType(), True),
        StructField("content", StringType(), True),
        StructField("word_count", IntegerType(), True),
        StructField("sentiment", StringType(), True),
        StructField("compound_score", DoubleType(), True)
    ])
    # Create Spark DataFrame from articles list
    df = spark.createDataFrame(articles)

    # Extract nested 'source.name' into 'source' column
    df = df.withColumn("source", col("source.name"))

    # Convert publishedAt to timestamp and extract date
    df = df.withColumn("publishedAt", col("publishedAt").cast("timestamp"))
    df = df.withColumn("date_posted", to_date(col("publishedAt")))
    df = df.filter(col("date_posted") == str(yesterday))

    # UDF to extract article content
    def fetch_content(url):
        user_agent = "Mozilla/5.0 ..."
        config = Config()
        config.browser_user_agent = user_agent
        article = Article(url, config=config)
        try:
            article.download()
            article.parse()
            return article.text.replace("\n", " ")
        except:
            return None

    fetch_content_udf = udf(fetch_content, StringType())
    df = df.withColumn("content", fetch_content_udf(col("url")))
    df = df.filter(col("content").isNotNull())

    # Word count excluding stopwords
    stop_words = set(stopwords.words("english"))

    def count_words(text):
        from nltk.tokenize import word_tokenize
        try:
            tokens = word_tokenize(text)
            filtered = [word for word in tokens if word.lower() not in stop_words]
            return len(filtered)
        except:
            return 0

    word_count_udf = udf(count_words, IntegerType())
    df = df.withColumn("word_count", word_count_udf(col("content")))

    # Sentiment analysis
    sid = SentimentIntensityAnalyzer()

    def get_sentiment(text):
        try:
            score = sid.polarity_scores(text)["compound"]
            if score >= 0.05:
                return "Positive"
            elif score <= -0.05:
                return "Negative"
            else:
                return "Neutral"
        except:
            return "Neutral"

    def get_score(text):
        try:
            return float(sid.polarity_scores(text)["compound"])
        except:
            return 0.0

    sentiment_udf = udf(get_sentiment, StringType())
    score_udf = udf(get_score, DoubleType())

    df = df.withColumn("sentiment", sentiment_udf(col("content")))
    df = df.withColumn("compound_score", score_udf(col("content")))

    return df

# Run function
dataframe = extract_transform_function()
dataframe = dataframe.na.drop(how = 'any', subset = ['author'])
dataframe.show(5)
dataframe.write.mode("append").option("mergeSchema", "true").saveAsTable("the_news.news_table")


# COMMAND ----------

# MAGIC  %sql
# MAGIC CREATE DATABASE IF NOT EXISTS the_news;
# MAGIC CREATE TABLE IF NOT EXISTS the_news.news_table (
# MAGIC source STRING,
# MAGIC title STRING,
# MAGIC date_posted DATE,
# MAGIC author STRING,
# MAGIC url STRING,
# MAGIC content STRING,
# MAGIC word_count INT,
# MAGIC sentiment STRING,
# MAGIC compound_score DOUBLE
# MAGIC )