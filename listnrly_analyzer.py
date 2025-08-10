import pandas as pd
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from collections import Counter
import re
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
from nltk.corpus import stopwords
import ssl

# --- SSL Certificate Workaround ---
try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context

# Download VADER lexicon and stopwords if not already downloaded
try:
    nltk.data.find('sentiment/vader_lexicon.zip')
except LookupError:
    nltk.download('vader_lexicon')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

# Initialize VADER sentiment analyzer
analyzer = SentimentIntensityAnalyzer()
stop_words = set(stopwords.words('english'))

def cluster_keywords(keywords, n_clusters=5):
    """
    Clusters keywords based on semantic similarity.

    Args:
        keywords (list): A list of keywords to cluster.
        n_clusters (int): The number of clusters to create.

    Returns:
        dict: A dictionary where keys are cluster labels and values are lists of keywords.
    """
    if not keywords:
        return {}
    model = SentenceTransformer('all-MiniLM-L6-v2', trust_remote_code=True)
    embeddings = model.encode(keywords)
    if len(keywords) < n_clusters:
        n_clusters = len(keywords)
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10) # Added n_init to suppress warning
    kmeans.fit(embeddings)
    labels = kmeans.labels_

    clusters = {}
    for i, label in enumerate(labels):
        clusters.setdefault(f"Theme {label + 1}", []).append(keywords[i])
    return clusters

def analyze_reviews(csv_filepath):
    """
    Analyzes customer reviews from a CSV file.

    Args:
        csv_filepath (str): The path to the CSV file.

    Returns:
        dict: A dictionary containing the analysis results.
    """
    try:
        df = pd.read_csv(csv_filepath)
    except FileNotFoundError:
        return {"error": f"File not found at {csv_filepath}"}
    except Exception as e:
        return {"error": f"Error reading CSV file: {e}"}

    # Ensure required columns exist
    if 'Body' not in df.columns or 'Rating' not in df.columns:
        return {"error": "CSV must contain 'Body' and 'Rating' columns."}

    # --- Sentiment Analysis ---
    def get_vader_sentiment(text):
        if pd.isna(text):
            return "neutral"
        scores = analyzer.polarity_scores(str(text))
        if scores['compound'] >= 0.05:
            return "positive"
        elif scores['compound'] <= -0.05:
            return "negative"
        else:
            return "neutral"

    df['vader_sentiment'] = df['Body'].apply(get_vader_sentiment)

    # --- Star Rating Distribution ---
    rating_distribution = df['Rating'].value_counts().sort_index().to_dict()

    # --- Sentiment Distribution ---
    sentiment_distribution = df['vader_sentiment'].value_counts().to_dict()

    # --- Keyword Extraction ---
    all_words = ' '.join(df['Body'].dropna()).lower()
    words = re.findall(r'\b\w+\b', all_words)
    filtered_words = [word for word in words if word not in stop_words and len(word) > 2]
    top_keywords = [word for word, _ in Counter(filtered_words).most_common(50)]

    # --- Keyword Clustering ---
    keyword_clusters = cluster_keywords(top_keywords)

    # --- Keyword Bucket Analysis ---
    KEYWORD_BUCKETS = {
        "Sizing Issues": ["size", "tight", "small", "large", "fit"],
        "Absorbency/Leakage": ["leak", "absorb", "flow", "period", "heavy"],
        "Comfort & Feel": ["comfortable", "soft", "use", "wear"],
        "Price Concerns": ["cost", "expensive", "money", "value"],
        "Quality Issues": ["quality", "tear", "damage", "stitching"],
    }

    bucket_analysis = {bucket: {"reviews": [], "negative_count": 0} for bucket in KEYWORD_BUCKETS}

    for index, row in df.iterrows():
        review_text = str(row['Body']).lower()
        sentiment = row['vader_sentiment']
        for bucket, keywords in KEYWORD_BUCKETS.items():
            if any(keyword in review_text for keyword in keywords):
                bucket_analysis[bucket]["reviews"].append(row)
                if sentiment == 'negative':
                    bucket_analysis[bucket]["negative_count"] += 1

    # --- Qualitative Summary ---
    summary = generate_qualitative_summary(sentiment_distribution, rating_distribution)

    analysis_results = {
        "rating_distribution": rating_distribution,
        "sentiment_distribution": sentiment_distribution,
        "bucket_analysis": bucket_analysis,
        "keyword_clusters": keyword_clusters,
        "qualitative_summary": summary
    }

    return analysis_results

def generate_qualitative_summary(sentiment_dist, rating_dist):
    """Generates a qualitative summary of the reviews."""
    summary_parts = []

    # Overall sentiment
    total_reviews = sum(sentiment_dist.values())
    if total_reviews > 0:
        positive_pct = (sentiment_dist.get("positive", 0) / total_reviews) * 100
        negative_pct = (sentiment_dist.get("negative", 0) / total_reviews) * 100
        neutral_pct = (sentiment_dist.get("neutral", 0) / total_reviews) * 100

        summary_parts.append("Overall, the reviews show a generally {} sentiment.".format("positive" if positive_pct > negative_pct + 10 else "mixed" if abs(positive_pct - negative_pct) <= 10 else "negative"))
        summary_parts.append(f"Specifically, {positive_pct:.1f}% of reviews were positive, {negative_pct:.1f}% were negative, and {neutral_pct:.1f}% were neutral.")
    else:
        summary_parts.append("No reviews were found to analyze.")

    # Rating insights (optional, can be integrated with sentiment)
    if rating_dist:
        avg_rating = sum(r * c for r, c in rating_dist.items()) / sum(rating_dist.values())
        summary_parts.append(f"\nThe average star rating is {avg_rating:.2f}.")

    return "\n".join(summary_parts)

def generate_html_report(analysis_results):
    """Generates an HTML report from the analysis results."""
    html_content = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Listnrly - Review Analysis</title>
    <style>
        body {{ font-family: sans-serif; margin: 2em; }}
        .container {{ max-width: 800px; margin: auto; }}
        .section {{ margin-bottom: 2em; }}
        .summary {{ font-style: italic; }}
        .distribution-table table {{ width: 100%; border-collapse: collapse; }}
        .distribution-table th, .distribution-table td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
        .keyword-bucket, .cluster-bucket {{ border: 1px solid #eee; padding: 1em; margin-bottom: 1em; }}
        .review-card {{ border-left: 3px solid #ccc; padding-left: 1em; margin-top: 0.5em; }}
        .keyword-list {{ list-style-type: none; padding: 0; }}
        .keyword-list li {{ display: inline-block; background-color: #f0f0f0; border-radius: 3px; padding: 5px 10px; margin: 5px; }}
    </style>
</head>
<body>
    <div class="container">
        <h1>Listnrly Review Analysis Report</h1>

        <div class="section">
            <h2>Overall Summary</h2>
            <p class="summary">{qualitative_summary}</p>
        </div>

        <div class="section">
            <h2>Sentiment Distribution</h2>
            {sentiment_distribution_rows}
        </div>

        <div class="section">
            <h2>Star Rating Distribution</h2>
            {rating_distribution_rows}
        </div>

        <div class="section">
            <h2>Keyword Themes (Auto-Generated)</h2>
            {cluster_analysis_html}
        </div>

        <div class="section">
            <h2>Keyword Bucket Analysis</h2>
            {bucket_analysis_html}
        </div>
    </div>
</body>
</html>
"""

    # --- Build Sentiment Distribution Table ---
    total_sentiments = sum(analysis_results.get("sentiment_distribution", {}).values())
    sentiment_rows = '<div class="distribution-table"><table><thead><tr><th>Sentiment</th><th>Count</th><th>Percentage</th></tr></thead><tbody>'
    for sentiment, count in analysis_results.get("sentiment_distribution", {}).items():
        pct = (count / total_sentiments * 100) if total_sentiments else 0
        sentiment_rows += f"""
            <tr>
                <td>{sentiment.capitalize()}</td>
                <td>{count}</td>
                <td>{pct:.1f}%</td>
            </tr>"""
    sentiment_rows += "</tbody></table></div>"

    # --- Build Rating Distribution Table ---
    total_ratings = sum(analysis_results.get("rating_distribution", {}).values())
    rating_rows = '<div class="distribution-table"><table><thead><tr><th>Rating</th><th>Count</th><th>Percentage</th></tr></thead><tbody>'
    for rating, count in analysis_results.get("rating_distribution", {}).items():
        pct = (count / total_ratings * 100) if total_ratings else 0
        rating_rows += f"""
            <tr>
                <td>{rating} Stars</td>
                <td>{count}</td>
                <td>{pct:.1f}%</td>
            </tr>"""
    rating_rows += "</tbody></table></div>"

    # --- Build Keyword Cluster Analysis HTML ---
    cluster_analysis_html = ""
    for cluster, keywords in analysis_results.get("keyword_clusters", {}).items():
        cluster_analysis_html += f'<div class="cluster-bucket"><h3>{cluster}</h3>'
        cluster_analysis_html += '<ul class="keyword-list">'
        for keyword in keywords:
            cluster_analysis_html += f'<li>{keyword}</li>'
        cluster_analysis_html += '</ul></div>'


    # --- Build Keyword Bucket Analysis HTML ---
    bucket_analysis_html = ""
    for bucket, data in analysis_results.get("bucket_analysis", {}).items():
        review_count = len(data["reviews"])
        if review_count > 0:
            negative_pct = (data["negative_count"] / review_count) * 100 if review_count > 0 else 0
            bucket_analysis_html += f'<div class="keyword-bucket"><h3>{bucket}</h3>'
            bucket_analysis_html += f"<p>{review_count} reviews mention this topic.</p>"
            bucket_analysis_html += f"<p>{negative_pct:.1f}% of these reviews are negative.</p>"
            
            # Show 1-2 real review examples
            if data["reviews"]:
                bucket_analysis_html += "<h4>Example Reviews:</h4>"
                for review in data["reviews"][:2]:
                    review_text = review["Body"]
                    rating = review["Rating"]
                    bucket_analysis_html += f'<div class="review-card"><p>"{review_text}"</p><p><b>Rating: {rating} stars</b></p></div>'
            bucket_analysis_html += "</div>"


    # --- Format Qualitative Summary ---
    formatted_summary = analysis_results.get("qualitative_summary", "").replace("\n", "<br>")

    # --- Fill in the template ---
    return html_content.format(
        qualitative_summary=formatted_summary,
        sentiment_distribution_rows=sentiment_rows,
        rating_distribution_rows=rating_rows,
        cluster_analysis_html=cluster_analysis_html,
        bucket_analysis_html=bucket_analysis_html
    )

if __name__ == "__main__":
    csv_file = '/Users/joshiljain/Desktop/listnrly/B0B6C4JK5B - Sirona Disposable Period Panties for Women _ L – X 2025-05-01.csv'
    analysis_results = analyze_reviews(csv_file)

    if "error" in analysis_results:
        print(f"Error: {analysis_results['error']}")
    else:
            html_report = generate_html_report(analysis_results)
            output_filename = "review_analysis_report.html"
            with open(output_filename, "w", encoding="utf-8") as f:
                f.write(html_report)
            print(f"Analysis complete. HTML report generated: {output_filename}")