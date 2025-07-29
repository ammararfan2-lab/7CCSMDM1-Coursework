# Necessary Import Statements
import pandas as pd
from collections import Counter
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score
from nltk.stem import PorterStemmer
import requests

# Part 3: Text mining.

# Return a pandas dataframe containing the data set.
# Specify a 'latin-1' encoding when reading the data.
# data_file will be populated with a string 
# corresponding to a path containing the wholesale_customers.csv file.
def read_csv_3(data_file):
    df = pd.read_csv(data_file, encoding='latin-1') # Reading data from csv using 'latin-1' encoding
    return df

# Return a list with the possible sentiments that a tweet might have.
def get_sentiments(df):
    sentiments = df['Sentiment'].unique() # Getting unique sentiments
    return list(sentiments) # Returning unique sentiments as a list

# Return a string containing the second most popular sentiment among the tweets.
def second_most_popular_sentiment(df):
	sentiment_counts = df['Sentiment'].value_counts()  # Getting counts for each sentiment
	return sentiment_counts.index[1]  # Returning the second most frequent sentiment

# Return the date (string as it appears in the data) with the greatest number of extremely positive tweets.
def date_most_popular_tweets(df):
    extremely_positive_tweets = df[df["Sentiment"]=="Extremely Positive"] # Extracting extremely positive tweets from the data frame
    extremely_positive_tweets_date_counts = extremely_positive_tweets["TweetAt"].value_counts() # Getting counts of tweets for each date
    return extremely_positive_tweets_date_counts.index[0] # Returning the date with most number of extremely positive tweets

# Modify the dataframe df by converting all tweets to lower case. 
def lower_case(df):
    df['OriginalTweet'] = df['OriginalTweet'].str.lower() 

# Modify the dataframe df by replacing each characters which is not alphabetic or whitespace with a whitespace.
# The following link has been used for the implementation of this function:
# https://www.geeksforgeeks.org/python-remove-all-characters-except-letters-and-numbers/
def remove_non_alphabetic_chars(df):
    df['OriginalTweet'] = df['OriginalTweet'].str.replace(r'[^a-zA-Z\s]', ' ', regex=True) # Replacing non alphabetic characters 

# Modify the dataframe df with tweets after removing characters which are not alphabetic or whitespaces.
def remove_multiple_consecutive_whitespaces(df):
    df['OriginalTweet'] = df['OriginalTweet'].str.replace(r'\s+', ' ', regex=True) # Replacing multiple consecutive whitespaces with a single space
    df['OriginalTweet'] = df['OriginalTweet'].str.strip() # Stripping any leading or trailing whitespaces introduced after removing consecutive spaces

# Given a dataframe where each tweet is one string with words separated by single whitespaces,
# tokenize every tweet by converting it into a list of words (strings).
def tokenize(df):
    df['OriginalTweet'] = df['OriginalTweet'].str.split() # Splitting text into words by whitespaces

# Given dataframe tdf with the tweets tokenized, return the number of words in all tweets including repetitions.
def count_words_with_repetitions(tdf):
    word_counts = tdf['OriginalTweet'].str.len()  # Getting word counts per tweet
    total_words = word_counts.sum()  # Sum all word counts
    return total_words  # Returning the total word count

# Given dataframe tdf with the tweets tokenized, return the number of distinct words in all tweets.
# Implementation of explode studied from: https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.explode.html
def count_words_without_repetitions(tdf):
    all_words = tdf['OriginalTweet'].explode()  # Flattening the lists using pandas explode
    unique_words = set(all_words) # Converting the list into a set to get unique words
    return len(unique_words) # Returning the number of unique words


# Given dataframe tdf with the tweets tokenized, return a list with the k distinct words that are most frequent in the tweets.
def frequent_words(tdf,k):
    all_words = tdf['OriginalTweet'].explode()  # Flattening the lists using pandas explode
    word_counts = Counter(all_words) # Counting the frequency of each word
    most_common_words = word_counts.most_common(k) # Extracting the k most common words
    top_k_frequent_words = [word for word, _ in most_common_words] # Extracting only the top k frequent words and not their counts
    return top_k_frequent_words # Returning the top k words

# Given dataframe tdf with the tweets tokenized, remove stop words and words with <=2 characters from each tweet.
# The function should download the list of stop words via:
# https://raw.githubusercontent.com/fozziethebeat/S-Space/master/data/english-stop-words-large.txt
def remove_stop_words(tdf):
    url = "https://raw.githubusercontent.com/fozziethebeat/S-Space/master/data/english-stop-words-large.txt"
    response = requests.get(url).text # Downloading the list of stop words from the provided URL
    stop_words = set(response.split()) # Converting the stop words to a set for efficient lookup and removing redundancies
    # Using map() + list comprehension to filter stop words and words with length less then 2
    tdf['OriginalTweet'] = tdf['OriginalTweet'].map(
        lambda tweet: [word for word in tweet if word not in stop_words and len(word) > 2]
    )

# Given dataframe tdf with the tweets tokenized, reduce each word in every tweet to its stem.
# Implementation of PorterStemmer studied from: https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.explode.html
def stemming(tdf):
    stemmer = PorterStemmer() # Initializing PortStemmer
    # Using map() for faster and more efficient processing
    tdf['OriginalTweet'] = tdf['OriginalTweet'].map(
        lambda tweet: [stemmer.stem(word) for word in tweet]
    )

# Given a pandas dataframe df with the original coronavirus_tweets.csv data set,
# build a Multinomial Naive Bayes classifier. 
# Return predicted sentiments (e.g. 'Neutral', 'Positive') for the training set
# as a 1d array (numpy.ndarray). 
def mnb_predict(df):    
    
    # This step is explicitly done to run the mnb_predict function (smoothly without giving error) on tokenized data as well. This line will be ignored if the original data is passed.
    # if isinstance(df['OriginalTweet'].iloc[0], list): # Checking if the 'OriginalTweet' column is tokenized (contains lists) convert it back to strings
    #     df['OriginalTweet'] = df['OriginalTweet'].apply(lambda x: ' '.join(x)) 
    
    # Initializing CountVectorizer with optimal hyperparameters for text preprocessing
    vectorizer = CountVectorizer(
        ngram_range=(1, 1),  # Using only unigrams to avoid overfitting
        max_features=10000,  # Limiting vocabulary features to reduce noise
        min_df=5,  # Ignoring words that appear in fewer than 5 tweets to remove rare terms
        max_df=0.6,  # Ignoring words appearing in more than 60% of tweets to remove common words
        stop_words="english",  # Removing common English stopwords
    )

    # Transforming text data into numerical feature representation
    X_train = vectorizer.fit_transform(df['OriginalTweet'])
    y_train = df['Sentiment']

    # Training a Multinomial Naive Bayes classifier with an optimized alpha parameter
    model = MultinomialNB(alpha=1.5) # Increased smoothing to handle rare words and improve generalization
    model.fit(X_train, y_train)
    
    return model.predict(X_train) # Returning predictions as a 1D array (numpy.ndarray)

# -------------------------------------------------------------------------------------------------------------------------------------------------------------------
# Analysis:
# This implementation utilizes the following documentation to fine-tune the parameters:
# CountVectorizer: https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.CountVectorizer.html
# MultinomialNB: https://scikit-learn.org/stable/modules/generated/sklearn.naive_bayes.MultinomialNB.html

# Initially, achieving high training accuracy was straightforward, with a peak accuracy of 99%. However, the major challenge was overfitting. 
# When evaluated on a test data using train-test split (80% train, 20% split), the model performed poorly, achieving only 45% accuracy. To mitigate overfitting, 
# the parameters were adjusted to optimize generalization. The best achieved test accuracy was 49.6%, with a corresponding training accuracy of 66.9%.
# While the model still overfits, it performs significantly better than an untuned version.
# -------------------------------------------------------------------------------------------------------------------------------------------------------------------

# Given a 1d array (numpy.ndarray) y_pred with predicted labels (e.g. 'Neutral', 'Positive') 
# by a classifier and another 1d array y_true with the true labels, 
# return the classification accuracy rounded in the 3rd decimal digit.
def mnb_accuracy(y_pred,y_true):
	accuracy = accuracy_score(y_true, y_pred) # Calculating accuracy score for predicted and ground truth labels
	return round(accuracy, 3) # Returning accuracy rounded to 3 decimal
