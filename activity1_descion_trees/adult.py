# Necessary Import Statements
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier

# Part 1: Decision Trees with Categorical Attributes

# Return a pandas dataframe with data set to be mined.
# data_file will be populated with a string 
# corresponding to a path to the adult.csv file.
def read_csv_1(data_file):
    df = pd.read_csv(data_file) # Reading data from csv
    df = df.drop(columns=['fnlwgt']) #dropping the 'fnlwgt' column as it is not needed. 
    return df

# Return the number of rows in the pandas dataframe df.
def num_rows(df):
    return df.shape[0] #returning rows in dataframe

# Return a list with the column names in the pandas dataframe df.
def column_names(df):
	return list(df.columns) # returning column names as list

# Return the number of missing values in the pandas dataframe df.
def missing_values(df):
    missing_values = df.isnull().sum() # Summing the rows of missing values
    return missing_values.sum() # Summing all the values in each row
    

# Return a list with the columns names containing at least one missing value in the pandas dataframe df.
def columns_with_missing_values(df):
    columns_with_missing_values = df.columns[df.isna().any()] # Getting Columns with any missing values
    return list(columns_with_missing_values) # Returning extracted columns as a list.

# Return the percentage of instances corresponding to persons whose education level is 
# Bachelors or Masters (by rounding to the first decimal digit)
# in the pandas dataframe df containing the data set in the adult.csv file.
# For example, if the percentage is 21.547%, then the function should return 21.6.
def bachelors_masters_percentage(df):
    total_rows = num_rows(df)
    education = df["education"] # Extracting "education" attribute from data frame
    
    count = 0 # Counter to store counts for bachelors and Master's
    for edu in education:
        if edu in ["Bachelors", "Masters"]: # Validating education status for Bachelors and Masters
            count+=1 # Incrementing count
            
    percentage = (count / total_rows) * 100 # Calculating percentage
    return round(percentage, 1) # Rounding and returning calculated percentage

# Return a pandas dataframe (new copy) obtained from the pandas dataframe df 
# by removing all instances with at least one missing value.
def data_frame_without_missing_values(df):
	return df.dropna().reset_index(drop=True) # Dropping rows with missing values and resetting index values

# Return a pandas dataframe (new copy) from the pandas dataframe df 
# by converting the df categorical attributes to numeric using one-hot encoding.
# The function's output should not contain the target attribute.
# Implementation of one hot encoding studied from: https://www.geeksforgeeks.org/ml-one-hot-encoding/
def one_hot_encoding(df):
    df = df.drop(columns=["class"])  # Dropping the target column before encoding
    df_encoded = pd.get_dummies(df)  # Applying one-hot encoding to the data frame
    return df_encoded

# Return a pandas series (new copy), from the pandas dataframe df, 
# containing only one column with the labels of the df instances
# converted to numeric using label encoding. 
# Implementation of label encoding studied from: https://www.geeksforgeeks.org/ml-label-encoding-of-datasets-in-python/
def label_encoding(df):
    le = LabelEncoder() # Creating a label encoder 
    encoded_labels = le.fit_transform(df["class"]) # Applying label encoding to "class" attribute
    return pd.Series(encoded_labels, index=df.index) # returning panda series

# Given a training set X_train containing the input attribute values 
# and labels y_train for the training instances,
# build a decision tree and use it to predict labels for X_train. 
# Return a pandas series with the predicted values. 
def dt_predict(X_train,y_train):
    model = DecisionTreeClassifier(random_state=42)  # Creating decision tree classifier
    model.fit(X_train, y_train)  # Training the Decision Tree Classifier model
    y_pred = model.predict(X_train)  # Predicting labels using the training data
    return pd.Series(y_pred, index=X_train.index)  # Return as a pandas series

# Given a pandas series y_pred with the predicted labels and a pandas series y_true with the true labels,
# compute the error rate of the classifier that produced y_pred.  
def dt_error_rate(y_pred, y_true):
    incorrect_predictions = (y_pred != y_true).sum()  # Counting misclassified instances
    total_predictions = len(y_true)  # Total number of instances
    error_rate = incorrect_predictions / total_predictions  # Computing error rate
    return round(error_rate, 4)  # Rounding error rate to 4 decimal places
