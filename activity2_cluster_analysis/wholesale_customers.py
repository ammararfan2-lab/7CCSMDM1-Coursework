# Necessary Import Statements
import os
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt

# Part 2: Cluster Analysis

# Return a pandas dataframe containing the data set that needs to be extracted from the data_file.
# data_file will be populated with the string 'wholesale_customers.csv'.
def read_csv_2(data_file):
	df= pd.read_csv(data_file) # Reading data from csv
	df= df.drop(columns=['Channel', 'Region']) # Dropping columns 'Channel' and 'Region'
	return df

# Return a pandas dataframe with summary statistics of the data.
# Namely, 'mean', 'std' (standard deviation), 'min', and 'max' for each attribute.
# These strings index the new dataframe columns. 
# Each row should correspond to an attribute in the original data and be indexed with the attribute name.
def summary_statistics(df):
    summary_statistics = df.describe() # Generating summary statistics for data frame
    summary_statistics = summary_statistics.T # Taking the transpose to convert columns to rows
    specific_statistics = summary_statistics[['mean', 'std', 'min', 'max']] # Selecting specific statistics
    return specific_statistics.round(0)  # Rounding values to closest integers

# Given a dataframe df with numeric values, return a dataframe (new copy)
# where each attribute value is subtracted by the mean and then divided by the
# standard deviation for that attribute.
def standardize(df):
	return (df - df.mean()) / df.std() # Subtracting mean and dividing by standard deviation for each value

# Given a dataframe df and a number of clusters k, return a pandas series y
# specifying an assignment of instances to clusters, using kmeans.
# y should contain values in the set {0,1,...,k-1}.
# To see the impact of the random initialization,
# using only one set of initial centroids in the kmeans run.
def kmeans(df, k):
	kmeans_model = KMeans(n_clusters=k, random_state=42, n_init=1)  # Using only one set of initial centroids
	y = kmeans_model.fit_predict(df) # Applying k-means to the data frame
	return pd.Series(y) # Returning predicted clusters as panda series

# Given a dataframe df and a number of clusters k, return a pandas series y
# specifying an assignment of instances to clusters, using kmeans++.
# y should contain values from the set {0,1,...,k-1}.
def kmeans_plus(df, k):
    kmeans_plus_model = KMeans(n_clusters=k, init='k-means++', random_state=42)  # Initializing k-means++ model
    y = kmeans_plus_model.fit_predict(df) # Applying k-means++ to the data frame
    return pd.Series(y) # Returning predicted clusters as panda series

# Given a dataframe df and a number of clusters k, return a pandas series y
# specifying an assignment of instances to clusters, using agglomerative hierarchical clustering.
# y should contain values from the set {0,1,...,k-1}.
def agglomerative(df, k):
    agg_model = AgglomerativeClustering(n_clusters=k) # Initializing agglomerative clustering model
    y = agg_model.fit_predict(df) # Applying agglomerative clustering to the data frame
    return pd.Series(y) # Returning predicted clusters as panda series

# Given a data set X and an assignment to clusters y
# return the Silhouette score of this set of clusters.
def clustering_score(X,y):
    return silhouette_score(X, y) # Returning silhouette score for he data frame and predicted clusters

# Perform the cluster evaluation described in the coursework description.
# Given the dataframe df with the data to be clustered,
# return a pandas dataframe with an entry for each clustering algorithm execution.
# Each entry should contain the: 
# 'Algorithm' name: either 'Kmeans' or 'Agglomerative', 
# 'data' type: either 'Original' or 'Standardized',
# 'k': the number of clusters produced,
# 'Silhouette Score': for evaluating the resulting set of clusters.
def cluster_evaluation(df):
    cluster_results = []
    k_clusters = [3, 5, 10]
    algorithms = ["Kmeans", "Agglomerative", "Kmeans++"]
    data_types = ["Original", "Standardized"]
    
    for k in k_clusters: # Iterating over cluster counts
        for algo in algorithms: # Iterating over algorithms
            for data_type in data_types: # Iterating over data types
                
                # Selecting appropriate transformed data type (standardized or original)
                if(data_type == "Standardized"):
                    transformed_df = standardize(df)
                else:
                    transformed_df = df

                if algo == "Kmeans":
                    best_score = -1

                    # Running KMeans 10 times and keeping the best silhouette score
                    for _ in range(10):
                        labels = kmeans(transformed_df, k)
                        score = clustering_score(transformed_df, labels)
                        if score > best_score:
                            best_score = score

                elif (algo=="Kmeans++"):
                    labels = kmeans_plus(transformed_df, k)
                    best_score = clustering_score(transformed_df, labels)
                else:  # Agglomerative
                    labels = agglomerative(transformed_df, k)
                    best_score = clustering_score(transformed_df, labels)

                # Appending the result for each clustering algorithm
                cluster_results.append({
                    'Algorithm': algo,
                    'Data': data_type,
                    'k': k,
                    'Silhouette Score': round(best_score,4)
                })

    return pd.DataFrame(cluster_results) # Returning cluster_results as a pandas data frame

# Given the performance evaluation dataframe produced by the cluster_evaluation function,
# return the best computed Silhouette score.
def best_clustering_score(rdf):
    return rdf['Silhouette Score'].max() # Returning the maximum (best) silhouette score

# Run the Kmeans algorithm with k=3 by using the standardized data set.
# Generate a scatter plot for each pair of attributes.
# Data points in different clusters should appear with different colors.
def scatter_plots(df):
    
    save_dir="scatter_plots" # Directory to save plots
    os.makedirs(save_dir, exist_ok=True) # Creating a directory if it doesn't exist
    
    standardized_df = standardize(df)  # Standardizing the data frame
    y = kmeans(standardized_df, 3)  # Applying KMeans with k=3

    # Calculating the number of attributes
    attributes = df.columns
    num_attributes = len(attributes)
    plot_count= 0 # Variable to store the number of plots generated

    # Generating scatter plots for all attribute pairs
    for i in range(num_attributes):
        for j in range(i + 1, num_attributes):
            plt.figure(figsize=(6, 4))
            plt.scatter(standardized_df.iloc[:, i], 
                        standardized_df.iloc[:, j], 
                        c=y, edgecolor='k', cmap="plasma") # Plotting with cluster colors
            
            plt.xlabel(attributes[i]) # Assigning X_label to scatter plot
            plt.ylabel(attributes[j]) # Assigning Y_label to scatter plot
            plt.title(f"Scatter Plot: {attributes[i]} vs {attributes[j]}") # Assigning Title to scatter plots
            
            # Saving the plot as PNG instead of showing it
            filename = os.path.join(save_dir, f"{attributes[i]}_vs_{attributes[j]}.png")
            plt.savefig(filename, dpi=300, bbox_inches='tight')
            plt.close()  # Closing the figure to free memory
            plot_count+=1
    
    # Print statement to show successful generation of scatter plots
    print(f"\n\nA total of {plot_count} scatter plots have been generated and stored in the directory: {save_dir}")

