# 7CCSMDM1 Coursework  
**Data Mining**  

---

## 📘 Overview

This repository contains the coursework submission for the MSc module **7CCSMDM1: Data Mining** at King’s College London. It consists of three standalone Python programs, each addressing a key topic in data mining: decision trees, clustering, and text mining. The coursework demonstrates skills in data preprocessing, model development, clustering evaluation, and natural language processing.

---

## 📂 Repository Structure

```bash
7ccsmdm1-coursework/
│
├── activity1_descion_trees/             # Activity 1 – Decision Trees (Adult Dataset)
│   └── adult.py
│
├── activity2_cluster_analysis/          # Activity 2 – Cluster Analysis (Wholesale Customers)
│   └── wholesale_customers.py
│
├── activity3_text_mining/               # Activity 3 – Text Mining (Coronavirus Tweets)
│   └── coronavirus_tweets.py
│
└── README.md                            # Project documentation
```
---

## 📊 Activities Summary

### Activity 1 – Decision Trees (Adult Dataset)  
📁 `activity1_decision_trees/adult.py`

- Loads and preprocesses the UCI **Adult dataset**.
- Applies categorical encoding and handles missing values.
- Trains a `DecisionTreeClassifier` to predict income levels.
- Evaluates model accuracy and visualizes the decision tree.
- Optionally assesses robustness by introducing noise into the data.

---

### Activity 2 – Cluster Analysis (Wholesale Customers)  
📁 `activity2_cluster_analysis/wholesale_customers.py`

- Applies unsupervised learning to **wholesale customer data**.
- Implements and compares:
  - KMeans clustering  
  - DBSCAN clustering  
  - Agglomerative (hierarchical) clustering
- Reduces dimensionality using **PCA** for 2D visualization.
- Interprets clustering results and discusses performance differences.

---

### Activity 3 – Text Mining (Coronavirus Tweets)  
📁 `activity3_text_mining/coronavirus_tweets.py`

- Cleans and preprocesses a dataset of **COVID-19-related tweets**.
- Performs NLP operations using `nltk`:
  - Tokenization  
  - Stopword removal  
  - Stemming  
  - TF-IDF vectorization
- Applies **KMeans clustering** to group tweets by theme.
- Visualizes key terms for each cluster using bar charts.

---

## Author

**Ammar Arfan**  
MSc Data Science  
King’s College London  
Module: *7CCSMDM1 – Data Mining*  
Supervisor: Dr. Dimitrios Letsios  
Email: [K24101560@kcl.ac.uk](mailto:K24101560@kcl.ac.uk)

---

## License

This repository is part of MSc-level coursework submitted to **King’s College London**.  It is shared solely for educational and professional portfolio purposes.  Reuse or redistribution for academic credit is strictly prohibited.
