import pandas as pd

# Load dataset
data = pd.read_csv("Mall_Customers.csv")

# Show first 5 rows
print(data.head())

# Check dataset shape (rows, columns)
print("Shape of dataset:", data.shape)

# Show column names
print("Column names:", data.columns)

# Check data types
print("Data types:\n", data.dtypes)

# Check missing values
print("Missing values:\n", data.isnull().sum())

# Select only useful features for clustering
X = data[['Annual Income (k$)', 'Spending Score (1-100)']]

print(X.head())

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print(X_scaled[:5])

# Import KMeans algorithm for clustering
from sklearn.cluster import KMeans

# Import matplotlib to draw graph
import matplotlib.pyplot as plt

# Create empty list to store WCSS values
# WCSS = Within Cluster Sum of Squares (error inside clusters)
wcss = []

# Try different cluster counts from 1 to 10
for i in range(1, 11):
    
    # Create KMeans model with i clusters
    kmeans = KMeans(n_clusters=i, random_state=42)
    
    # Train the model using scaled data
    kmeans.fit(X_scaled)
    
    # Store the error (inertia_) value in list
    # inertia_ = total distance between points and their cluster center
    wcss.append(kmeans.inertia_)

# Plot the Elbow graph
plt.plot(range(1, 11), wcss)

# Graph title
plt.title('Elbow Method')

# X-axis = number of clusters
plt.xlabel('Number of Clusters')

# Y-axis = error value (WCSS)
plt.ylabel('WCSS')

# Display the graph
plt.show()

# Choose best K value from graph (mostly 5)
kmeans = KMeans(n_clusters=5, random_state=42)

# Train model and assign cluster labels to each customer
y_kmeans = kmeans.fit_predict(X_scaled)

# Print first 10 cluster results
print(y_kmeans[:10])

import matplotlib.pyplot as plt

# Scatter plot for clusters
plt.scatter(X_scaled[y_kmeans == 0, 0], X_scaled[y_kmeans == 0, 1], label='Cluster 1')
plt.scatter(X_scaled[y_kmeans == 1, 0], X_scaled[y_kmeans == 1, 1], label='Cluster 2')
plt.scatter(X_scaled[y_kmeans == 2, 0], X_scaled[y_kmeans == 2, 1], label='Cluster 3')
plt.scatter(X_scaled[y_kmeans == 3, 0], X_scaled[y_kmeans == 3, 1], label='Cluster 4')
plt.scatter(X_scaled[y_kmeans == 4, 0], X_scaled[y_kmeans == 4, 1], label='Cluster 5')

# Plot cluster centroids (center points)
plt.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1], 
            s=200, c='black', label='Centroids')

# Graph labels
plt.title("Customer Clusters")
plt.xlabel("Annual Income (scaled)")
plt.ylabel("Spending Score (scaled)")
plt.legend()
plt.show()

# Add cluster result to original dataset
data['Cluster'] = y_kmeans

# Show first 10 rows
print(data.head(10))

# Check average values for each cluster
print(data.groupby('Cluster').mean(numeric_only=True))