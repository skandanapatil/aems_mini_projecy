import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

def generate_all_plots(df):
    print("Generating all visualization plots...\n")

    # Ensure TotalCharges is numeric
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df = df.dropna(subset=['TotalCharges'])

    # -------------------------
    # 1 Histogram
    # -------------------------
    sns.histplot(data=df, x='tenure', hue='Churn', kde=True, bins=36, multiple='stack')
    plt.title("Histogram - Distribution of Tenure by Churn")
    plt.show()

    # -------------------------
    # 2 Boxplot
    # -------------------------
    ax2 = plt.subplot(5, 3, 2)
    box_data = [df[df['Churn']=='No']['tenure'], df[df['Churn']=='Yes']['tenure']]
    ax2.boxplot(box_data, labels=['No Churn', 'Churn'])
    ax2.set_title('Boxplot: Tenure by Churn Status', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Tenure (months)')
    plt.show()


    # -------------------------
    # 3 Bar Graph
    # -------------------------

    plt.figure(figsize=(10,6))
    sns.countplot(data=df, x='InternetService', hue='Churn', palette='Set2')

    plt.title("Bar Chart: Internet Service Distribution")
    plt.xlabel("Internet Service")
    plt.ylabel("Number of Customers")
    plt.xticks(rotation=0)
    plt.show()

    # -------------------------
    # 4 Scatter Plot
    # -------------------------

    plt.figure(figsize=(8,6))
    sns.scatterplot(data=df, x='MonthlyCharges', y='TotalCharges', hue='Churn')
    plt.title("Scatter Plot: Monthly Charges vs Total Charges")
    plt.xlabel("Monthly Charges")
    plt.ylabel("Total Charges")
    plt.show()


    # -------------------------
    # 5 Line Plot
    # -------------------------
    plt.figure(figsize=(8,6))
    df.groupby('tenure')['MonthlyCharges'].mean().plot()
    plt.title("Line Plot: Tenure vs Avg Monthly Charges")
    plt.xlabel("Tenure (months)")
    plt.ylabel("Average Monthly Charges")
    plt.grid(True)
    plt.show()


    # -------------------------
    # 6 Grouped & 7 Stacked Bar Chart
    # -------------------------

    plt.figure(figsize=(10,6))
    pd.crosstab(df['Contract'], df['Churn']).plot(kind='bar', figsize=(10,6), color=['steelblue','salmon'])
    plt.title("Grouped Bar Chart: Contract vs Churn")
    plt.xlabel("Contract Type")
    plt.ylabel("Number of Customers")
    plt.xticks(rotation=0)
    plt.legend(title="Churn")
    plt.show()


    # -------------------------
    # 8 Correlation Heatmap
    # -------------------------
    plt.figure(figsize=(12,8))
    sns.heatmap(df.select_dtypes(include='number').corr(), cmap='coolwarm', annot=True,fmt=".2f")
    plt.title("Correlation Heatmap")
    plt.show()

    # -------------------------
    # 9 Covariance Heatmap
    # -------------------------
    plt.figure(figsize=(12,8))
    sns.heatmap(df.select_dtypes(include='number').cov(), cmap='viridis', annot=True, fmt=".2f")
    plt.title("Covariance Heatmap")
    plt.show()

    # -------------------------
    # 10 Scree Plot — Churn Interpretation
    # -------------------------

    num_df = df.select_dtypes(include='number')
    scaled = StandardScaler().fit_transform(num_df)

    pca = PCA()
    pca.fit(scaled)

    plt.figure(figsize=(8,6))
    plt.plot(np.cumsum(pca.explained_variance_ratio_), marker='o')
    plt.title("Scree Plot (Cumulative Explained Variance)")
    plt.xlabel("Number of Components")
    plt.ylabel("Cumulative Explained Variance")
    plt.grid(True)
    plt.show()


    # -------------------------
    # 10 PCA manually using numpy
    # -------------------------
    pca_2 = PCA(n_components=2)
    pca_2d = pca_2.fit_transform(scaled)

    plt.figure(figsize=(8,6))
    sns.scatterplot(x=pca_2d[:,0], y=pca_2d[:,1], hue=df['Churn'])
    plt.title("2D PCA Projection Plot")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.show()

    print("All plots generated successfully!")