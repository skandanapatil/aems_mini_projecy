import numpy as np
import pandas as pd

def churn_pca_pipeline(df):

    # =========================
    # 1. Data Preprocessing
    # =========================
    
    if 'customerID' in df.columns:
        df = df.drop('customerID', axis=1)

    if 'TotalCharges' in df.columns:
        df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')

    df = df.fillna(df.mean(numeric_only=True))

    for col in df.select_dtypes(include=['object']).columns:
        df[col] = df[col].astype('category').cat.codes

    # =========================
    # 2. Convert to Matrix
    # =========================
    X = df.values

    # =========================
    # 3. Mean Centering
    # =========================
    mean = np.mean(X, axis=0)
    X_centered = X - mean

    # =========================
    # 4. Standardization
    # =========================
    std = np.std(X_centered, axis=0)
    X_centered = X_centered / std

    # =========================
    # 5. Covariance Matrix
    # =========================
    cov_matrix = np.cov(X_centered, rowvar=False)

    # =========================
    # 6. Correlation Matrix
    # =========================
    corr_matrix = cov_matrix / np.outer(
        np.sqrt(np.diag(cov_matrix)),
        np.sqrt(np.diag(cov_matrix))
    )

    # =========================
    # 7. Eigen Decomposition
    # =========================
    eigenvalues, eigenvectors = np.linalg.eig(cov_matrix)

    # =========================
    # 8. Sort Eigenvalues/Vectors
    # =========================
    idx = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]

    # =========================
    # 9. Explained Variance
    # =========================
    explained_variance = eigenvalues / np.sum(eigenvalues)
    cumulative_variance = np.cumsum(explained_variance)

    # =========================
    # 10. Select k (95%)
    # =========================
    k = np.argmax(cumulative_variance >= 0.95) + 1

    # =========================
    # 11. PCA Projection
    # =========================
    W = eigenvectors[:, :k]
    X_pca = np.dot(X_centered, W)

    # =========================
    # 12. Print Results
    # =========================
    print("===== PCA RESULTS =====")
    print("Original Shape:", X.shape)
    print("Reduced Shape:", X_pca.shape)
    print("Number of Components (k):", k)

    print("\nEigenvalues:\n", eigenvalues[:10])  # first 10 only
    print("\nExplained Variance:\n", explained_variance[:10])
    print("\nCumulative Variance:\n", cumulative_variance[:10])

    print("\nCovariance Matrix Shape:", cov_matrix.shape)
    print("Correlation Matrix Shape:", corr_matrix.shape)

    print("\nSample PCA Data (first 5 rows):\n", X_pca[:5])