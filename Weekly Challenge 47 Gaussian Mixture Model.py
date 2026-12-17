import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

# Week 47: Probabilistic Soft Clustering - Gaussian Mixture Model (EM) from Scratch
# Author: Ing. Arturo Javier Borbon Rojas

print("🔵 Initializing Gaussian Mixture Model (Expectation-Maximization Engine)...")
print("-" * 65)

class GaussianMixtureModel:
    def __init__(self, n_components=3, max_iter=100, tol=1e-4):
        self.K = n_components
        self.max_iter = max_iter
        self.tol = tol
        self.weights = None      # Mixing coefficients (pi_k)
        self.means = None        # Cluster centroids (mu_k)
        self.covariances = None  # Full covariance matrices (Sigma_k)
        self.log_likelihoods = []

    def _multivariate_normal_pdf(self, X, mean, cov):
        """Computes the Multivariate Gaussian PDF using pure NumPy."""
        d = X.shape[1]
        cov_reg = cov + np.eye(d) * 1e-6 # Regularization for numerical stability
        det = np.linalg.det(cov_reg)
        inv = np.linalg.inv(cov_reg)
        
        diff = X - mean
        exponent = -0.5 * np.sum(np.dot(diff, inv) * diff, axis=1)
        norm_const = 1.0 / np.sqrt(((2 * np.pi) ** d) * det)
        return norm_const * np.exp(exponent)

    def fit(self, X):
        n_samples, n_features = X.shape
        np.random.seed(42)
        
        # 1. Initialize parameters
        random_idx = np.random.choice(n_samples, self.K, replace=False)
        self.means = X[random_idx]
        self.covariances = np.array([np.cov(X.T) for _ in range(self.K)])
        self.weights = np.full(self.K, 1.0 / self.K)
        
        print(f"⚙️ Running Expectation-Maximization (EM) for {self.K} Gaussian components:")
        
        for iteration in range(self.max_iter):
            # --- E-STEP: Compute Responsibilities (Soft Probabilities) ---
            weighted_pdfs = np.zeros((n_samples, self.K))
            for k in range(self.K):
                weighted_pdfs[:, k] = self.weights[k] * self._multivariate_normal_pdf(
                    X, self.means[k], self.covariances[k]
                )
            
            total_prob = np.sum(weighted_pdfs, axis=1, keepdims=True)
            responsibilities = weighted_pdfs / (total_prob + 1e-12)
            
            # Compute Log-Likelihood to monitor convergence
            log_likelihood = np.sum(np.log(total_prob + 1e-12))
            self.log_likelihoods.append(log_likelihood)
            
            # --- M-STEP: Maximize Parameters given Responsibilities ---
            N_k = np.sum(responsibilities, axis=0)
            
            for k in range(self.K):
                # Update mixing weight
                self.weights[k] = N_k[k] / n_samples
                # Update mean
                self.means[k] = np.sum(responsibilities[:, k:k+1] * X, axis=0) / N_k[k]
                # Update full covariance matrix
                diff = X - self.means[k]
                self.covariances[k] = np.dot((responsibilities[:, k:k+1] * diff).T, diff) / N_k[k]
                
            if (iteration + 1) % 10 == 0 or iteration == 0:
                print(f"   ➔ Iter {iteration+1:03d} | Log-Likelihood: {log_likelihood:.4f}")
                
            # Check for convergence
            if iteration > 0 and abs(self.log_likelihoods[-1] - self.log_likelihoods[-2]) < self.tol:
                print(f"   ✅ Converged at Iteration {iteration+1} | Final Log-Likelihood: {log_likelihood:.4f}")
                break

    def predict_proba(self, X):
        """Returns the soft probability distribution over all K clusters for each sample."""
        n_samples = X.shape[0]
        weighted_pdfs = np.zeros((n_samples, self.K))
        for k in range(self.K):
            weighted_pdfs[:, k] = self.weights[k] * self._multivariate_normal_pdf(
                X, self.means[k], self.covariances[k]
            )
        return weighted_pdfs / (np.sum(weighted_pdfs, axis=1, keepdims=True) + 1e-12)

def plot_confidence_ellipse(mean, cov, ax, color, n_std=2.0, alpha=0.2):
    """Draws a rotated confidence ellipse using eigenvalues/eigenvectors of the covariance matrix."""
    vals, vecs = np.linalg.eigh(cov)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]
    theta = np.degrees(np.arctan2(*vecs[:, 0][::-1]))
    width, height = 2 * n_std * np.sqrt(np.maximum(vals, 1e-10))
    
    ellipse = Ellipse(xy=mean, width=width, height=height, angle=theta,
                      facecolor=color, edgecolor=color, alpha=alpha, linewidth=2)
    ax.add_patch(ellipse)

# --- Synthetic Educational Dataset (Elliptical & Overlapping Profiles) ---
# Features: [Total Absences, Socio-emotional Stress Level (1-10)]
np.random.seed(42)

# Cluster 1: Low absences, low stress (Retained)
c1 = np.random.multivariate_normal([3.0, 2.5], [[1.5, 0.4], [0.4, 0.8]], size=70)
# Cluster 2: Diagonal correlation (Moderate absences + rising stress)
c2 = np.random.multivariate_normal([9.5, 5.5], [[4.5, 2.2], [2.2, 1.8]], size=70)
# Cluster 3: High absences, critical stress (Dropout Risk)
c3 = np.random.multivariate_normal([16.0, 8.2], [[2.8, -0.6], [-0.6, 0.9]], size=60)

X_data = np.vstack([c1, c2, c3])

# Fit Custom GMM
gmm = GaussianMixtureModel(n_components=3, max_iter=100)
gmm.fit(X_data)

# Inspect Soft Clustering on a Borderline Student
borderline_student = np.array([[11.5, 6.8]])
probs = gmm.predict_proba(borderline_student)[0]

print("-" * 65)
print("🔍 SOFT CLUSTERING EXAMPLE (Borderline Student [Absences: 11.5, Stress: 6.8]):")
for k, p in enumerate(probs):
    print(f"   ➔ Probability of belonging to Cluster {k+1}: {p * 100:5.2f}%")

# --- Dual-Panel Visualization ---
print("🎨 Generating Confidence Ellipses & EM Convergence Graphs...")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

# Panel 1: Soft Clustering + Confidence Ellipses
colors = ['#2ca02c', '#ff7f0e', '#d62728']
responsibilities = gmm.predict_proba(X_data)
hard_labels = np.argmax(responsibilities, axis=1)

for k in range(gmm.K):
    mask = (hard_labels == k)
    ax1.scatter(X_data[mask, 0], X_data[mask, 1], c=colors[k], s=45, alpha=0.75,
                edgecolor='k', linewidth=0.5, label=f"Gaussian Component {k+1}")
    # Draw 1-sigma and 2-sigma ellipses
    plot_confidence_ellipse(gmm.means[k], gmm.covariances[k], ax1, colors[k], n_std=1.0, alpha=0.25)
    plot_confidence_ellipse(gmm.means[k], gmm.covariances[k], ax1, colors[k], n_std=2.0, alpha=0.12)
    ax1.scatter(gmm.means[k, 0], gmm.means[k, 1], c='black', marker='X', s=120, zorder=5)

# Highlight the borderline student
ax1.scatter(borderline_student[0, 0], borderline_student[0, 1], c='blue', marker='*',
            s=250, edgecolor='white', linewidth=1.2, zorder=6, label="Borderline Student")

ax1.set_title("GMM Soft Clustering & Confidence Ellipses (1σ, 2σ)", fontsize=12, fontweight='bold')
ax1.set_xlabel("Total Absences")
ax1.set_ylabel("Socio-emotional Stress Level")
ax1.legend(loc='upper left', fontsize=9)
ax1.grid(True, linestyle='--', alpha=0.5)

# Panel 2: EM Log-Likelihood Convergence
ax2.plot(range(1, len(gmm.log_likelihoods) + 1), gmm.log_likelihoods,
         marker='o', color='#1f77b4', linewidth=2, markersize=5)
ax2.set_title("EM Algorithm Convergence (Log-Likelihood)", fontsize=12, fontweight='bold')
ax2.set_xlabel("Iteration")
ax2.set_ylabel("Log-Likelihood")
ax2.grid(True, linestyle='--', alpha=0.5)

plt.tight_layout()
plt.show()