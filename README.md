# Weekly Challenge 47: Probabilistic Soft Clustering (GMM & EM Algorithm from Scratch)

## Description
For Week 47, I implemented a **Gaussian Mixture Model (GMM)** trained via the **Expectation-Maximization (EM)** algorithm entirely from scratch using pure NumPy and Matplotlib.

Unlike K-Means or DBSCAN, which enforce rigid "hard" cluster assignments, GMM models the dataset as a weighted sum of multivariate normal distributions. In educational data mining, student profiles rarely have sharp boundaries—many students sit in transitional zones. GMM captures elliptical, overlapping groups and outputs exact membership probabilities (soft clustering) for every student.

## How it works (The Math)
A GMM models the probability density of a data point $x$ as:
$$p(x) = \sum_{k=1}^{K} \pi_k \, \mathcal{N}(x \mid \mu_k, \Sigma_k)$$

The **EM Algorithm** iteratively maximizes the Log-Likelihood in two alternating steps:
1. **E-Step (Expectation):** Computes the responsibility $\gamma(z_{nk})$—the posterior probability that component $k$ generated student $x_n$:
   $$\gamma(z_{nk}) = \frac{\pi_k \, \mathcal{N}(x_n \mid \mu_k, \Sigma_k)}{\sum_{j=1}^{K} \pi_j \, \mathcal{N}(x_n \mid \mu_j, \Sigma_j)}$$
2. **M-Step (Maximization):** Updates the mixing weights ($\pi_k$), means ($\mu_k$), and full covariance matrices ($\Sigma_k$) using the weighted responsibilities.

## Technical Highlights
* **Pure Multivariate Calculus:** Implemented the multivariate Gaussian PDF, matrix determinants, and regularized covariance updates natively in NumPy.
* **Eigen-Decomposition Visualization:** Uses the eigenvalues and eigenvectors of each cluster's covariance matrix to plot exact rotated $1\sigma$ and $2\sigma$ confidence ellipses alongside the monotonic Log-Likelihood convergence curve.

## 🛠 Dependencies
* Python 3.14.3
* NumPy
* Matplotlib
