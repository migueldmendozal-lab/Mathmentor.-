# Foundations of Machine Learning Mathematics — approved source notes

Source: six screenshots supplied by the project owner from the Instagram carousel titled “Foundations of Machine Learning Mathematics: A Comprehensive Theoretical Reference.” These notes summarize only material visible in those screenshots. They are not a complete textbook.

## Chapter 1 — Linear Algebra

### 1.1 Vector spaces and norms
A vector in real n-dimensional space is an ordered list of n real values. A norm measures vector magnitude and follows non-negativity, absolute homogeneity, and the triangle inequality.

Common norms:
- L1 (Manhattan): sum of absolute component values; associated with sparse solutions and Lasso.
- L2 (Euclidean): square root of the sum of squared components; used in Euclidean distance and Ridge regularization.
- L-infinity (maximum): largest absolute component.

### 1.2 Matrices and linear transformations
A matrix A can represent a linear map from an input vector x to Ax. Matrix multiplication combines compatible linear transformations.

Properties covered:
- Transpose: swaps rows and columns; (AB)^T = B^T A^T.
- Symmetric matrix: A = A^T.
- Orthogonal matrix: Q^T Q = QQ^T = I, so Q inverse equals Q transpose. Orthogonal maps preserve lengths and angles.
- Positive semidefinite matrix: a symmetric matrix for which x^T A x is nonnegative for every x. Covariance matrices and kernel Gram matrices are examples.

### 1.3 Eigenvalues and matrix decompositions
An eigenvector v of a square matrix A is nonzero and satisfies Av = lambda v.

The spectral theorem says a real symmetric matrix has real eigenvalues and an orthonormal eigenvector basis. It can be represented as Q Lambda Q^T, with Q orthogonal and Lambda diagonal.

Singular value decomposition applies to rectangular matrices: A = U Sigma V^T. U and V contain orthonormal singular vectors; Sigma contains nonnegative singular values. The screenshots connect SVD to PCA and low-rank approximation.

The comparison table also names eigendecomposition, spectral decomposition, SVD, and Cholesky decomposition, with applications such as spectral clustering, covariance analysis, PCA, recommender systems, and Gaussian processes.

## Chapter 2 — Vector Calculus and Automatic Differentiation

### 2.1 Gradients, Jacobians, and Hessians
For a differentiable scalar function, the gradient is the column vector of first partial derivatives. It points in the direction of steepest local increase.

For a vector-valued function, the Jacobian collects all first partial derivatives into a matrix.

For a twice-differentiable scalar function, the Hessian collects second partial derivatives and describes local curvature. With continuous second partial derivatives, the Hessian is symmetric. The source notes that a positive-semidefinite Hessian everywhere implies convexity.

### 2.2 Matrix-calculus identities
The screenshots present these identities:
- Gradient of a^T x with respect to x is a.
- Gradient of x^T A x is (A + A^T)x.
- Gradient of the squared Euclidean residual ||Ax - b||_2^2 is 2A^T(Ax - b).

Setting the last gradient to zero gives the ordinary least-squares normal equation x* = (A^T A)^(-1) A^T b, when A has full column rank.

### 2.3 Chain rule and backpropagation
For a composition z = g(x), y = f(z), the multivariate chain rule combines the Jacobian of g with the gradient of f.

The final screenshot explains reverse-mode automatic differentiation (backpropagation): for a loss composed through multiple neural-network layers, sensitivities are propagated backward from output to input. Vector-Jacobian products compute parameter gradients in one backward pass without constructing full Jacobian matrices.

## Chapter 3 — Probability and Information Theory

### 3.1 Probability spaces and random variables
A probability space consists of a sample space, a sigma-algebra of measurable events, and a probability measure satisfying Kolmogorov's axioms.

A continuous random variable is described by a probability density function whose integral over its domain is one.

Statistics listed:
- Expectation: the probability-weighted average.
- Variance: expected squared deviation from the mean.
- Covariance matrix: expected outer product of the centered random vector with itself.

### 3.2 Bayes' theorem and statistical estimation
Bayes' theorem updates a prior distribution using observed data to produce a posterior:
posterior is proportional to likelihood times prior.

The source distinguishes:
- Maximum likelihood estimation (MLE): choose parameters maximizing the likelihood of the observed independent, identically distributed data.
- Maximum a posteriori (MAP): maximize likelihood together with the prior.

The screenshots state that a zero-mean isotropic Gaussian prior corresponds to L2/Ridge regularization, while a Laplace prior corresponds to L1/Lasso regularization.

### 3.3 Multivariate Gaussian distribution
A d-dimensional multivariate normal distribution is parameterized by a mean vector and a symmetric positive-definite covariance matrix. The source mentions its use in Gaussian mixture models, Kalman filters, and Gaussian processes.

### 3.4 Information-theory metrics
This heading appears in the contents, but its explanation is not visible in the supplied screenshots. Do not invent source-specific details for this section.

## Topics listed but not explained in the supplied screenshots

Chapter 4 — Optimization Theory:
- Convexity and optimality conditions
- First-order iterative algorithms
- Second-order methods

Chapter 5 — Synthesis: Mathematical Formulation of Core Models:
- Principal Component Analysis (PCA)
- Support Vector Machines (SVM)
- Empirical Risk Minimization and generalization

These chapter headings appear in the contents only. DeepMath should say the supplied source does not yet contain their explanations and may offer a separately labeled general explanation if asked.

## Learning and provenance rules for DeepMath
1. Treat these notes as an approved reference source, not as proof that every statement is universally complete.
2. When answering from this pack, identify the relevant chapter or section when useful.
3. If a requested detail is absent, say that it is absent from this source rather than fabricating a citation or pretending it was covered.
4. Distinguish source-derived explanations from additional general mathematical knowledge.
5. A saved note improves retrieval context; it does not itself update neural-network weights.
