// File: LinearRegressor.cpp
// Implements a simple LinearRegression model with a small C interface
// so it can be reused from C++ mains and Python via ctypes.

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>
#include "../Supervised.h"
#include "../../../math/Math.cpp"

class LinearRegression : public Supervised {
public:
    explicit LinearRegression(bool fit_intercept = true)
        : fit_intercept_(fit_intercept) {}

    // Fit using ordinary least squares.
    // X: n_samples x n_features
    // y: n_samples
    void fit(const std::vector<std::vector<double>>& X,
             const std::vector<double>& y) {
        if (X.empty()) throw std::invalid_argument("X is empty");
        size_t n = X.size();
        size_t p = X[0].size();
        if (y.size() != n) throw std::invalid_argument("X and y size mismatch");

        // Build design matrix (optionally add intercept column)
        std::vector<std::vector<double>> A(n, std::vector<double>(p + (fit_intercept_ ? 1 : 0)));
        for (size_t i = 0; i < n; ++i) {
            if (X[i].size() != p) throw std::invalid_argument("Inconsistent feature dimension");
            size_t col = 0;
            if (fit_intercept_) {
                A[i][col++] = 1.0;
            }
            for (size_t j = 0; j < p; ++j) {
                A[i][col++] = X[i][j];
            }
        }

        // Compute XtX = A^T * A and Xty = A^T * y
        size_t m = A[0].size(); // columns in design matrix
        std::vector<std::vector<double>> XtX(m, std::vector<double>(m, 0.0));
        std::vector<double> Xty(m, 0.0);

        // Precompute columns of A for dot products
        std::vector<std::vector<double>> cols(m, std::vector<double>(n, 0.0));
        for (size_t i = 0; i < n; ++i) {
            for (size_t j = 0; j < m; ++j) {
                cols[j][i] = A[i][j];
            }
        }

        // Xty = A^T * y
        for (size_t j = 0; j < m; ++j) {
            Xty[j] = Math::dot(cols[j], y);
        }

        // XtX = A^T * A (symmetric)
        for (size_t j = 0; j < m; ++j) {
            for (size_t k = j; k < m; ++k) {
                double val = Math::dot(cols[j], cols[k]);
                XtX[j][k] = val;
                XtX[k][j] = val;
            }
        }

        // Solve XtX * coef = Xty
        coef_ = solveLinearSystem(XtX, Xty);
    }

    // Convenience fit for 1-D feature vectors (required by Model interface)
    void fit(const std::vector<double>& X, const std::vector<double>& y) override {
        std::vector<std::vector<double>> lifted;
        lifted.reserve(X.size());
        for (double v : X) {
            lifted.push_back(std::vector<double>{v});
        }
        fit(lifted, y);
    }

    // Predict a single multi-feature row.
    double predict_row(const std::vector<double>& x) const {
        if (coef_.empty()) throw std::runtime_error("Model is not fitted");
        size_t expected = coef_.size() - (fit_intercept_ ? 1 : 0);
        if (x.size() != expected) throw std::invalid_argument("Feature dimension mismatch for predict");
        double result = 0.0;
        size_t idx = 0;
        if (fit_intercept_) {
            result += coef_[idx++]; // intercept
        }
        if (idx < coef_.size()) {
            std::vector<double> weights(coef_.begin() + static_cast<std::ptrdiff_t>(idx), coef_.end());
            result += Math::dot(weights, x);
        }
        return result;
    }

    // Predict batch
    std::vector<double> predict(const std::vector<std::vector<double>>& X) const {
        std::vector<double> out;
        out.reserve(X.size());
        for (const auto& row : X) {
            out.push_back(predict_row(row));
        }
        return out;
    }

    // Model interface helpers (work for single-feature input)
    double predict(double x) const override {
        return predict_row(std::vector<double>{x});
    }

    std::vector<double> predict(const std::vector<double>& X) const override {
        std::vector<std::vector<double>> lifted;
        lifted.reserve(X.size());
        for (double v : X) lifted.push_back(std::vector<double>{v});
        return predict(lifted);
    }

    // R^2 score
    double score(const std::vector<double>& y_true,
                 const std::vector<double>& y_pred) const override {
        if (y_true.size() != y_pred.size()) {
            throw std::invalid_argument("y_true and y_pred size mismatch for score");
        }
        if (y_true.empty()) {
            throw std::invalid_argument("Empty arrays passed to score");
        }

        double mean = Math::mean(y_true);

        double ss_tot = 0.0;
        double ss_res = 0.0;
        for (size_t i = 0; i < y_true.size(); ++i) {
            double diff = y_true[i] - y_pred[i];
            ss_res += diff * diff;
            double mean_diff = y_true[i] - mean;
            ss_tot += mean_diff * mean_diff;
        }
        if (ss_tot == 0.0) return 1.0; // all targets identical
        return 1.0 - (ss_res / ss_tot);
    }

    // Persist coefficients to a simple newline-delimited file
    bool save(const std::string& filepath) const override {
        if (coef_.empty()) return false;
        std::ofstream out(filepath);
        if (!out) return false;
        for (size_t i = 0; i < coef_.size(); ++i) {
            out << coef_[i];
            if (i + 1 < coef_.size()) out << '\n';
        }
        return true;
    }

    bool load(const std::string& filepath) override {
        std::ifstream in(filepath);
        if (!in) return false;
        std::vector<double> loaded;
        double value;
        while (in >> value) {
            loaded.push_back(value);
        }
        if (loaded.empty()) return false;
        coef_ = std::move(loaded);
        return true;
    }

    void summary() const override {
        std::cout << "LinearRegression(";
        if (coef_.empty()) {
            std::cout << "not fitted";
        } else {
            std::cout << "coef=";
            for (size_t i = 0; i < coef_.size(); ++i) {
                if (i > 0) std::cout << ", ";
                std::cout << coef_[i];
            }
        }
        std::cout << ", fit_intercept=" << (fit_intercept_ ? "true" : "false") << ")\n";
    }

    // Access coefficients (ordered [intercept (if any), feature0, feature1, ...])
    const std::vector<double>& coefficients() const { return coef_; }

    void setFitIntercept(bool v) { fit_intercept_ = v; }

private:
    bool fit_intercept_;
    std::vector<double> coef_;

    // Solve linear system A x = b using Gaussian elimination with partial pivoting.
    static std::vector<double> solveLinearSystem(std::vector<std::vector<double>> A,
                                                 std::vector<double> b) {
        size_t n = A.size();
        if (n == 0 || A[0].size() != n || b.size() != n)
            throw std::invalid_argument("Invalid dimensions for linear system");

        const double EPS = 1e-12;
        for (size_t i = 0; i < n; ++i) {
            // Partial pivot
            size_t pivot = i;
            for (size_t r = i + 1; r < n; ++r) {
                if (std::fabs(A[r][i]) > std::fabs(A[pivot][i])) pivot = r;
            }
            if (std::fabs(A[pivot][i]) < EPS) {
                throw std::runtime_error("Matrix is singular or ill-conditioned");
            }
            if (pivot != i) {
                std::swap(A[i], A[pivot]);
                std::swap(b[i], b[pivot]);
            }

            // Eliminate below
            for (size_t r = i + 1; r < n; ++r) {
                double factor = A[r][i] / A[i][i];
                b[r] -= factor * b[i];
                for (size_t c = i; c < n; ++c) {
                    A[r][c] -= factor * A[i][c];
                }
            }
        }

        // Back substitution
        std::vector<double> x(n, 0.0);
        for (int i = static_cast<int>(n) - 1; i >= 0; --i) {
            double s = b[i];
            for (size_t j = i + 1; j < n; ++j) s -= A[i][j] * x[j];
            x[i] = s / A[i][i];
        }
        return x;
    }
};
