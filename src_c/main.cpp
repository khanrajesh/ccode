#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
#include <cmath>

// Pull in Math utilities and LinearRegression implementation
#include "../shared_c/model/supervied/linear_regressor/LinearRegression.cpp"

namespace fs = std::filesystem;

struct Dataset {
    std::vector<std::vector<double>> X;
    std::vector<double> y;
};

struct ScaleParams {
    std::vector<double> mean;
    std::vector<double> std;
};

Dataset load_dataset(const fs::path& csv_path) {
    std::ifstream in(csv_path);
    if (!in) {
        throw std::runtime_error("Failed to open dataset: " + csv_path.string());
    }

    Dataset ds;
    std::string line;
    // skip header
    std::getline(in, line);

    while (std::getline(in, line)) {
        if (line.empty()) continue;
        std::stringstream ss(line);
        std::string cell;
        std::vector<double> row;
        while (std::getline(ss, cell, ',')) {
            row.push_back(std::stod(cell));
        }
        if (row.size() < 2) continue;
        double target = row.back();
        row.pop_back();
        ds.X.push_back(row);
        ds.y.push_back(target);
    }
    if (ds.X.empty()) {
        throw std::runtime_error("Dataset is empty after parsing: " + csv_path.string());
    }
    return ds;
}

ScaleParams compute_scaling(const Dataset& ds) {
    if (ds.X.empty()) return {};
    const size_t m = ds.X.size();
    const size_t n = ds.X[0].size();
    ScaleParams params;
    params.mean.assign(n, 0.0);
    params.std.assign(n, 0.0);

    for (const auto& row : ds.X) {
        for (size_t j = 0; j < n; ++j) {
            params.mean[j] += row[j];
        }
    }
    for (double& v : params.mean) v /= static_cast<double>(m);

    for (const auto& row : ds.X) {
        for (size_t j = 0; j < n; ++j) {
            double diff = row[j] - params.mean[j];
            params.std[j] += diff * diff;
        }
    }
    for (double& s : params.std) {
        s = std::sqrt(s / static_cast<double>(m));
        if (s == 0.0) s = 1.0; // avoid divide by zero on constant columns
    }
    return params;
}

void apply_scaling(std::vector<std::vector<double>>& X, const ScaleParams& params) {
    if (X.empty() || params.mean.empty()) return;
    for (auto& row : X) {
        for (size_t j = 0; j < row.size(); ++j) {
            row[j] = (row[j] - params.mean[j]) / params.std[j];
        }
    }
}

std::vector<double> transform_sample(const std::vector<double>& sample, const ScaleParams& params) {
    std::vector<double> out = sample;
    for (size_t j = 0; j < out.size() && j < params.mean.size(); ++j) {
        out[j] = (out[j] - params.mean[j]) / params.std[j];
    }
    return out;
}

int main() {
    try {
        fs::path root = fs::path(__FILE__).parent_path().parent_path();
        fs::path data_path = root / "data" / "Student_Performance.csv";

        std::cout << "Using dataset: " << data_path.string() << "\n\n";
        Dataset ds = load_dataset(data_path);

        // Basic column statistics (mean/median/mode) for each feature
        std::cout << "Column stats (features only):\n";
        if (!ds.X.empty()) {
            size_t n_features = ds.X[0].size();
            for (size_t f = 0; f < n_features; ++f) {
                std::vector<double> col;
                col.reserve(ds.X.size());
                for (const auto& row : ds.X) {
                    col.push_back(row[f]);
                }
                double mean_val = Math::mean(col);
                double median_val = Math::median(col);
                double mode_val = Math::mode(col);
                std::cout << "  Feature " << f << ": mean=" << mean_val
                          << ", median=" << median_val
                          << ", mode=" << mode_val << "\n";
            }
            std::cout << "\n";
        }

        // Standardize features for more stable gradient descent
        ScaleParams scale = compute_scaling(ds);
        apply_scaling(ds.X, scale);

        LinearRegression model = LinearRegression(0.01);
        model.fit(ds.X, ds.y,2000);

        auto preds = model.predict(ds.X);
        double mse_val = model.score(ds.y, preds);
        auto coeffs = model.coefficients();

        std::cout << "Coefficients (intercept first):\n";
        for (size_t i = 0; i < coeffs.size(); ++i) {
            std::cout << "  c" << i << " = " << coeffs[i] << "\n";
        }
        std::cout << "\n";

        // std::cout << "Predictions on training set:\n";
        // for (size_t i = 0; i < preds.size(); ++i) {
        //     std::cout << "  y_hat = " << preds[i] << " (true " << ds.y[i] << ")\n";
        // }
        std::cout << "\nMetrics:\n";
        std::cout << "  MSE = " << mse_val << "\n";

        //419,10,2116
        std::vector<double> new_sample = {8,79,0,6,2};
        auto scaled_sample = transform_sample(new_sample, scale);
        auto new_pred = model.predict(std::vector<std::vector<double>>{scaled_sample});
        std::cout << "\nExpected: 73.0, Prediction for {8,79,0,6,2}: " << new_pred[0] << " \n";
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << "\n";
        return 1;
    }
    return 0;
}
