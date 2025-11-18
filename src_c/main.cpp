#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

// Pull in Math utilities and LinearRegression implementation
#include "../shared_c/model/supervied/linear_regressor/LinearRegressor.cpp"

namespace fs = std::filesystem;

struct Dataset {
    std::vector<std::vector<double>> X;
    std::vector<double> y;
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

double mse(const std::vector<double>& y_true, const std::vector<double>& y_pred) {
    if (y_true.size() != y_pred.size()) {
        throw std::invalid_argument("MSE: size mismatch");
    }
    double acc = 0.0;
    for (size_t i = 0; i < y_true.size(); ++i) {
        double d = y_true[i] - y_pred[i];
        acc += d * d;
    }
    return acc / static_cast<double>(y_true.size());
}

int main() {
    try {
        fs::path root = fs::path(__FILE__).parent_path().parent_path();
        fs::path data_path = root / "data" / "common_linear_regression.csv";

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

        LinearRegression model(true);
        model.fit(ds.X, ds.y);

        auto preds = model.predict(ds.X);
        double r2 = model.score(ds.y, preds);
        double mse_val = mse(ds.y, preds);
        auto coeffs = model.coefficients();

        std::cout << "Coefficients (intercept first):\n";
        for (size_t i = 0; i < coeffs.size(); ++i) {
            std::cout << "  c" << i << " = " << coeffs[i] << "\n";
        }
        std::cout << "\n";

        std::cout << "Predictions on training set:\n";
        for (size_t i = 0; i < preds.size(); ++i) {
            std::cout << "  y_hat = " << preds[i] << " (true " << ds.y[i] << ")\n";
        }
        std::cout << "\nMetrics:\n";
        std::cout << "  MSE = " << mse_val << "\n";
        std::cout << "  R^2 = " << r2 << "\n";

        std::vector<double> new_sample = {11.0, 9.0};
        auto new_pred = model.predict(std::vector<std::vector<double>>{new_sample});
        std::cout << "\nPrediction for [11, 9]: " << new_pred[0] << "\n";
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << "\n";
        return 1;
    }
    return 0;
}
