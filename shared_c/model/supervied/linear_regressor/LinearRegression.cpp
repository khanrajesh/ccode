// File: LinearRegressor.cpp
// Implements a simple LinearRegression model with a small C interface
// so it can be reused from C++ mains and Python via ctypes.

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <cstddef>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <limits>
#include "../Supervised.h"
#include "../../../math/Math.cpp"

using namespace std;

class LinearRegression : public Supervised {
public:
    explicit LinearRegression(double learning_rate = 0.01) 
        : learning_rate(learning_rate), theta_({}) {}

    // Backwards-compatible constructor when callers previously passed a fit_intercept flag.
    explicit LinearRegression(bool /*fit_intercept*/) 
        : learning_rate(0.01), theta_({}) {}

    void fit(const vector<vector<double>>& X, const vector<double>& Y, int epochs = 100) override {
        if (X.size() == 0 || Y.size()==0) throw invalid_argument("Empty training data or labels");
        size_t m = X.size();
        size_t features = X[0].size();

        if(Y.size() != m) throw invalid_argument("Mismatched number of samples and labels");

        theta_.resize(features + 1, 0.0);

        // Create copy of X with intercept term
        vector<vector<double>> X_with_intercept = X;
        for(size_t i = 0; i < m; ++i) {
            X_with_intercept[i].insert(X_with_intercept[i].begin(), 1.0);
        }

        vector<double> error(m,0.0);
        vector<double> gradient(features + 1,0.0);
        vector<double> h(m, 0.0);
        vector<double> recent_mses;
        const int min_epochs = 10; // allow early stop to trigger sooner

        {
            std::ostringstream dbg;
            dbg << "Init X_with_intercept=" << X_with_intercept.size() << "x" << X_with_intercept[0].size()
                << " | h size=" << h.size()
                << " | theta values=[";
            for (size_t i = 0; i < theta_.size(); ++i) {
                if (i) dbg << ", ";
                dbg << theta_[i];
            }
            dbg << "] | h preview=[";
            size_t show = min<size_t>(h.size(), 5);
            for (size_t i = 0; i < show; ++i) {
                if (i) dbg << ", ";
                dbg << h[i];
            }
            dbg << "] (showing " << show << "/" << h.size() << ")";
            cout << dbg.str() << endl;
        }

        for(int epoch = 0; epoch < epochs; ++epoch) {
            
            //2. compute predictions / hypothesis (inline dot product with intercept)
            for(size_t i = 0; i < m; ++i) {
                double hypo = 0.0;
                for(size_t j = 0; j < features + 1; ++j) {
                    hypo += X_with_intercept[i][j] * theta_[j];
                }
                h[i] = hypo;
            }

            //3. calculate the error
            for(size_t i = 0; i<m; ++i){
                error[i] = h[i] - Y[i];
            }

            double mse_epoch = 0.0;
            for (double e : error) mse_epoch += e * e;
            mse_epoch /= m;

            if (!isfinite(mse_epoch)) {
                cout << "Stopping early at epoch " << (epoch + 1) << " because MSE is non-finite." << endl;
                break;
            }

            double worst_recent = recent_mses.empty() ? mse_epoch : *max_element(recent_mses.begin(), recent_mses.end());
            if (epoch + 1 >= min_epochs && !recent_mses.empty() && mse_epoch > worst_recent) {
                cout << "Stopping early at epoch " << (epoch + 1)
                     << " because MSE worsened vs last " << recent_mses.size()
                     << " epochs (worst recent " << worst_recent << ", current " << mse_epoch << ")"
                     << endl;
                break;
            }

            //4. compute gradient 
            for (size_t i = 0; i < features + 1; ++i) {
                double grad = 0.0;
                for (size_t j = 0; j < m; ++j) {
                    grad += error[j] * X_with_intercept[j][i];
                }
                gradient[i] = (1.0 / m) * grad;
            }

            //5. update theta parameters, abort if a non-finite value would be written
            bool bad_update = false;
            vector<double> new_theta = theta_;
            for(size_t i =0; i<features + 1; ++i){
                double updated = theta_[i] - learning_rate * gradient[i];
                if (!isfinite(updated)) {
                    bad_update = true;
                    break;
                }
                new_theta[i] = updated;
            }
            if (bad_update) {
                cout << "Stopping early at epoch " << (epoch + 1) << " due to non-finite parameter update" << endl;
                break;
            }
            theta_ = move(new_theta);
            recent_mses.push_back(mse_epoch);
            if (recent_mses.size() > 3) recent_mses.erase(recent_mses.begin());

            // Report end-of-epoch progress in one line
            std::ostringstream oss;
            oss << "epoch " << (epoch + 1) << " mse=" << mse_epoch << " theta=[";
            for (size_t i = 0; i < theta_.size(); ++i) {
                oss << theta_[i];
                if (i + 1 != theta_.size()) oss << ", ";
            }
            oss << "] h=[";
            size_t show_h = min<size_t>(h.size(), 5);
            for (size_t i = 0; i < show_h; ++i) {
                if (i) oss << ",";
                oss << h[i];
            }
            if (h.size() > show_h) {
                oss << ", ...";
            }
            oss << "] error=[";
            size_t show_err = min<size_t>(error.size(), 5);
            for (size_t i = 0; i < show_err; ++i) {
                if (i) oss << ",";
                oss << error[i];
            }
            if (error.size() > show_err) {
                oss << ", ...";
            }
            oss << "]";
            cout << oss.str() << endl;
        }   
    }

    // Single value prediction
    double predict(double x) const override {
        return predict(vector<double>{x})[0];
    }

    // Vector prediction - implements base class requirement
    vector<double> predict(const vector<double>& X) const override {
        if(theta_.empty()) throw runtime_error("Model is not trained yet");

        // Allow caller to omit intercept; add it when the size is off by one.
        vector<double> features = X;
        if (features.size() + 1 == theta_.size()) {
            features.insert(features.begin(), 1.0);
        } else if (features.size() != theta_.size()) {
            throw invalid_argument("Input feature size mismatch");
        }

        double result = 0.0;
        for(size_t j = 0; j < features.size(); ++j) {
            result += features[j] * theta_[j];
        }
        return {result};
    }

    // Batch prediction for a 2D feature matrix
    vector<double> predict(const vector<vector<double>>& X) const override {
        if (theta_.empty()) throw runtime_error("Model is not trained yet");
        vector<double> preds;
        preds.reserve(X.size());
        for (const auto& row : X) {
            preds.push_back(predict(row)[0]);
        }
        return preds;
    }

    // Mean Squared Error
    double score(const vector<double>& y_true, const vector<double>& y_pred) const override {
        if (y_true.size() != y_pred.size()) throw invalid_argument("Size mismatch");
        double mse = 0.0;
        for (size_t i = 0; i < y_true.size(); ++i) {
            double err = y_pred[i] - y_true[i];
            mse += err * err;
        }
        return mse / y_true.size();
    }

    vector<double> coefficients() const override {
        return theta_;
    }

    void summary() const override {
        cout << "LinearRegression Model" << endl;
        cout << "Parameters: " << theta_.size() << endl;
    }

    bool save(const string& filepath) const{
        ofstream ofs(filepath, ios::binary);
        if (!ofs) {
            return false;
        }
        size_t size = theta_.size();
        ofs.write(reinterpret_cast<const char*>(&size), sizeof(size));
        ofs.write(reinterpret_cast<const char*>(theta_.data()), size * sizeof(double));
        return true;
    }   

    bool load(const string& filepath){
        ifstream ifs(filepath, ios::binary);
        if (!ifs) {
            return false;
        }
        size_t size = 0;
        ifs.read(reinterpret_cast<char*>(&size), sizeof(size));
        theta_.resize(size);
        ifs.read(reinterpret_cast<char*>(theta_.data()), size * sizeof(double));
        return true;
    }



private:
    double learning_rate;
    vector<double> theta_;

};
