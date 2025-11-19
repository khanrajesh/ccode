#pragma once
#include <string>
#include <vector>

class Model {
public:
    // ----------------------------------------------
    //  Mandatory core ML operations
    // ----------------------------------------------

    // Train the model on a 2D feature matrix
    virtual void fit(const std::vector<std::vector<double>>& X,
                     const std::vector<double>& y,
                     int epochs = 100) = 0;

    // Predict a single value
    virtual double predict(double x) const = 0;

    // Predict for a single sample (excluding any intercept term)
    virtual std::vector<double> predict(
            const std::vector<double>& X) const = 0;

    // Predict for a batch of samples
    virtual std::vector<double> predict(
            const std::vector<std::vector<double>>& X) const = 0;

    // Evaluate model performance
    virtual double score(const std::vector<double>& y_true,
                         const std::vector<double>& y_pred) const = 0;

    // Optional helper: expose learned parameters if available
    virtual std::vector<double> coefficients() const = 0;

    // ----------------------------------------------
    //  Saving / Loading model parameters
    // ----------------------------------------------

    virtual bool save(const std::string& filepath) const = 0;
    virtual bool load(const std::string& filepath) = 0;

    // ----------------------------------------------
    //  Optional: Print model details (like summary)
    // ----------------------------------------------
    virtual void summary() const = 0;

    // ----------------------------------------------
    //  Always include a virtual destructor for interfaces
    // ----------------------------------------------
    virtual ~Model() {}
};
