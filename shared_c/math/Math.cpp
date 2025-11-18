#include <algorithm>
#include <map>
#include <stdexcept>
#include <vector>

// Self-contained Math utilities (no header)
class Math {
public:
    static double mean(const std::vector<double>& data) {
        if (data.empty()) return 0.0;
        return sum(data) / data.size();
    }

    static double median(std::vector<double> data) {
        if (data.empty()) return 0.0;
        std::sort(data.begin(), data.end());
        std::size_t n = data.size();
        if (n % 2 == 0) return (data[n/2 - 1] + data[n/2]) / 2.0;
        return data[n/2];
    }

    static double mode(const std::vector<double>& data) {
        if (data.empty()) return 0.0;
        std::map<double, int> frequency;
        for (double value : data) frequency[value]++;
        double mode = data.front();
        int maxFreq = 0;
        for (auto& pair : frequency) {
            if (pair.second > maxFreq) {
                maxFreq = pair.second;
                mode = pair.first;
            }
        }
        return mode;
    }

    static double sum(const std::vector<double>& data) {
        double acc = 0.0;
        for (double v : data) acc += v;
        return acc;
    }

    static double dot(const std::vector<double>& a, const std::vector<double>& b) {
        if (a.size() != b.size()) {
            throw std::invalid_argument("dot: size mismatch");
        }
        double acc = 0.0;
        for (std::size_t i = 0; i < a.size(); ++i) {
            acc += a[i] * b[i];
        }
        return acc;
    }
};
