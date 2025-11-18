#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

// Reuse existing implementation
#include "../model/supervied/linear_regressor/LinearRegressor.cpp"

namespace py = pybind11;

PYBIND11_MODULE(shared_c_ext, m) {
     
    py::class_<LinearRegression>(m, "LinearRegression")
        .def(py::init<bool>(), py::arg("fit_intercept") = true)
        .def("fit",
             [](LinearRegression& self,
                const std::vector<std::vector<double>>& X,
                const std::vector<double>& y) { self.fit(X, y); })
        .def("predict",
             py::overload_cast<const std::vector<std::vector<double>>&>(&LinearRegression::predict, py::const_))
        .def("coefficients",
             &LinearRegression::coefficients,
             py::return_value_policy::copy)
        .def("score",
             &LinearRegression::score);

    // Expose basic math helpers
    m.def("mean", &Math::mean, "Compute mean of a vector");
    m.def("median", &Math::median, "Compute median of a vector");
    m.def("mode", &Math::mode, "Compute mode of a vector");
}
