#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

// Reuse existing implementation
#include "../model/supervied/linear_regressor/LinearRegression.cpp"

namespace py = pybind11;

PYBIND11_MODULE(shared_c_ext, m) {
     
    py::class_<LinearRegression>(m, "LinearRegression")
        // Legacy signature: accept a fit_intercept flag but always use an intercept internally.
        .def(py::init([](bool /*fit_intercept*/) { return LinearRegression(); }),
             py::arg("fit_intercept") = true)
        .def(py::init<double>(), py::arg("learning_rate") = 0.1)
        .def("fit",
             &LinearRegression::fit,
             py::arg("X"),
             py::arg("y"),
             py::arg("epochs") = 100)
        .def("predict",
             py::overload_cast<const std::vector<std::vector<double>>&>(&LinearRegression::predict, py::const_),
             py::arg("X"))
        .def("predict_row",
             py::overload_cast<const std::vector<double>&>(&LinearRegression::predict, py::const_),
             py::arg("x"))
        .def("coefficients",
             &LinearRegression::coefficients,
             py::return_value_policy::copy)
        .def("score",
             &LinearRegression::score)
        .def("save", &LinearRegression::save)
        .def("load", &LinearRegression::load)
        .def("summary", &LinearRegression::summary);

    // Expose basic math helpers
    m.def("mean", &Math::mean, "Compute mean of a vector");
    m.def("median", &Math::median, "Compute median of a vector");
    m.def("mode", &Math::mode, "Compute mode of a vector");
}
