#include <torch/extension.h>

#include "A_python_port.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    // Python名称；绑定函数指针；函数说明；
    m.def("grid_encode_forward",   &grid_encode_forward,   "grid_encode_forward (CUDA)");
    m.def("grid_encode_backward",  &grid_encode_backward,  "grid_encode_backward (CUDA)");
    m.def("dense2alpha_forward",   &dense2alpha_forward,   "dense2alpha_forward (CUDA)");
    m.def("dense2alpha_backward",  &dense2alpha_backward,  "dense2alpha_backward (CUDA)");
    m.def("alpha2weight_forward",  &alpha2weight_forward,  "alpha2weight_forward (CUDA)");
    m.def("alpha2weight_backward", &alpha2weight_backward, "alpha2weight_backward (CUDA)");
}
