/**
 * Copyright 2024 BIT AETAS
 * 
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 * 
 *    http://www.apache.org/licenses/LICENSE-2.0
 * 
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
*/

#include <torch/csrc/utils/pybind.h>
#include <pybind11/stl.h>

#include "torch_gemm/spike_gemm_cuda.h"
#include "torch_gemm/packed_cuda.h"
#include "torch_gemm/packed_conv_cuda.h"
#include "torch_gemm/linear_dx.h"

/**
 * @brief Pybind11 module for the CUDA backend.
 * 
 * @param m The module.
*/
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("spike_gemm_cuda", &spike_gemm_cuda, "Bool Spike Matrix Multiplication GEMM CUDA");
  m.def("pack_cuda", &pack_cuda);
  m.def("unpack_cuda", &unpack_cuda);
  m.def("threshold_pack_cuda", &threshold_pack_cuda);
  m.def("packed_linear_cuda", &packed_linear_cuda);
  m.def("packed_linear_dw_cuda", &packed_linear_dw_cuda);
  m.def("packed_linear_dx_cuda", &packed_linear_dx_cuda);
  m.def("packed_conv2d_cuda", &packed_conv2d_cuda);
  m.def("packed_conv2d_dw_cuda", &packed_conv2d_dw_cuda);
}
