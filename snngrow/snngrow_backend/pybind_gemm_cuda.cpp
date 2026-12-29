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
#include "torch_gemm/packed_pair_cuda.h"
#include "torch_gemm/packed_conv_cuda.h"
#include "torch_gemm/linear_dx.h"
#include "torch_gemm/cifar_batch.h"
#include "torch_gemm/graph_sgd_cuda.h"
#include "torch_gemm/packed_pool_cuda.h"
#include "torch_gemm/packed_reduce_cuda.h"
#include "torch_gemm/packed_mul_cuda.h"
#include "torch_gemm/lif_cuda.h"
#include "torch_gemm/packed_edges_cuda.h"
#include "torch_gemm/neurons_cuda.h"
#include "torch_gemm/packed_norm_cuda.h"
#include "torch_gemm/packed_temporal_cuda.h"
#include "torch_gemm/packed_amp_cuda.h"
#include "torch_gemm/packed_tc_cuda.h"
#include "torch_gemm/packed_block_cuda.h"
#include "torch_gemm/packed_skip_cuda.h"
#include "torch_gemm/replay_cuda.h"
#include "torch_gemm/packed_bn_grad_cuda.h"
#include "torch_gemm/packed_terms_cuda.h"
#include "torch_gemm/packed_counted_cuda.h"
#include "torch_gemm/packed_terms_dw_cuda.h"
#include "torch_gemm/packed_eval_cuda.h"
#include "torch_gemm/packed_spatial_cuda.h"
#include "torch_gemm/packed_encoding_cuda.h"

/**
 * @brief Pybind11 module for the CUDA backend.
 * 
 * @param m The module.
*/
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("spike_gemm_cuda", &spike_gemm_cuda, "Bool Spike Matrix Multiplication GEMM CUDA");
  m.def("cifar_batch_cpu", &cifar_batch_cpu);
  m.def("pack_cuda", &pack_cuda);
  m.def("packed_add_pool_cuda", &packed_add_pool_cuda);
  m.def("encode_add_pair_cuda", &encode_add_pair_cuda);
  m.def("decode_add_pair_cuda", &decode_add_pair_cuda);
  m.def("packed_pair_conv2d_cuda", &packed_pair_conv2d_cuda);
  m.def("prepare_add_pair_cuda", &prepare_add_pair_cuda);
  m.def("prepared_pair_conv2d_cuda", &prepared_pair_conv2d_cuda);
  m.def("unpack_cuda", &unpack_cuda);
  m.def("threshold_pack_cuda", &threshold_pack_cuda);
  m.def("packed_linear_cuda", &packed_linear_cuda);
  m.def("packed_linear_dw_cuda", &packed_linear_dw_cuda);
  m.def("packed_linear_dx_cuda", &packed_linear_dx_cuda);
  m.def("graph_sgd_cuda", &graph_sgd_cuda);
  m.def("pointwise_dx_cuda", &pointwise_dx_cuda);
  m.def("pointwise_stride2_dx_cuda", &pointwise_stride2_dx_cuda);
  m.def("sew_dx_8x8_cuda", &sew_dx_8x8_cuda);
  m.def("pointwise_4x4_dx_cuda", &pointwise_4x4_dx_cuda);
  m.def("packed_conv2d_cuda", &packed_conv2d_cuda);
  m.def("packed_conv2d_dw_cuda", &packed_conv2d_dw_cuda);
  m.def("packed_max_pool2d_cuda", &packed_max_pool2d_cuda);
  m.def("packed_max_pool2d_dx_cuda", &packed_max_pool2d_dx_cuda);
  m.def("packed_spatial_count_cuda", &packed_spatial_count_cuda);
  m.def("packed_mul_cuda", &packed_mul_cuda);
  m.def("packed_scale_cuda", &packed_scale_cuda);
  m.def("lif_step_cuda", &lif_step_cuda);
  m.def("lif_backward_cuda", &lif_backward_cuda);
  m.def("grouped_pointwise_dx_cuda", &grouped_pointwise_dx_cuda);
  m.def("dropout_mask_cuda", &dropout_mask_cuda);
  m.def("residual_add_cuda", &residual_add_cuda);
  m.def("neuron_step_cuda", &neuron_step_cuda);
  m.def("neuron_backward_cuda", &neuron_backward_cuda);
  m.def("packed_batch_norm2d_cuda", &packed_batch_norm2d_cuda);
  m.def("packed_batch_norm2d_backward_cuda", &packed_batch_norm2d_backward_cuda);
  m.def("temporal_forward_cuda", &temporal_forward_cuda);
  m.def("if_bn_backward_cuda", &if_bn_backward_cuda);
  m.def("temporal_backward_cuda", &temporal_backward_cuda);
  m.def("packed_linear_amp_cuda", &packed_linear_amp_cuda);
  m.def("packed_conv2d_amp_cuda", &packed_conv2d_amp_cuda);
  m.def("edge_gate_cuda", &edge_gate_cuda);
  m.def("edge_gate_backward_cuda", &edge_gate_backward_cuda);
  m.def("dropout_fused_cuda", &dropout_fused_cuda);
  m.def("packed_block_cuda", &packed_block_cuda);
  m.def("packed_skip_cuda", &packed_skip_cuda);
  m.def("replay_backward_cuda", &replay_backward_cuda);
  m.def("replay_normalized_cuda", &replay_normalized_cuda);
  m.def("bn_rounding_cuda", &bn_rounding_cuda);
  m.def("replay_stats_cuda", &replay_stats_cuda);
  m.def("replay_skip_backward_cuda", &replay_skip_backward_cuda);
  m.def("temporal_skip_forward_cuda", &temporal_skip_forward_cuda);
  m.def("packed_bn_grad_cuda", &packed_bn_grad_cuda);
  m.def("packed_bn_coefficients_cuda", &packed_bn_coefficients_cuda);
  m.def("packed_bn_grad_inplace_cuda", &packed_bn_grad_inplace_cuda);
  m.def("packed_terms_cuda", &packed_terms_cuda);
  m.def("packed_tc_cuda", &packed_tc_cuda);
  m.def("packed_tc_if_cuda", &packed_tc_if_cuda);
  m.def("packed_tc_channel_if_cuda", &packed_tc_channel_if_cuda);
  m.def("packed_tc_channel_conv_cuda", &packed_tc_channel_conv_cuda);
  m.def("packed_tc_if_backward_cuda", &packed_tc_if_backward_cuda);
  m.def("packed_tc_tiles_cuda", &packed_tc_tiles_cuda);
  m.def("packed_tc_from_tiles_cuda", &packed_tc_from_tiles_cuda);
  m.def("packed_tc_point_dx_cuda", &packed_tc_point_dx_cuda);
  m.def("packed_ordered_cuda", &packed_ordered_cuda);
  m.def("packed_counted_cuda", &packed_counted_cuda);
  m.def("packed_terms_dw_cuda", &packed_terms_dw_cuda);
  m.def("packed_eval_cuda", &packed_eval_cuda);
  m.def("packed_eval_projection_cuda", &packed_eval_projection_cuda);
  m.def("packed_adaptive_pool2d_cuda", &packed_adaptive_pool2d_cuda);
  m.def("packed_adaptive_pool2d_dx_cuda", &packed_adaptive_pool2d_dx_cuda);
  m.def("packed_logic_cuda", &packed_logic_cuda);
  m.def("packed_logic_dx_cuda", &packed_logic_dx_cuda);
  m.def("rate_frame_cuda", &rate_frame_cuda);
  m.def("latency_pack_cuda", &latency_pack_cuda);
  m.def("repeat_pack_cuda", &repeat_pack_cuda);
}
