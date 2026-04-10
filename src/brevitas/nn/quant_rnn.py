# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

from abc import ABCMeta
from abc import abstractmethod
from functools import partial
import math
from typing import List, Optional, Tuple

import torch
from torch import nn
from torch import Tensor
import torch.nn.functional as F

import brevitas
from brevitas.nn.quant_activation import QuantIdentity, min_gru_g
from brevitas.nn.quant_activation import QuantSigmoid
from brevitas.nn.quant_activation import QuantTanh
from brevitas.nn.quant_linear import QuantLinear
from brevitas.nn.mixin import QuantBiasMixin
from brevitas.nn.mixin import QuantWeightMixin
from brevitas.nn.mixin.base import QuantRecurrentLayerMixin
from brevitas.quant import Int8ActPerTensorFloat
from brevitas.quant import Int8WeightPerTensorFloat
from brevitas.quant import Int32Bias
from brevitas.quant import Uint8ActPerTensorFloat
from brevitas.quant_tensor import _unpack_quant_tensor, IntQuantTensor

QuantTupleShortEnabled = List[Tuple[Tensor, Tensor, Tensor, Tensor]]
QuantTupleShortDisabled = List[Tuple[Tensor, Optional[Tensor], Optional[Tensor], Optional[Tensor]]]
QuantTupleLongEnabled = List[Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]]
QuantTupleLongDisabled = List[Tuple[Tensor,
                                    Optional[Tensor],
                                    Optional[Tensor],
                                    Optional[Tensor],
                                    Optional[Tensor],
                                    Optional[Tensor]]]


class GateWeight(QuantWeightMixin, nn.Module):

    def __init__(self, input_features, output_features, weight_quant, dtype, device, **kwargs):
        nn.Module.__init__(self)
        self.weight = nn.Parameter(
            torch.randn(output_features, input_features, dtype=dtype, device=device))
        QuantWeightMixin.__init__(self, weight_quant=weight_quant, **kwargs)

    @property
    def output_channel_dim(self):
        return 0

    @property
    def out_channels(self):
        return self.weight.size(self.output_channel_dim)

    def forward(self):
        return self.weight_quant(self.weight)


class GateParams(QuantBiasMixin, nn.Module):

    def __init__(
            self,
            input_size,
            hidden_size,
            bias,
            weight_quant,
            bias_quant,
            input_weight,
            dtype,
            device,
            two_bias=False,
            **kwargs):
        nn.Module.__init__(self)
        if bias and not two_bias:
            self.bias = nn.Parameter(torch.randn(hidden_size, dtype=dtype, device=device))
        elif bias:
            self.bias = nn.Parameter(torch.zeros(hidden_size, dtype=dtype, device=device)) # input bias!
            self.hidden_bias = nn.Parameter(torch.zeros(hidden_size, dtype=dtype, device=device))
        else:
            self.bias = None
        QuantBiasMixin.__init__(self, bias_quant, **kwargs)
        if input_weight is None:
            input_weight = GateWeight(
                input_size,
                hidden_size,
                weight_quant=weight_quant,
                dtype=dtype,
                device=device,
                **kwargs)
        self.input_weight = input_weight
        # The quantizer is shared among input-to-hidden and hidden-to-hidden weights
        self.hidden_weight = GateWeight(
            hidden_size,
            hidden_size,
            weight_quant=input_weight.weight_quant,
            dtype=dtype,
            device=device)


# Simply putting the forward in a standalone script function is not enough
# for the compiler to realize that the bools being passed in are all constants
# so we resort to a module instead
class _QuantStatesInit(nn.Module):
    __constants__ = ['fast_impl', 'quant_enabled']

    def __init__(self, fast_impl: bool, quant_enabled: bool):
        super(_QuantStatesInit, self).__init__()
        self.fast_impl = fast_impl
        self.quant_enabled = quant_enabled

    def forward(self):
        if self.fast_impl:
            if self.quant_enabled:
                quant_states = torch.jit.annotate(QuantTupleShortEnabled, [])
            else:
                quant_states = torch.jit.annotate(QuantTupleShortDisabled, [])
        else:
            if self.quant_enabled:
                quant_states = torch.jit.annotate(QuantTupleLongEnabled, [])
            else:
                quant_states = torch.jit.annotate(QuantTupleLongDisabled, [])
        return quant_states


class _QuantRNNCell(nn.Module):
    __constants__ = ['reverse_input', 'batch_first']

    def __init__(
            self,
            act_fn: nn.Module,
            gate_acc_quant: nn.Module,
            output_quant: nn.Module,
            reverse_input: bool,
            batch_first: bool,
            output_quant_enabled: bool,
            fast_impl: bool):
        super(_QuantRNNCell, self).__init__()
        self.act_fn = act_fn
        self.gate_acc_quant = gate_acc_quant
        self.output_quant = output_quant
        self.reverse_input = reverse_input
        self.batch_first = batch_first
        self.hidden_states_init = _QuantStatesInit(fast_impl, output_quant_enabled)

    def forward_iter(self, quant_input, quant_state, quant_weight_ih, quant_weight_hh, quant_bias):
        quant_gate_ih = F.linear(quant_input, quant_weight_ih)
        quant_gate_hh = F.linear(quant_state, quant_weight_hh)
        quant_gate = self.gate_acc_quant(quant_gate_ih + quant_gate_hh + quant_bias)[0]
        quant_gate = self.act_fn(quant_gate)
        quant_state_tuple = self.output_quant(quant_gate)
        return quant_state_tuple

    def forward(
            self,
            quant_input: Tensor,
            quant_state: Tensor,
            quant_weight_ih: Tensor,
            quant_weight_hh: Tensor,
            quant_bias: Tensor):
        if self.batch_first:
            quant_inputs = quant_input.unbind(1)
        else:
            quant_inputs = quant_input.unbind(0)
        end = len(quant_inputs)
        step = 1
        index = 0
        quant_outputs = self.hidden_states_init()
        if self.reverse_input:
            index = end - 1
            step = -1
        for _ in range(end):
            quant_input = quant_inputs[index]
            quant_state_tuple = self.forward_iter(
                quant_input, quant_state, quant_weight_ih, quant_weight_hh, quant_bias)
            index = index + step
            quant_outputs += [quant_state_tuple]
            quant_state = quant_state_tuple[0]
        return quant_outputs


class _QuantLSTMCell(nn.Module):
    __constants__ = ['reverse_input', 'batch_first', 'cifg']

    def __init__(
            self,
            output_quant,
            cell_state_quant,
            input_acc_quant,
            forget_acc_quant,
            cell_acc_quant,
            output_acc_quant,
            input_sigmoid_quant,
            forget_sigmoid_quant,
            cell_tanh_quant,
            output_sigmoid_quant,
            hidden_state_tanh_quant,
            reverse_input: bool,
            batch_first: bool,
            cifg: bool,
            output_quant_enabled: bool,
            cell_state_quant_enabled: bool,
            fast_impl: bool):
        super(_QuantLSTMCell, self).__init__()
        self.output_quant = output_quant
        self.cell_state_quant = cell_state_quant
        self.input_acc_quant = input_acc_quant
        self.forget_acc_quant = forget_acc_quant
        self.cell_acc_quant = cell_acc_quant
        self.output_acc_quant = output_acc_quant
        self.input_sigmoid_quant = input_sigmoid_quant
        self.forget_sigmoid_quant = forget_sigmoid_quant
        self.cell_tanh_quant = cell_tanh_quant
        self.output_sigmoid_quant = output_sigmoid_quant
        self.hidden_state_tanh_quant = hidden_state_tanh_quant
        self.reverse_input = reverse_input
        self.batch_first = batch_first
        self.cifg = cifg
        self.hidden_states_init = _QuantStatesInit(fast_impl, output_quant_enabled)
        self.cell_states_init = _QuantStatesInit(fast_impl, cell_state_quant_enabled)

    def forward_iter(
            self,
            quant_input: Tensor,
            quant_hidden_state: Tensor,
            quant_cell_state: Tensor,
            quant_weight_ii: Tensor,
            quant_weight_if: Tensor,
            quant_weight_ic: Tensor,
            quant_weight_io: Tensor,
            quant_weight_hi: Tensor,
            quant_weight_hf: Tensor,
            quant_weight_hc: Tensor,
            quant_weight_ho: Tensor,
            quant_bias_input: Tensor,
            quant_bias_forget: Tensor,
            quant_bias_cell: Tensor,
            quant_bias_output: Tensor):
        # Input gate
        quant_ii_gate = F.linear(quant_input, quant_weight_ii)
        quant_hi_gate = F.linear(quant_hidden_state, quant_weight_hi)
        quant_input_gate = self.input_acc_quant(quant_ii_gate + quant_hi_gate + quant_bias_input)[0]
        quant_input_gate = self.input_sigmoid_quant(quant_input_gate)[0]
        # Forget gate
        if self.cifg:
            quant_ones = self.input_sigmoid_quant.tensor_quant(torch.ones_like(quant_input_gate))[0]
            # CIFG is defined as 1 - input_gate, in line with ONNXRuntime
            quant_forget_gate = quant_ones - quant_input_gate
        else:
            quant_if_gate = F.linear(quant_input, quant_weight_if)
            quant_hf_gate = F.linear(quant_hidden_state, quant_weight_hf)
            quant_forget_gate = self.forget_acc_quant(
                quant_if_gate + quant_hf_gate + quant_bias_forget)[0]
            quant_forget_gate = self.forget_sigmoid_quant(quant_forget_gate)[0]
        # Cell gate
        quant_ic_gate = F.linear(quant_input, quant_weight_ic)
        quant_hc_gate = F.linear(quant_hidden_state, quant_weight_hc)
        quant_cell_gate = self.cell_acc_quant(quant_ic_gate + quant_hc_gate + quant_bias_cell)[0]
        quant_cell_gate = self.cell_tanh_quant(quant_cell_gate)[0]
        # Output gate
        quant_io_gate = F.linear(quant_input, quant_weight_io)
        quant_ho_gate = F.linear(quant_hidden_state, quant_weight_ho)
        quant_out_gate = self.output_acc_quant(quant_io_gate + quant_ho_gate + quant_bias_output)[0]
        quant_out_gate = self.output_sigmoid_quant(quant_out_gate)[0]
        quant_forget_cell = self.cell_state_quant(quant_forget_gate * quant_cell_state)[0]
        quant_inp_cell = self.cell_state_quant(quant_input_gate * quant_cell_gate)[0]
        quant_cell_state_tuple = self.cell_state_quant(quant_forget_cell + quant_inp_cell)
        quant_hidden_state_tanh = self.hidden_state_tanh_quant(quant_cell_state_tuple[0])[0]
        quant_hidden_state = quant_out_gate * quant_hidden_state_tanh
        quant_hidden_state_tuple = self.output_quant(quant_hidden_state)
        return quant_hidden_state_tuple, quant_cell_state_tuple

    def forward(
            self,
            quant_input: Tensor,
            quant_hidden_state: Tensor,
            quant_cell_state: Tensor,
            quant_weight_ii: Tensor,
            quant_weight_if: Tensor,
            quant_weight_ic: Tensor,
            quant_weight_io: Tensor,
            quant_weight_hi: Tensor,
            quant_weight_hf: Tensor,
            quant_weight_hc: Tensor,
            quant_weight_ho: Tensor,
            quant_bias_input: Tensor,
            quant_bias_forget: Tensor,
            quant_bias_cell: Tensor,
            quant_bias_output: Tensor):
        if self.batch_first:
            seq_dim = 1
        else:
            seq_dim = 0
        quant_inputs = quant_input.unbind(seq_dim)
        end = len(quant_inputs)
        step = 1
        index = 0
        if self.reverse_input:
            index = end - 1
            step = -1
        quant_hidden_states = self.hidden_states_init()
        quant_cell_states = self.cell_states_init()
        for _ in range(end):
            quant_input = quant_inputs[index]
            quant_hidden_state_tuple, quant_cell_state_tuple = self.forward_iter(
                quant_input,
                quant_hidden_state,
                quant_cell_state,
                quant_weight_ii,
                quant_weight_if,
                quant_weight_ic,
                quant_weight_io,
                quant_weight_hi,
                quant_weight_hf,
                quant_weight_hc,
                quant_weight_ho,
                quant_bias_input,
                quant_bias_forget,
                quant_bias_cell,
                quant_bias_output)
            index = index + step
            quant_hidden_states += [quant_hidden_state_tuple]
            quant_hidden_state = quant_hidden_state_tuple[0]
            quant_cell_states += [quant_cell_state_tuple]
            quant_cell_state = quant_cell_state_tuple[0]
        return quant_hidden_states, quant_hidden_states[-1], quant_cell_states[-1]


class _QuantRNNLayer(QuantRecurrentLayerMixin, nn.Module):

    def __init__(
            self,
            input_size: int,
            hidden_size: int,
            bias: bool,
            batch_first: bool,
            weight_quant,
            bias_quant,
            io_quant,
            gate_acc_quant,
            reverse_input: bool,
            quantize_output_only: bool,
            shared_input_hidden_weights: bool,
            return_quant_tensor: bool,
            nonlinearity: str,
            dtype: Optional[torch.dtype],
            device: Optional[torch.device],
            input_weight: GateWeight = None,
            **kwargs):
        nn.Module.__init__(self)
        io_quant = QuantIdentity(io_quant, act_kwargs_prefix='io_', **kwargs)
        gate_acc_quant = QuantIdentity(
            gate_acc_quant, act_kwargs_prefix='gate_acc_quant_', **kwargs)
        if nonlinearity == 'tanh':
            act_fn = nn.Tanh()
        elif nonlinearity == 'relu':
            act_fn = nn.ReLU()
        else:
            raise RuntimeError(f"{nonlinearity} not supported.")
        cell = _QuantRNNCell(
            act_fn,
            gate_acc_quant.act_quant,
            io_quant.act_quant,
            reverse_input,
            batch_first,
            io_quant.act_quant.is_quant_enabled,
            fast_impl=False)
        QuantRecurrentLayerMixin.__init__(
            self,
            cell=cell,
            io_quant=io_quant.act_quant,
            input_size=input_size,
            hidden_size=hidden_size,
            reverse_input=reverse_input,
            quantize_output_only=quantize_output_only,
            shared_input_hidden_weights=shared_input_hidden_weights,
            return_quant_tensor=return_quant_tensor)
        self.gate_params = GateParams(
            input_size,
            hidden_size,
            bias,
            weight_quant,
            bias_quant,
            input_weight,
            dtype=dtype,
            device=device,
            **kwargs)
        self.reset_parameters()

    @property
    def weights_to_share(self):
        if self.shared_input_hidden_weights:
            return {'input_weight': self.gate_params.input_weight}
        else:
            return {}

    @property
    def quantizers_to_share(self):
        shared_quantizers = {'io_quant': self.io_quant}
        return shared_quantizers

    @property
    def fast_cell(self):
        if self._fast_cell is not None:
            return self._fast_cell
        else:
            # lazy late init to make sure the correct fused act quant proxy is captured
            # since on every sharing among layers at init time it is re-initialized
            self._fast_cell = _QuantRNNCell(
                self.cell.act_fn,
                self._wrap_act_proxy('gate_acc_quant'),
                self._wrap_act_proxy('output_quant'),
                self.cell.reverse_input,
                self.cell.batch_first,
                self.cell.output_quant.is_quant_enabled,
                fast_impl=True)
            if brevitas.config.JIT_ENABLED:
                self._fast_cell = torch.jit.script(self._fast_cell)
            return self._fast_cell

    def forward(self, inp, state):
        quant_input = self.maybe_quantize_input(inp)
        quant_weight_ih, quant_weight_hh, quant_bias = self.gate_params_fwd(
            self.gate_params, quant_input)
        quant_input_value = _unpack_quant_tensor(quant_input)
        if quant_bias is None:
            quant_bias = torch.tensor(0., device=quant_input_value.device)
        else:
            quant_bias = _unpack_quant_tensor(quant_bias)
        quant_state = self.maybe_quantize_state(quant_input_value, state, self.cell.output_quant)
        if self.export_mode:
            cell = self.export_handler
        elif self.fast_mode:
            cell = self.fast_cell
        else:
            cell = self.cell
        quant_outputs = cell(
            _unpack_quant_tensor(quant_input),
            _unpack_quant_tensor(quant_state),
            _unpack_quant_tensor(quant_weight_ih),
            _unpack_quant_tensor(quant_weight_hh),
            quant_bias)
        quant_output = self.pack_quant_outputs(quant_outputs)
        quant_state = self.pack_quant_state(quant_outputs[-1], self.cell.output_quant)
        return quant_output, quant_state

    def _load_from_state_dict(
            self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys,
            error_msgs):
        hs = self.hidden_size

        def bias():
            bias_name = f'{prefix}gate_params.bias'
            if not bias_name in state_dict.keys():
                state_dict[bias_name] = torch.zeros(hs)
            return state_dict[bias_name]

        def _set_weight(value, input_name):
            key = f'{prefix}gate_params.{input_name}_weight.weight'
            state_dict[key] = value

        set_input_weight = partial(_set_weight, input_name='input')
        set_hidden_weight = partial(_set_weight, input_name='hidden')

        for name, value in list(state_dict.items()):
            if prefix + 'bias_ih' in name or prefix + 'bias_hh' in name:
                bias().add_(value[:hs])
                del state_dict[name]
            elif prefix + 'weight_ih' in name:
                set_input_weight(value[:hs, :])
                del state_dict[name]
            elif prefix + 'weight_hh' in name:
                set_hidden_weight(value[:hs, :])
                del state_dict[name]

        super(_QuantRNNLayer, self)._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)


class _QuantLSTMLayer(QuantRecurrentLayerMixin, nn.Module):

    def __init__(
            self,
            input_size: int,
            hidden_size: int,
            bias: bool,
            batch_first: bool,
            weight_quant,
            bias_quant,
            io_quant,
            gate_acc_quant,
            sigmoid_quant,
            tanh_quant,
            cell_state_quant,
            reverse_input: bool,
            quantize_output_only: bool,
            cifg: bool,
            shared_input_hidden_weights: bool,
            shared_cell_state_quant: bool,
            shared_intra_layer_weight_quant: bool,
            shared_intra_layer_gate_acc_quant: bool,
            dtype: Optional[torch.dtype],
            device: Optional[torch.device],
            return_quant_tensor: bool,
            input_input_weight: GateWeight = None,
            input_forget_weight: GateWeight = None,
            input_cell_weight: GateWeight = None,
            input_output_weight: GateWeight = None,
            **kwargs):
        nn.Module.__init__(self)
        io_quant = QuantIdentity(io_quant, act_kwargs_prefix='io_', **kwargs)
        cell_state_quant = QuantIdentity(
            cell_state_quant, act_kwargs_prefix='cell_state_', **kwargs)

        # Quantizers for the output accumulator of each gate
        input_acc_quant = QuantIdentity(gate_acc_quant, act_kwargs_prefix='gate_acc_', **kwargs)
        if shared_intra_layer_gate_acc_quant:
            forget_acc_quant = input_acc_quant
            cell_acc_quant = input_acc_quant
            output_acc_quant = input_acc_quant
        else:
            cell_acc_quant = QuantIdentity(gate_acc_quant, act_kwargs_prefix='gate_acc_', **kwargs)
            output_acc_quant = QuantIdentity(
                gate_acc_quant, act_kwargs_prefix='gate_acc_', **kwargs)
            if cifg:
                # Avoid dealing with None and set it to the input one
                forget_acc_quant = input_acc_quant
            else:
                forget_acc_quant = QuantIdentity(
                    gate_acc_quant, act_kwargs_prefix='gate_acc_', **kwargs)

        # Internal quantized activations
        input_sigmoid_quant = QuantSigmoid(sigmoid_quant, act_kwargs_prefix='sigmoid_', **kwargs)
        cell_tanh_quant = QuantTanh(tanh_quant, act_kwargs_prefix='tanh_', **kwargs)
        output_sigmoid_quant = QuantSigmoid(sigmoid_quant, act_kwargs_prefix='sigmoid_', **kwargs)
        hidden_state_tanh_quant = QuantTanh(tanh_quant, act_kwargs_prefix='tanh_', **kwargs)
        if cifg:
            # Avoid dealing with None and set it to the input one
            forget_sigmoid_quant = input_sigmoid_quant
        else:
            forget_sigmoid_quant = QuantSigmoid(
                sigmoid_quant, act_kwargs_prefix='sigmoid_', **kwargs)

        cell = _QuantLSTMCell(
            output_quant=io_quant.act_quant,
            cell_state_quant=cell_state_quant.act_quant,
            input_acc_quant=input_acc_quant.act_quant,
            forget_acc_quant=forget_acc_quant.act_quant,
            cell_acc_quant=cell_acc_quant.act_quant,
            output_acc_quant=output_acc_quant.act_quant,
            input_sigmoid_quant=input_sigmoid_quant.act_quant,
            forget_sigmoid_quant=forget_sigmoid_quant.act_quant,
            cell_tanh_quant=cell_tanh_quant.act_quant,
            output_sigmoid_quant=output_sigmoid_quant.act_quant,
            hidden_state_tanh_quant=hidden_state_tanh_quant.act_quant,
            reverse_input=reverse_input,
            batch_first=batch_first,
            cifg=cifg,
            output_quant_enabled=io_quant.act_quant.is_quant_enabled,
            cell_state_quant_enabled=cell_state_quant.act_quant.is_quant_enabled,
            fast_impl=False)
        QuantRecurrentLayerMixin.__init__(
            self,
            cell=cell,
            io_quant=io_quant.act_quant,
            input_size=input_size,
            hidden_size=hidden_size,
            reverse_input=reverse_input,
            quantize_output_only=quantize_output_only,
            shared_input_hidden_weights=shared_input_hidden_weights,
            return_quant_tensor=return_quant_tensor)

        self.input_gate_params = GateParams(
            input_size,
            hidden_size,
            bias,
            weight_quant,
            bias_quant,
            input_forget_weight,
            dtype=dtype,
            device=device,
            **kwargs)
        if shared_intra_layer_weight_quant:
            # Share the input-to-hidden input weight quantizer, which is also shared with hidden-to-hidden
            weight_quant = self.input_gate_params.input_weight.weight_quant
        if cifg:
            self.forget_gate_params = None
        else:
            self.forget_gate_params = GateParams(
                input_size,
                hidden_size,
                bias,
                weight_quant,
                bias_quant,
                input_input_weight,
                dtype=dtype,
                device=device,
                **kwargs)
        self.cell_gate_params = GateParams(
            input_size,
            hidden_size,
            bias,
            weight_quant,
            bias_quant,
            input_cell_weight,
            dtype=dtype,
            device=device,
            **kwargs)
        self.output_gate_params = GateParams(
            input_size,
            hidden_size,
            bias,
            weight_quant,
            bias_quant,
            input_output_weight,
            dtype=dtype,
            device=device,
            **kwargs)
        self.shared_cell_state_quant = shared_cell_state_quant
        self.cifg = cifg
        self.reset_parameters()

    @property
    def weights_to_share(self):
        if self.shared_input_hidden_weights:
            out = {
                'input_input_weight': self.input_gate_params.input_weight,
                'input_cell_weight': self.cell_gate_params.input_weight,
                'input_output_weight': self.output_gate_params.input_weight}
            if not self.cifg:
                out['input_forget_weight'] = self.forget_gate_params.input_weight
            return out
        else:
            return {}

    @property
    def quantizers_to_share(self):
        shared_quantizers = {'io_quant': self.io_quant}
        if self.shared_cell_state_quant:
            shared_quantizers['cell_state_quant'] = self.cell.cell_state_quant
        return shared_quantizers

    @property
    def fast_cell(self):
        if self._fast_cell is not None:
            return self._fast_cell
        else:
            # lazy late init to make sure the correct fused act quant proxy is captured
            # since on every sharing among layers at init time it is re-initialized
            self._fast_cell = _QuantLSTMCell(
                # Wrap a None or act_fn only proxy to still return a tuple
                # whenever quantization is disabled
                output_quant=self._wrap_act_proxy('output_quant'),
                cell_state_quant=self._wrap_act_proxy('cell_state_quant'),
                input_acc_quant=self._wrap_act_proxy('input_acc_quant'),
                forget_acc_quant=self._wrap_act_proxy('forget_acc_quant'),
                cell_acc_quant=self._wrap_act_proxy('cell_acc_quant'),
                output_acc_quant=self._wrap_act_proxy('output_acc_quant'),
                input_sigmoid_quant=self._wrap_act_proxy('input_sigmoid_quant'),
                forget_sigmoid_quant=self._wrap_act_proxy('forget_sigmoid_quant'),
                cell_tanh_quant=self._wrap_act_proxy('cell_tanh_quant'),
                output_sigmoid_quant=self._wrap_act_proxy('output_sigmoid_quant'),
                hidden_state_tanh_quant=self._wrap_act_proxy('hidden_state_tanh_quant'),
                reverse_input=self.cell.reverse_input,
                batch_first=self.cell.batch_first,
                cifg=self.cell.cifg,
                output_quant_enabled=self.cell.output_quant.is_quant_enabled,
                cell_state_quant_enabled=self.cell.cell_state_quant.is_quant_enabled,
                fast_impl=True)
            if brevitas.config.JIT_ENABLED:
                self._fast_cell = torch.jit.script(self._fast_cell)
            return self._fast_cell

    def forward(self, inp, hidden_state, cell_state):
        quant_input = self.maybe_quantize_input(inp)
        quant_input_value = _unpack_quant_tensor(quant_input)
        quant_weight_ii, quant_weight_hi, quant_bias_input = self.gate_params_fwd(
            self.input_gate_params, quant_input)
        quant_weight_ic, quant_weight_hc, quant_bias_cell = self.gate_params_fwd(
            self.cell_gate_params, quant_input)
        quant_weight_io, quant_weight_ho, quant_bias_output = self.gate_params_fwd(
            self.output_gate_params, quant_input)
        if self.cifg:
            # Avoid dealing with None and set it the same as the forget one
            quant_weight_if, quant_weight_hf, quant_bias_forget = self.gate_params_fwd(
                self.input_gate_params, quant_input)
        else:
            quant_weight_if, quant_weight_hf, quant_bias_forget = self.gate_params_fwd(
                self.forget_gate_params, quant_input)
        # Handle None bias by setting it 0.
        if quant_bias_input is None:
            quant_bias_input = torch.tensor(0., device=quant_input_value.device)
        else:
            quant_bias_input = _unpack_quant_tensor(quant_bias_input)
        if quant_bias_forget is None:
            quant_bias_forget = torch.tensor(0., device=quant_input_value.device)
        else:
            quant_bias_forget = _unpack_quant_tensor(quant_bias_forget)
        if quant_bias_cell is None:
            quant_bias_cell = torch.tensor(0., device=quant_input_value.device)
        else:
            quant_bias_cell = _unpack_quant_tensor(quant_bias_cell)
        if quant_bias_output is None:
            quant_bias_output = torch.tensor(0., device=quant_input_value.device)
        else:
            quant_bias_output = _unpack_quant_tensor(quant_bias_output)
        quant_hidden_state = self.maybe_quantize_state(
            quant_input_value, hidden_state, self.cell.output_quant)
        quant_cell_state = self.maybe_quantize_state(
            quant_input_value, cell_state, self.cell.cell_state_quant)
        # Pick cell impl
        if self.export_mode:
            cell = self.export_handler
        elif self.fast_mode:
            cell = self.fast_cell
        else:
            cell = self.cell
        quant_outputs, quant_hidden_state, quant_cell_state = cell(
            quant_input_value,
            _unpack_quant_tensor(quant_hidden_state),
            _unpack_quant_tensor(quant_cell_state),
            quant_weight_ii=_unpack_quant_tensor(quant_weight_ii),
            quant_weight_if=_unpack_quant_tensor(quant_weight_if),
            quant_weight_ic=_unpack_quant_tensor(quant_weight_ic),
            quant_weight_io=_unpack_quant_tensor(quant_weight_io),
            quant_weight_hi=_unpack_quant_tensor(quant_weight_hi),
            quant_weight_hf=_unpack_quant_tensor(quant_weight_hf),
            quant_weight_hc=_unpack_quant_tensor(quant_weight_hc),
            quant_weight_ho=_unpack_quant_tensor(quant_weight_ho),
            quant_bias_input=quant_bias_input,
            quant_bias_forget=quant_bias_forget,
            quant_bias_cell=quant_bias_cell,
            quant_bias_output=quant_bias_output)
        quant_outputs = self.pack_quant_outputs(quant_outputs)
        quant_hidden_state = self.pack_quant_state(quant_hidden_state, self.cell.output_quant)
        quant_cell_state = self.pack_quant_state(quant_cell_state, self.cell.cell_state_quant)
        return quant_outputs, quant_hidden_state, quant_cell_state

    def _load_from_state_dict(
            self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys,
            error_msgs):
        hs = self.hidden_size

        def bias(gate_name):
            bias_name = f'{prefix}{gate_name}_gate_params.bias'
            if not bias_name in state_dict.keys():
                state_dict[bias_name] = torch.zeros(hs)
            return state_dict[bias_name]

        def _set_weight(gate_name, value, input_name):
            key = f'{prefix}{gate_name}_gate_params.{input_name}_weight.weight'
            state_dict[key] = value

        set_input_weight = partial(_set_weight, input_name='input')
        set_hidden_weight = partial(_set_weight, input_name='hidden')

        for name, value in list(state_dict.items()):
            if prefix + 'bias_ih' in name or prefix + 'bias_hh' in name:
                bias('input').add_(value[:hs])
                bias('forget').add_(value[hs:hs * 2])
                bias('cell').add_(value[2 * hs:hs * 3])
                bias('output').add_(value[3 * hs:])
                del state_dict[name]
            elif prefix + 'weight_ih' in name:
                set_input_weight('input', value[:hs, :])
                set_input_weight('forget', value[hs:hs * 2, :])
                set_input_weight('cell', value[2 * hs:hs * 3, :])
                set_input_weight('output', value[3 * hs:, :])
                del state_dict[name]
            elif prefix + 'weight_hh' in name:
                set_hidden_weight('input', value[:hs, :])
                set_hidden_weight('forget', value[hs:hs * 2, :])
                set_hidden_weight('cell', value[2 * hs:hs * 3, :])
                set_hidden_weight('output', value[3 * hs:, :])
                del state_dict[name]

        super(_QuantLSTMLayer, self)._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)


class QuantRecurrentStackBase(nn.Module):

    def __init__(
            self,
            layer_impl,
            input_size: int,
            hidden_size: int,
            num_layers: int,
            bidirectional: bool,
            io_quant,
            shared_input_hidden_weights: bool,
            dtype: Optional[torch.dtype],
            device: Optional[torch.device],
            return_quant_tensor: bool,
            **kwargs):
        super(QuantRecurrentStackBase, self).__init__()
        if shared_input_hidden_weights and not bidirectional:
            raise RuntimeError("Shared input-hidden weights requires bidirectional=True.")
        if return_quant_tensor and io_quant is None:
            raise RuntimeError("return_quant_tensor=True requires io_quant != None.")

        self.num_directions = 2 if bidirectional else 1
        self.num_layers = num_layers
        layers = []
        # Add io_quant to kwargs. This allows easy overwriting during sharing
        kwargs['io_quant'] = io_quant
        for layer in range(num_layers):
            layer_input_size = input_size if layer == 0 else hidden_size * self.num_directions
            quantize_output_only = bool(layer)
            # return_quant_tensor is required for bias quantization of internal layers
            layer_return_quant_tensor = return_quant_tensor or layer < num_layers - 1
            directions = []
            left_to_right = layer_impl(
                input_size=layer_input_size,
                hidden_size=hidden_size,
                reverse_input=False,
                quantize_output_only=quantize_output_only,
                shared_input_hidden_weights=shared_input_hidden_weights,
                dtype=dtype,
                device=device,
                return_quant_tensor=layer_return_quant_tensor,
                **kwargs)
            directions.append(left_to_right)
            # Update kwargs with shared quantizers. Overwrite io_quant and any
            # other quantizer that should be shared. The quantizers of the
            # first left-to-right layer are shared to all directions and layers
            kwargs.update(**left_to_right.quantizers_to_share)
            if bidirectional:
                shared_weights = left_to_right.weights_to_share
                right_to_left = layer_impl(
                    input_size=layer_input_size,
                    hidden_size=hidden_size,
                    reverse_input=True,
                    quantize_output_only=quantize_output_only,
                    shared_input_hidden_weights=shared_input_hidden_weights,
                    dtype=dtype,
                    device=device,
                    return_quant_tensor=layer_return_quant_tensor,
                    **shared_weights,
                    **kwargs)
                directions.append(right_to_left)
            layers.append(nn.ModuleList(directions))
        self.layers = nn.ModuleList(layers)

    def forward(self, inp, hx=None):
        output_states = []
        for l, layer in enumerate(self.layers):
            dir_outputs, dir_states = [], []
            for d, direction in enumerate(layer):
                layer_state = hx[2 * l + d] if hx is not None else hx
                out, out_state = direction(inp, layer_state)
                dir_outputs += [out]
                dir_states += [out_state]
            if len(dir_outputs) > 1:
                out = torch.cat(dir_outputs, dim=-1)
                output_states += [torch.cat(dir_states, dim=0)]
            else:
                out = dir_outputs[0]
                output_states += [dir_states[0]]
            inp = out
        if len(output_states) > 1:
            output_states = torch.cat(output_states, dim=0)
        else:
            output_states = output_states[0]
        return out, output_states

    def _load_from_state_dict(
            self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys,
            error_msgs):
        for name, value in list(state_dict.items()):
            for index in range(len(self.layers)):
                layer_name = f'_l{index}'
                reverse_layer_name = layer_name + '_reverse'
                if reverse_layer_name in name:
                    param_name = name[len(prefix):-len(reverse_layer_name)]
                    state_dict[f'{prefix}layers.{index}.1.{param_name}'] = value
                    del state_dict[name]
                elif layer_name in name:
                    param_name = name[len(prefix):-len(layer_name)]
                    state_dict[f'{prefix}layers.{index}.0.{param_name}'] = value
                    del state_dict[name]
        super(QuantRecurrentStackBase, self)._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)


class QuantRNN(QuantRecurrentStackBase):

    def __init__(
            self,
            input_size: int,
            hidden_size: int,
            num_layers: int = 1,
            nonlinearity: str = 'tanh',
            bias: Optional[bool] = True,
            batch_first: bool = False,
            bidirectional: bool = False,
            weight_quant=Int8WeightPerTensorFloat,
            bias_quant=Int32Bias,
            io_quant=Int8ActPerTensorFloat,
            gate_acc_quant=Int8ActPerTensorFloat,
            shared_input_hidden_weights=False,
            return_quant_tensor: bool = False,
            dtype: Optional[torch.dtype] = None,
            device: Optional[torch.device] = None,
            **kwargs):
        super(QuantRNN, self).__init__(
            layer_impl=_QuantRNNLayer,
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            nonlinearity=nonlinearity,
            bias=bias,
            batch_first=batch_first,
            bidirectional=bidirectional,
            weight_quant=weight_quant,
            bias_quant=bias_quant,
            io_quant=io_quant,
            gate_acc_quant=gate_acc_quant,
            shared_input_hidden_weights=shared_input_hidden_weights,
            return_quant_tensor=return_quant_tensor,
            dtype=dtype,
            device=device,
            **kwargs)


class QuantLSTM(QuantRecurrentStackBase):

    def __init__(
            self,
            input_size: int,
            hidden_size: int,
            num_layers: int = 1,
            bias: Optional[bool] = True,
            batch_first: bool = False,
            bidirectional: bool = False,
            weight_quant=Int8WeightPerTensorFloat,
            bias_quant=Int32Bias,
            io_quant=Int8ActPerTensorFloat,
            gate_acc_quant=Int8ActPerTensorFloat,
            sigmoid_quant=Uint8ActPerTensorFloat,
            tanh_quant=Int8ActPerTensorFloat,
            cell_state_quant=Int8ActPerTensorFloat,
            coupled_input_forget_gates: bool = False,
            cat_output_cell_states=True,
            shared_input_hidden_weights=False,
            shared_intra_layer_weight_quant=False,
            shared_intra_layer_gate_acc_quant=False,
            shared_cell_state_quant=True,
            return_quant_tensor: bool = False,
            device: Optional[torch.device] = None,
            dtype: Optional[torch.dtype] = None,
            **kwargs):
        super(QuantLSTM, self).__init__(
            layer_impl=_QuantLSTMLayer,
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            bias=bias,
            batch_first=batch_first,
            bidirectional=bidirectional,
            weight_quant=weight_quant,
            bias_quant=bias_quant,
            io_quant=io_quant,
            gate_acc_quant=gate_acc_quant,
            sigmoid_quant=sigmoid_quant,
            tanh_quant=tanh_quant,
            cell_state_quant=cell_state_quant,
            cifg=coupled_input_forget_gates,
            shared_input_hidden_weights=shared_input_hidden_weights,
            shared_intra_layer_weight_quant=shared_intra_layer_weight_quant,
            shared_intra_layer_gate_acc_quant=shared_intra_layer_gate_acc_quant,
            shared_cell_state_quant=shared_cell_state_quant,
            return_quant_tensor=return_quant_tensor,
            dtype=dtype,
            device=device,
            **kwargs)
        if cat_output_cell_states and cell_state_quant is not None and not shared_cell_state_quant:
            raise RuntimeError("Concatenating cell states requires shared cell quantizers.")
        if return_quant_tensor and cell_state_quant is None:
            raise RuntimeError("return_quant_tensor=True requires cell_state_quant != None.")
        self.cat_output_cell_states = cat_output_cell_states

    def forward(self, inp, hx=None, cx=None):
        output_hidden_states, output_cell_states = [], []
        for l, layer in enumerate(self.layers):
            dir_outputs, dir_hidden_states, dir_cell_states = [], [], []
            for d, direction in enumerate(layer):
                layer_hidden_state = hx[2 * l + d] if hx is not None else hx
                layer_cell_state = cx[2 * l + d] if cx is not None else cx
                out, out_hidden_state, out_cell_state = direction(inp, layer_hidden_state, layer_cell_state)
                dir_outputs += [out]
                dir_hidden_states += [out_hidden_state]
                dir_cell_states += [out_cell_state]
            if len(dir_outputs) > 1:
                out = torch.cat(dir_outputs, dim=-1)
                output_hidden_states += [torch.cat(dir_hidden_states, dim=0)]
                if self.cat_output_cell_states:
                    output_cell_states += [torch.cat(dir_cell_states, dim=0)]
                else:
                    output_cell_states.extend(dir_cell_states)
            else:
                out = dir_outputs[0]
                output_hidden_states += [dir_hidden_states[0]]
                if self.cat_output_cell_states:
                    output_cell_states += [dir_cell_states[0]]
                else:
                    output_cell_states.extend(dir_cell_states)
            inp = out
        if len(output_hidden_states) > 1:
            output_hidden_states = torch.cat(output_hidden_states, dim=0)
            if self.cat_output_cell_states:
                output_cell_states = torch.cat(output_cell_states, dim=0)
        else:
            output_hidden_states = output_hidden_states[0]
            if self.cat_output_cell_states:
                output_cell_states = output_cell_states[0]
        return out, (output_hidden_states, output_cell_states)


class _QuantGRUCell(nn.Module):
    """
    Quantised analogue of torch.nn.GRUCell, implemented in the same style as
    `_QuantRNNCell` / `_QuantLSTMCell` so it can be scripted and ‘fast‑swapped’.

    The public signature matches torch.nn.GRUCell **except** that all tensors
    are already quantised (`QuantTensor` stripped to `.tensor` before maths).
    """

    __constants__ = ['reverse_input', 'batch_first']

    def __init__(
        self,
        output_quant: nn.Module,
        reset_acc_quant: nn.Module,
        update_acc_quant: nn.Module,
        new_acc_quant: nn.Module,
        sigmoid_quant: nn.Module,
        tanh_quant: nn.Module,
        reverse_input: bool,
        batch_first: bool,
        output_quant_enabled: bool,
        fast_impl: bool,
    ):
        super().__init__()
        self.output_quant = output_quant
        self.reset_acc_quant = reset_acc_quant
        self.update_acc_quant = update_acc_quant
        self.new_acc_quant = new_acc_quant
        self.sigmoid_quant = sigmoid_quant
        self.tanh_quant = tanh_quant
        self.reverse_input = reverse_input
        self.batch_first = batch_first
        self.hidden_states_init = _QuantStatesInit(fast_impl, output_quant_enabled)

    # one time‑step ---------------------------------------------------------
    def forward_iter(
        self,
        q_in: Tensor,
        q_h: Tensor,
        w_ir: Tensor, w_iz: Tensor, w_in: Tensor,
        w_hr: Tensor, w_hz: Tensor, w_hn: Tensor,
        b_ir: Tensor, b_iz: Tensor, b_in: Tensor,
        b_hr: Tensor, b_hz: Tensor, b_hn: Tensor,
    ):
        # ------------------------------------------------------------------ reset
        r_i = F.linear(q_in, w_ir) + b_ir
        r_h = F.linear(q_h,  w_hr) + b_hr
        q_r = self.reset_acc_quant(r_i + r_h)[0]
        q_r = self.sigmoid_quant(q_r)[0]               # r_t

        # ----------------------------------------------------------------- update
        z_i = F.linear(q_in, w_iz) + b_iz
        z_h = F.linear(q_h,  w_hz) + b_hz
        q_z = self.update_acc_quant(z_i + z_h)[0]
        q_z = self.sigmoid_quant(q_z)[0]               # z_t

        # ------------------------------------------------------------ new / candidate
        n_i = F.linear(q_in, w_in) + b_in
        n_h = F.linear(q_h,  w_hn) + b_hn
        q_n_pre = n_i + q_r * n_h                      # b_hn is *inside* Hadamard
        q_n = self.new_acc_quant(q_n_pre)[0]
        q_n = self.tanh_quant(q_n)[0]                  # ñ_t

        # --------------------------------------------------------------- hidden upd
        q_h_next = q_z * q_h + (1.0 - q_z) * q_n       # final h_t
        q_h_tuple = self.output_quant(q_h_next)
        return q_h_tuple

    # whole sequence --------------------------------------------------------
    def forward(
        self,
        q_in: Tensor,              # (T,B,F) or (B,T,F)
        q_h0: Tensor,              # (B,H)
        w_ir: Tensor, w_iz: Tensor, w_in: Tensor,
        w_hr: Tensor, w_hz: Tensor, w_hn: Tensor,
        b_ir: Tensor, b_iz: Tensor, b_in: Tensor,
        b_hr: Tensor, b_hz: Tensor, b_hn: Tensor,
    ):
        if self.batch_first:
            inputs = q_in.unbind(1)
        else:
            inputs = q_in.unbind(0)

        idx, step = (len(inputs) - 1, -1) if self.reverse_input else (0, 1)
        q_h = q_h0
        q_outputs = self.hidden_states_init()

        for _ in range(len(inputs)):
            q_h_tuple = self.forward_iter(
                inputs[idx], q_h,
                w_ir, w_iz, w_in,
                w_hr, w_hz, w_hn,
                b_ir, b_iz, b_in,
                b_hr, b_hz, b_hn,
            )
            idx += step
            q_outputs += [q_h_tuple]
            q_h = q_h_tuple[0]        # unwrap QuantTensor → Tensor

        return q_outputs, q_outputs[-1]
# ---------------------------------------------------------------------------

class _QuantGRULayer(QuantRecurrentLayerMixin, nn.Module):
    """
    One bidirectional GRU layer (three gates).  Mirrors `_QuantLSTMLayer`.
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        bias: bool,
        batch_first: bool,
        weight_quant,
        bias_quant,
        io_quant,
        gate_acc_quant,
        sigmoid_quant,
        tanh_quant,
        reverse_input: bool,
        quantize_output_only: bool,
        shared_input_hidden_weights: bool,
        shared_intra_layer_weight_quant: bool,
        shared_intra_layer_gate_acc_quant: bool,
        dtype: Optional[torch.dtype],
        device: Optional[torch.device],
        return_quant_tensor: bool,
        input_reset_weight: GateWeight = None,
        input_update_weight: GateWeight = None,
        input_new_weight: GateWeight = None,
        **kwargs,
    ):
        nn.Module.__init__(self)

        # ------------------------------------------------------------------
        #  Quantisers
        # ------------------------------------------------------------------
        io_quant = QuantIdentity(io_quant, act_kwargs_prefix='io_', **kwargs)

        # accumulator quantisation for each gate
        reset_acc_q = QuantIdentity(gate_acc_quant, act_kwargs_prefix='gate_acc_', **kwargs)
        if shared_intra_layer_gate_acc_quant:
            update_acc_q = reset_acc_q
            new_acc_q    = reset_acc_q
        else:
            update_acc_q = QuantIdentity(gate_acc_quant, act_kwargs_prefix='gate_acc_', **kwargs)
            new_acc_q    = QuantIdentity(gate_acc_quant, act_kwargs_prefix='gate_acc_', **kwargs)

        # internal activation quantisers
        sig_q = QuantSigmoid(sigmoid_quant, act_kwargs_prefix='sigmoid_', **kwargs)
        tan_q = QuantTanh   (tanh_quant,   act_kwargs_prefix='tanh_',   **kwargs)

        # ------------------------------------------------------------------
        #  Cell
        # ------------------------------------------------------------------
        cell = _QuantGRUCell(
            output_quant      = io_quant.act_quant,
            reset_acc_quant   = reset_acc_q.act_quant,
            update_acc_quant  = update_acc_q.act_quant,
            new_acc_quant     = new_acc_q.act_quant,
            sigmoid_quant     = sig_q.act_quant,
            tanh_quant        = tan_q.act_quant,
            reverse_input     = reverse_input,
            batch_first       = batch_first,
            output_quant_enabled = io_quant.act_quant.is_quant_enabled,
            fast_impl         = False,
        )

        QuantRecurrentLayerMixin.__init__(
            self,
            cell=cell,
            io_quant=io_quant.act_quant,
            input_size=input_size,
            hidden_size=hidden_size,
            reverse_input=reverse_input,
            quantize_output_only=quantize_output_only,
            shared_input_hidden_weights=shared_input_hidden_weights,
            return_quant_tensor=return_quant_tensor,
        )

        # ------------------------------------------------------------------
        #  Per‑gate parameters
        # ------------------------------------------------------------------
        self.reset_gate_params = GateParams(
            input_size, hidden_size,
            bias,
            weight_quant, bias_quant,
            input_reset_weight,
            dtype=dtype, device=device, two_bias=True, **kwargs)
        
        if shared_intra_layer_weight_quant:
            # If requested, share weights for all gates
            weight_quant = self.reset_gate_params.input_weight.weight_quant

        self.update_gate_params = GateParams(
            input_size, hidden_size,
            bias,
            weight_quant, bias_quant,
            input_update_weight,
            dtype=dtype, device=device, two_bias=True, **kwargs)

        self.new_gate_params = GateParams(
            input_size, hidden_size,
            bias,
            weight_quant, bias_quant,
            input_new_weight,
            dtype=dtype, device=device, two_bias=True, **kwargs)

        if shared_input_hidden_weights:
            # If requested to share gate weights, copy weights from input to hidden
            for gate in [self.reset_gate_params, self.update_gate_params, self.new_gate_params]:
                gate.hidden_weight = gate.input_weight

        self.shared_intra_layer_gate_acc_quant = shared_intra_layer_gate_acc_quant
        self.reset_parameters() 

    # ----------------------------------------------------------------------
    #  Sharing helpers
    # ----------------------------------------------------------------------
    @property
    def weights_to_share(self):
        if self.shared_input_hidden_weights:
            return {
                'input_reset_weight' : self.reset_gate_params.input_weight,
                'input_update_weight': self.update_gate_params.input_weight,
                'input_new_weight'   : self.new_gate_params.input_weight,
            }
        return {}

    @property
    def quantizers_to_share(self):
        q = {'io_quant': self.io_quant}
        if self.shared_intra_layer_gate_acc_quant:
            q['reset_acc_quant']  = self.cell.reset_acc_quant
            q['update_acc_quant'] = self.cell.update_acc_quant
            q['new_acc_quant']    = self.cell.new_acc_quant
        return q

    @property
    def fast_cell(self):
        # Lazy instantiation as done in LSTM/RNN implementations
        if self._fast_cell is not None:
            return self._fast_cell
        self._fast_cell = _QuantGRUCell(
            output_quant=self._wrap_act_proxy('output_quant'),
            reset_acc_quant=self._wrap_act_proxy('reset_acc_quant'),
            update_acc_quant=self._wrap_act_proxy('update_acc_quant'),
            new_acc_quant=self._wrap_act_proxy('new_acc_quant'),
            sigmoid_quant=self._wrap_act_proxy('sigmoid_quant'),
            tanh_quant   =self._wrap_act_proxy('tanh_quant'),
            reverse_input=self.cell.reverse_input,
            batch_first  =self.cell.batch_first,
            output_quant_enabled=self.cell.output_quant.is_quant_enabled,
            fast_impl=True)
        if brevitas.config.JIT_ENABLED:
            self._fast_cell = torch.jit.script(self._fast_cell)
        return self._fast_cell

    # ----------------------------------------------------------------------
    #  Forward
    # ----------------------------------------------------------------------
    def forward(self, inp, state):
        q_in = self.maybe_quantize_input(inp)                # QuantTensor | Tensor
        q_in_val = _unpack_quant_tensor(q_in)

        # --- fetch quantised weights + biases -----------------------------
        w_ir, w_hr, b_ir_tuple, b_hr_tuple = self.gate_params_fwd(self.reset_gate_params,  q_in, two_bias=True)
        w_iz, w_hz, b_iz_tuple, b_hz_tuple = self.gate_params_fwd(self.update_gate_params, q_in, two_bias=True)
        w_in, w_hn, b_in_tuple, b_hn_tuple = self.gate_params_fwd(self.new_gate_params,    q_in, two_bias=True)

        # Unpack biases or zero them out if absent
        device = q_in_val.device
        b_ir = _unpack_quant_tensor(b_ir_tuple) if b_ir_tuple is not None else torch.tensor(0., device=device)
        b_iz = _unpack_quant_tensor(b_iz_tuple) if b_iz_tuple is not None else torch.tensor(0., device=device)
        b_in = _unpack_quant_tensor(b_in_tuple) if b_in_tuple is not None else torch.tensor(0., device=device)
        b_hr = _unpack_quant_tensor(b_hr_tuple) if b_hr_tuple is not None else torch.tensor(0., device=device)
        b_hz = _unpack_quant_tensor(b_hz_tuple) if b_hz_tuple is not None else torch.tensor(0., device=device)
        b_hn = _unpack_quant_tensor(b_hn_tuple) if b_hn_tuple is not None else torch.tensor(0., device=device)

        # hidden state -----------------------------------------------------
        q_h = self.maybe_quantize_state(q_in_val, state, self.cell.output_quant)

        # select cell implementation --------------------------------------
        cell = self.export_handler if self.export_mode else (
               self.fast_cell      if self.fast_mode   else self.cell)

        cell_out = cell(
            q_in_val,
            _unpack_quant_tensor(q_h),
            _unpack_quant_tensor(w_ir), _unpack_quant_tensor(w_iz), _unpack_quant_tensor(w_in),
            _unpack_quant_tensor(w_hr), _unpack_quant_tensor(w_hz), _unpack_quant_tensor(w_hn),
            b_ir, b_iz, b_in,
            b_hr, b_hz, b_hn)
            
        if self.export_mode:
            q_out_seq, q_h_n = cell_out
        else:
            q_out_seq = cell_out[0]
            q_h_n = cell_out[1]

        q_out = self.pack_quant_outputs(q_out_seq)
        q_h_n = self.pack_quant_state(q_h_n, self.cell.output_quant)
        return q_out, q_h_n


class QuantGRU(QuantRecurrentStackBase):
    """
    Quantised GRU (multi‑layer, (bi)directional, optional sharings…),
    that behaves like `torch.nn.GRU`, but every linear / non‑linear
    operation is Brevitas‑aware and thus tracked in the quantisation graph.
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_layers: int                   = 1,
        bias: Optional[bool]              = True,
        batch_first: bool                 = False,
        bidirectional: bool               = False,
        weight_quant                      = Int8WeightPerTensorFloat,
        bias_quant                        = Int32Bias,
        io_quant                          = Int8ActPerTensorFloat,
        gate_acc_quant                    = Int8ActPerTensorFloat,
        sigmoid_quant                     = Uint8ActPerTensorFloat,
        tanh_quant                        = Int8ActPerTensorFloat,
        shared_input_hidden_weights: bool = False,
        shared_intra_layer_weight_quant: bool = False,
        shared_intra_layer_gate_acc_quant: bool = False,
        return_quant_tensor: bool         = False,
        dtype: Optional[torch.dtype]      = None,
        device: Optional[torch.device]    = None,
        **kwargs,
    ):
        super().__init__(
            layer_impl=_QuantGRULayer,
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            bias=bias,
            batch_first=batch_first,
            bidirectional=bidirectional,
            weight_quant=weight_quant,
            bias_quant=bias_quant,
            io_quant=io_quant,
            gate_acc_quant=gate_acc_quant,
            sigmoid_quant=sigmoid_quant,
            tanh_quant=tanh_quant,
            shared_input_hidden_weights=shared_input_hidden_weights,
            shared_intra_layer_weight_quant=shared_intra_layer_weight_quant,
            shared_intra_layer_gate_acc_quant=shared_intra_layer_gate_acc_quant,
            return_quant_tensor=return_quant_tensor,
            dtype=dtype,
            device=device,
            **kwargs,
        )


# -------------------------------------------------------------------------
#  Quantised minGRU
# -------------------------------------------------------------------------



def _heinsen_associative_scan_log(log_coeffs: Tensor,
                                  log_values: Tensor) -> Tensor:
    """
    Same associative scan as in the reference implementation,
    but kept *outside* the torch-scripted cell because it uses
    `Tensor.logcumsumexp`, which TorchScript already supports.
    """
    a_star = log_coeffs.cumsum(dim=1)
    log_h0_plus_b_star = (log_values - a_star).logcumsumexp(dim=1)
    return (a_star + log_h0_plus_b_star).exp()


# =======================================================================
#  Cell (single direction, one time-step helper + sequence helper)
# =======================================================================

class _QuantMinGRUCell(nn.Module):
    """
    Minimal GRU cell with quantisation hooks.

    ─ input projection:  x  →  [ h̃ ‖ gate ]
    ─ hidden state is *positive* (enforced by g(·) ≥ 0)
    ─ “prev_hidden” is optional (default = 0).  No hidden-to-hidden matmul.
    """

    __constants__ = ['batch_first', 'reverse_input', 'fast_impl', 'parallel']

    def __init__(
        self,
        input_size:        int,
        hidden_size:       int,
        weight_quant,
        bias_quant,
        io_quant,
        gate_acc_quant,
        sigmoid_quant,
        batch_first:       bool,
        reverse_input:     bool,
        return_quant:      bool,
        parallel:          bool,
        fast_impl:         bool,
        dtype: torch.dtype,
        device: torch.device,
        output_quant_enabled: bool | None = None,
        **kwargs
    ):
        super().__init__()

        # self.in_proj is not instantiated here. The projection weights 
        # (w_in, b_in) are owned by the Layer and passed into forward().


        # Run-time quantisers
        def _get_act_quant(quant, prefix):
            if isinstance(quant, nn.Module):
                return quant
            return QuantIdentity(quant, act_kwargs_prefix=prefix, **kwargs).act_quant

        self.io_quant    = _get_act_quant(io_quant, 'io_')
        self.acc_quant   = _get_act_quant(gate_acc_quant, 'acc_')
        self.sigmoid_q   = _get_act_quant(sigmoid_quant, 'sigmoid_')

        # Keep flags
        self.batch_first   = batch_first
        self.reverse_input = reverse_input
        self.return_quant  = return_quant
        self.parallel      = parallel
        if output_quant_enabled is None:
             output_quant_enabled = self.io_quant.is_quant_enabled

    # ---------------------------------------------------------------
    #  Single time-step (sequential fallback - used also by scan path)
    # ---------------------------------------------------------------
    def forward_iter(self, q_x: Tensor, h_prev: Tensor | None, w_in: Tensor, b_in: Tensor | None):
        proj     = F.linear(q_x, w_in, b_in)            # [..., 2H]
        h_tilde, gate_pre = proj.chunk(2, dim=-1)

        h_tilde_q = self.acc_quant(min_gru_g(h_tilde))[0]      # enforce positivity
        z_q       = self.sigmoid_q(torch.sigmoid(gate_pre))[0]

        if h_prev is None:
            h_prev = torch.zeros_like(h_tilde_q)

        h_next = z_q * h_prev + (1. - z_q) * h_tilde_q
        return h_next                                    # (B,H)

    # ---------------------------------------------------------------
    #  Whole sequence  (handles batch-first / reverse), parallel scan
    # ---------------------------------------------------------------
    def forward(self, q_in: Tensor, h0: Tensor | None, w_in: Tensor, b_in: Tensor | None):
        # q_in            : (T,B,F) or (B,T,F)
        # h0 (optional)   : (B,H)

        if self.batch_first:
            seq_dim = 1
        else:
            seq_dim = 0
            
        if self.parallel:
            # -----------------------------------------------------------------
            # Parallel / Heinsen-associative scan path
            # -----------------------------------------------------------------
            # 1. Project all inputs at once
            proj = F.linear(q_in, w_in, b_in)  # (B, T, 2H) or (T, B, 2H)
            
            h_tilde_pre, gate_pre = proj.chunk(2, dim=-1)

            # 2. Quantise
            #    (Note: we quantise BEFORE the scan, exactly as in sequential mode)
            h_tilde_q = _unpack_quant_tensor(self.acc_quant(min_gru_g(h_tilde_pre)))
            if isinstance(h_tilde_q, tuple):
                h_tilde_q = h_tilde_q[0]

            z_q = _unpack_quant_tensor(self.sigmoid_q(torch.sigmoid(gate_pre)))
            if isinstance(z_q, tuple):
                z_q = z_q[0]

            # 3. Handle reverse direction
            if self.reverse_input:
                h_tilde_q = h_tilde_q.flip(seq_dim)
                z_q       = z_q.flip(seq_dim)

            # 4. Prepare log-space values for scan
            #    h_t = z_t * h_{t-1} + (1 - z_t) * h_tilde_t
            #    Same as:  h_t = a_t * h_{t-1} + b_t
            #    Where:
            #      a_t = z_t
            #      b_t = (1 - z_t) * h_tilde_t
            #
            #    In log space:
            #      log_a_t = log(z_t)
            #      log_b_t = log((1 - z_t) * h_tilde_t)
            #
            #    We use a generic `_log_g` or explicit log for z,
            #    taking care of 0 values where needed.
            # NOTE: Usage of double precision to ease numerical instability
            dtype = h_tilde_q.dtype
            eps = 1e-16 # Use small epsilon for double precision
            log_a = (z_q.double() + eps).log()
            log_b = ((1. - z_q.double()) * h_tilde_q.double() + eps).log()

            # 5. Associative scan
            #    Because `_heinsen_associative_scan_log` expects (B, T, H),
            #    we align dimensions first if needed.
            if not self.batch_first:
                log_a = log_a.transpose(0, 1)
                log_b = log_b.transpose(0, 1)

            h_scan = _heinsen_associative_scan_log(log_a, log_b)

            if not self.batch_first:
                h_scan = h_scan.transpose(0, 1)

            # 6. Apply initial state h0
            #    The scan computes only the contribution from the sequence.
            #    h_t_final = h_scan_t + (product_{k=1}^t a_k) * h0
            if h0 is not None:
                # Cumulative product of a_t (in log space)
                # cumsum is (B, T, H)
                log_a_cumsum = log_a.cumsum(dim=1)
                if not self.batch_first:
                    log_a_cumsum = log_a_cumsum.transpose(0, 1)

                h0_bc = h0.double().unsqueeze(seq_dim)
                term = log_a_cumsum.exp() * h0_bc
                h_scan = h_scan + term
            
            # Cast back to original dtype
            h_scan = h_scan.to(dtype)
            
            # 7. Reverse back if needed
            if self.reverse_input:
                h_scan = h_scan.flip(seq_dim)

            # 8. Create output sequence
            q_out_seq = h_scan

            # 9. Format outputs
            # The cell no longer wraps the QuantTensor. It returns the raw tensor sequence.
            
            # Select last hidden state
            valid_len = q_out_seq.size(seq_dim)
            if self.batch_first:
               h_n = q_out_seq[:, 0 if self.reverse_input else -1, :]
            else:
               h_n = q_out_seq[0 if self.reverse_input else -1, :, :]
            h_n = h_n.unsqueeze(0)

            return q_out_seq, h_n

        else:
            # -----------------------------------------------------------------
            # Sequential path
            # -----------------------------------------------------------------
            q_inputs = q_in.unbind(seq_dim)
            if self.reverse_input:
                q_inputs = list(reversed(q_inputs))

            q_outputs = torch.jit.annotate(List[Tensor], [])
            q_h = h0 

            for q_input in q_inputs:
                q_h = self.forward_iter(q_input, q_h, w_in, b_in)
                q_outputs.append(q_h) # q_h is a tensor here (forward_iter returns tensor)
            
            # Reconstruct sequence
            if self.reverse_input:
                 q_outputs = list(reversed(q_outputs))
            
            q_out_seq = torch.stack(q_outputs, dim=seq_dim)

            # Cell returns the raw tensor sequence and last hidden state
            # q_h holds the last state from the loop (which followed reverse order if set)
            assert q_h is not None
            return q_out_seq, q_h.unsqueeze(0)


# =======================================================================
#  One directional layer  (mirrors _QuantGRULayer)
# =======================================================================

class _QuantMinGRULayer(QuantRecurrentLayerMixin, nn.Module):

    def __init__(
        self,
        input_size:  int,
        hidden_size: int,
        bias:        bool,
        batch_first: bool,
        weight_quant,
        bias_quant,
        io_quant,
        gate_acc_quant,
        sigmoid_quant,
        reverse_input: bool,
        quantize_output_only: bool,
        shared_input_hidden_weights: bool,          # kept for API symmetry (noop)
        shared_intra_layer_weight_quant: bool,      # noop (only 1 weight tensor)
        shared_intra_layer_gate_acc_quant: bool,    # noop (only 1 acc quant)
        dtype: torch.dtype | None,
        device: torch.device | None,
        return_quant_tensor: bool,
        parallel: bool = False,
        **kwargs
    ):
        nn.Module.__init__(self)

        # Add projection weights (shared for h̃  and gate)
        self.in_proj = GateWeight(
            input_size,
            hidden_size * 2,
            weight_quant=weight_quant,
            dtype=dtype,
            device=device,
            **kwargs
        )
        # minGRU usually relies on no bias, but we support it for API parity
        if bias:
            self.bias = nn.Parameter(torch.zeros(hidden_size * 2, dtype=dtype, device=device))
        else:
            self.register_parameter('bias', None)
        
        # Instantiate quantizer for bias if needed
        self.bias_quant = bias_quant

        cell = _QuantMinGRUCell(
            input_size     = input_size,
            hidden_size    = hidden_size,
            weight_quant   = weight_quant,  # Needed for proxies
            bias_quant     = bias_quant,
            io_quant       = io_quant,
            gate_acc_quant = gate_acc_quant,
            sigmoid_quant  = sigmoid_quant,
            batch_first    = batch_first,
            reverse_input  = reverse_input,
            return_quant   = return_quant_tensor,
            parallel       = parallel,
            fast_impl      = False,
            dtype          = dtype,
            device         = device,
            **kwargs
        )

        QuantRecurrentLayerMixin.__init__(
            self,
            cell                      = cell,
            io_quant                  = cell.io_quant,
            input_size                = input_size,
            hidden_size               = hidden_size,
            reverse_input             = reverse_input,
            quantize_output_only      = quantize_output_only,
            shared_input_hidden_weights = False,      # not meaningful here
            return_quant_tensor       = return_quant_tensor
        )

        # We don't share weights between layers/directions in MinGRU yet.
        self._weights_to_share = {}

    # the mixin already handles:   forward( inp, state )
    # – state packing/unpacking
    # – fast-path / export-path selection
    @property
    def weights_to_share(self):
        return self._weights_to_share

    @property
    def quantizers_to_share(self):
        # idem – keep API contract satisfied
        return {
            'weight_quant': self.in_proj.weight_quant,
            'bias_quant': self.bias_quant
        }


    @property
    def fast_cell(self):
        if getattr(self, "_fast_cell", None) is not None:
            return self._fast_cell

        # wrap proxies so the fast cell still returns tuples if quant disabled
        self._fast_cell = _QuantMinGRUCell(
            input_size       = self.input_size,
            hidden_size      = self.hidden_size,
            weight_quant     = self.in_proj.weight_quant,
            bias_quant       = None,
            io_quant         = self._wrap_act_proxy("io_quant"),
            gate_acc_quant   = self._wrap_act_proxy("acc_quant"),
            sigmoid_quant    = self._wrap_act_proxy("sigmoid_q"),
            batch_first      = self.cell.batch_first,
            reverse_input    = self.cell.reverse_input,
            return_quant     = self.cell.return_quant,
            parallel         = self.cell.parallel,
            fast_impl        = True,
            dtype            = self.in_proj.weight.dtype,
            device           = self.in_proj.weight.device,
            output_quant_enabled = self.cell.io_quant.is_quant_enabled
        )
        if brevitas.config.JIT_ENABLED and not self.cell.parallel:
             # JIT not fully supported for parallel scan yet due to complex ops
             self._fast_cell = torch.jit.script(self._fast_cell)
             
        return self._fast_cell


    def forward(self, inp, hidden_state=None):
        # Maybe-quantise input
        q_in_val = _unpack_quant_tensor(self.maybe_quantize_input(inp))

        # Maybe-quantise hidden state
        q_h0 = self.maybe_quantize_state(q_in_val, hidden_state,
                                         self.cell.io_quant)

        # Choose the implementation
        cell = self.export_handler if self.export_mode else (
               self.fast_cell      if self.fast_mode   else self.cell)

        # Quantize layer parameters
        q_w_in = self.in_proj()
        
        q_b_in = self.bias
        if q_b_in is not None and self.bias_quant is not None:
            q_b_in = self.bias_quant(q_b_in)
        
        q_w_in_val = _unpack_quant_tensor(q_w_in)
        q_b_in_val = _unpack_quant_tensor(q_b_in)
        
        # Ensure bias is a tensor even if None (e.g. for export/tracing)
        if q_b_in_val is None:
            q_b_in_val = torch.zeros(2 * self.hidden_size, device=q_in_val.device, dtype=q_in_val.dtype)

        # Run the cell
        q_out_seq, q_h_n = cell(q_in_val, _unpack_quant_tensor(q_h0), q_w_in_val, q_b_in_val)

        # Pack sequence (we only pack the sequence, h_n corresponds to cell state)
        if self.return_quant_tensor and self.io_quant.is_quant_enabled:
            q_out_seq = IntQuantTensor(
                q_out_seq,
                self.io_quant.scale(),
                self.io_quant.zero_point(),
                self.io_quant.bit_width(),
                self.io_quant.is_signed,
                training=self.training
            )

        return q_out_seq, q_h_n


# =======================================================================
#  Public multi-layer (and bidirectional) wrapper
# =======================================================================

class QuantMinGRU(QuantRecurrentStackBase):
    r"""
    **QuantMinGRU**

    Minimal GRU with quantisation;
    same external API as :class:`~brevitas.nn.quant_rnn.QuantGRU`.
    """

    def __init__(
        self,
        input_size:  int,
        hidden_size: int,
        num_layers:  int                   = 1,
        bias:        bool                  = False,   # minGRU has no bias - keep for API
        batch_first: bool                  = False,   # minGRU has no batch_first - keep for API
        bidirectional: bool                = False,   # minGRU has no bidirectional - keep for API
        # quantiser defaults ------------------------------------------------
        weight_quant                      = Int8WeightPerTensorFloat,
        bias_quant                        = Int32Bias,            # ignored
        io_quant                          = Int8ActPerTensorFloat,
        gate_acc_quant                    = Int8ActPerTensorFloat,
        sigmoid_quant                     = Uint8ActPerTensorFloat,
        # sharing flags (mostly no-ops here, kept for parity) ---------------
        shared_input_hidden_weights: bool            = False,
        shared_intra_layer_weight_quant: bool        = False,
        shared_intra_layer_gate_acc_quant: bool      = False,
        # misc --------------------------------------------------------------
        return_quant_tensor: bool         = False,
        parallel: bool                    = False,
        dtype: torch.dtype | None         = None,
        device: torch.device | None       = None,
        **kwargs,
    ):
        super().__init__(
            layer_impl                        = _QuantMinGRULayer,
            input_size                        = input_size,
            hidden_size                       = hidden_size,
            num_layers                        = num_layers,
            bidirectional                     = bidirectional,
            io_quant                          = io_quant,
            shared_input_hidden_weights       = shared_input_hidden_weights,
            dtype                             = dtype,
            device                            = device,
            return_quant_tensor               = return_quant_tensor,
            #  passthrough to layer_impl ------------------------------------
            bias              = bias,
            batch_first       = batch_first,
            weight_quant      = weight_quant,
            bias_quant        = bias_quant,
            gate_acc_quant    = gate_acc_quant,
            sigmoid_quant     = sigmoid_quant,
            shared_intra_layer_weight_quant   = shared_intra_layer_weight_quant,
            shared_intra_layer_gate_acc_quant = shared_intra_layer_gate_acc_quant,
            parallel          = parallel,
            **kwargs,
        )
