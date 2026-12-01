# SPDX-FileCopyrightText: 2026 Bark & Bake contributors
# SPDX-License-Identifier: GPL-3.0-only
"""Load legacy DINOv2 SwiGLU weights in the separate Hunyuan worker."""


def _match_swiglu_weights(module, state, prefix, *_):
    expected = module.state_dict(prefix=prefix).keys()
    for key in tuple(state):
        stem, separator, parameter = key.rpartition(".mlp.weights_in.")
        if not separator or parameter not in ("weight", "bias"):
            continue
        gate, up, down = (f"{stem}.mlp.{kind}_proj.{parameter}" for kind in ("gate", "up", "down"))
        output = f"{stem}.mlp.weights_out.{parameter}"
        if output not in state or any(name not in expected or name in state for name in (gate, up, down)):
            continue
        # The old forward applies SiLU to the first half, then multiplies by the second.
        state[gate], state[up] = state.pop(key).chunk(2, dim=0)
        state[down] = state.pop(output)


def single_image_encoder(**kwargs):
    from hy3dshape.models import SingleImageEncoder

    encoder = SingleImageEncoder(**kwargs)
    encoder.register_load_state_dict_pre_hook(_match_swiglu_weights)
    return encoder
