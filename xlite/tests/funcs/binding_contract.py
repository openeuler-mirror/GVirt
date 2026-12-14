#!/usr/bin/env python3
# Copyright (C) 2026. Huawei Technologies Co., Ltd. All rights reserved.
"""Binding-contract probes: the enforced positional/keyword call shape must reject
mismatched calls with TypeError at the binding layer, before any device work."""

import argparse

from xlite._C import (
    AttnMetaV2,
    Runtime,
    silu_gate_mul,
    split_col,
)


def expect_type_error(desc, call):
    try:
        call()
    except TypeError:
        print(f"PASS {desc} rejected with TypeError", flush=True)
    else:
        raise AssertionError(f"{desc} accepted a contract-violating call")


def main(_device):
    # size is keyword-only in the Runtime constructor
    expect_type_error("Runtime positional size", lambda: Runtime(0, 500))  # type: ignore[misc,call-overload]
    # silu_gate_mul is fully keyword-only
    expect_type_error("silu_gate_mul positional call", lambda: silu_gate_mul(None, None, None, None))  # type: ignore[misc,arg-type]
    # in/outputs are positional-only slots
    expect_type_error("split_col keyword into positional-only slot", lambda: split_col(rt=None, in_=None, outputs=None))  # type: ignore[call-arg,arg-type]

    # Exhaustive: every contract wrapper must reject shape violations with
    # TypeError and let valid shapes through to the op layer, where the None
    # probes fail the dispatcher's type check before any device work.
    import xlite._C as _C

    # Drift guard: only the 4 bench ops (compiled out unless XLITE_BENCH_TIMED=ON)
    # may be missing. Any other op in _MISSING means a name drifted between _C.pyi
    # and TORCH_LIBRARY registration — the silent-green failure this test catches.
    _EXPECTED_MISSING = {"bench_timed", "bench_mte", "bench_vec", "bench_cube"}
    _drift = set(_C._MISSING) - _EXPECTED_MISSING
    assert not _drift, (
        f"binding drift: ops in _C.pyi but not registered (bound None): {sorted(_drift)}; "
        f"only {_EXPECTED_MISSING} may be missing (XLITE_BENCH_TIMED controls them)"
    )

    # Enum drift guard: values are hardcoded in _C.py and in the C++ enums
    # (runtime.h XModelAttnType, model.h XModelScoringFuncType) with no compile-
    # time link; a C++ reorder would silently misroute attn_type/scoring_func.
    _EXPECTED_ENUMS = {
        _C.AttnType: {"AttnMHA": 0, "AttnMLA": 1, "AttnDSA": 2, "AttnHybridGdn": 3, "AttnHybridKda": 4, "AttnCxA": 5},
        _C.ScoringFuncType: {"ScoringFuncSoftmax": 0, "ScoringFuncSigmoid": 1, "ScoringFuncSqrtsoftplus": 2},
    }
    for _enum, _expected in _EXPECTED_ENUMS.items():
        _actual = {m.name: m.value for m in _enum}
        assert _actual == _expected, (
            f"{_enum.__name__} enum drift: Python {_actual} != C++ {_expected} (check runtime.h/model.h enum order)"
        )

    checked = 0
    for name, (fn, posonly, posorkw, kwonly) in sorted(_C._CONTRACT.items()):
        all_names = posonly + posorkw + kwonly
        if kwonly:
            expect_type_error(
                f"{name} positional spill into keyword-only region",
                lambda f=fn, names=all_names: f(*([None] * len(names))),
            )
        if posonly:
            expect_type_error(
                f"{name} positional-only slot addressed by keyword",
                lambda f=fn, names=all_names: f(**dict.fromkeys(names)),
            )
        try:
            if posonly:
                fn(*([None] * len(posonly)), **dict.fromkeys(posorkw + kwonly))
            else:
                fn(**dict.fromkeys(all_names))
        except TypeError as e:
            raise AssertionError(f"{name} rejected a valid call shape: {e}") from e
        except RuntimeError:
            pass  # op-layer value check on None — the wrapper forwarded fine
        checked += 1
    # Every marked op must have been probed; fewer means a wrapper was skipped
    # or _CONTRACT drifted from _MISSING.
    assert checked == len(_C._CONTRACT), (
        f"probed {checked} wrappers but _CONTRACT has {len(_C._CONTRACT)} (missing={sorted(_C._MISSING)})"
    )
    print(f"PASS {checked} contract wrappers probed (shape violations + pass-through)")

    # Class-proxy probes: each def_rw field needs a _Fwd descriptor so the
    # downstream mixin gate (hasattr(type(self), name)) passes — op probes can't
    # see this (no C++ def_rw reads AttributeError; no descriptor drops writes).

    def _probe_class_proxy(class_name, real_cls):
        # Exercise the downstream mixin pattern (mixin first in MRO).
        class _Gate:
            def __setattr__(self, name, value):
                if not (hasattr(type(self), name) or name in self.__dict__):
                    return
                super().__setattr__(name, value)

        Proxy = type(class_name, (_Gate, real_cls), {})
        proxy = Proxy()
        for a in _C._class_specs.get(class_name, {}).get("attrs", []):
            # Descriptor present (gate would pass) ...
            assert isinstance(getattr(type(proxy), a, None), _C._Fwd), (
                f"{class_name}.{a}: no _Fwd descriptor (pyi lists it but _class_proxy didn't build one)"
            )
            # ... and the ScriptObject actually has the field (write round-trips).
            try:
                setattr(proxy, a, getattr(proxy, a))
            except (AttributeError, RuntimeError) as e:
                raise AssertionError(
                    f"{class_name}.{a}: pyi declares it but the ScriptObject rejects it (C++ def_rw drift?): {e}"
                ) from e
            assert getattr(proxy, a) == getattr(proxy._inner, a), (
                f"{class_name}.{a}: write didn't reach the underlying ScriptObject"
            )
        return proxy

    cfg_proxy = _probe_class_proxy("ModelConfig", _C.ModelConfig)
    model_proxy = _probe_class_proxy("Model", _C.Model)

    # Model.init must unwrap a proxy config before handing it to C++ (a proxy
    # straight to intrusive_ptr<T> is UB). Confirm the call reaches C++
    # (RuntimeError from an under-configured model), not a TypeError.
    try:
        model_proxy.init(cfg_proxy, 0)
    except RuntimeError:
        pass  # reached C++ Init — the unwrap worked
    except TypeError as e:
        raise AssertionError(f"Model.init rejected a proxy config (unwrap missing?): {e}") from e
    print("PASS class proxies probed (ModelConfig + Model fields, init unwrap)")

    # vector<bool> round-trip type guard: value equality (1 == True) hides an
    # int list coming back, so assert the element type directly on a non-trivial
    # pattern. Guards the c10::List<bool> path in _C.cpp::IValueField.
    for _field in ("index_full_mask", "index_c8_mask", "sfa_c8_mask"):
        setattr(cfg_proxy, _field, [True, False, True, False])
        _got = getattr(cfg_proxy, _field)
        assert _got == [True, False, True, False], f"{_field} value mismatch: {_got}"
        assert all(type(_e) is bool for _e in _got), (
            f"{_field} read back non-bool elements: {[_e.__class__.__name__ for _e in _got]}"
        )
    print("PASS vector<bool> config fields round-trip as bool (index_full_mask, index_c8_mask, sfa_c8_mask)")

    # forward_with_inputs_embeds_v2 freqs_cis polymorphic dispatch: freqs_cis is
    # a c10::IValue (schema type Any, no schema type check) so the method adapter
    # must reject non-tensor values itself with TORCH_CHECK naming tagKind(). A
    # str/int reaches the adapter body (proving Any inference) and fires the
    # fallback before any device work — host-only, no NPU. Routing a valid Tensor
    # / Sequence[Tensor] into the real forward needs an initialized model + NPU
    # (it native-crashes on host), so the both-form acceptance smoke is out of
    # scope for this host/CI contract and belongs in an NPU e2e test.
    import torch

    _rt = Runtime(0, size=500)
    _am = AttnMetaV2()
    _mdl = _C.Model()
    _empty = torch.empty(0)
    for _bad, _kind in [("not-a-tensor", "String"), (7, "Int")]:
        try:
            _mdl.forward_with_inputs_embeds_v2(
                rt=_rt,
                input=_empty,
                attn_meta=_am,
                kv_cache=[],
                freqs_cis=_bad,
                output=_empty,
                aux_outputs=[],
                curr_stream=0,
                deepstack_input=[],
                input_ids=None,
            )
            raise AssertionError(f"freqs_cis={_bad!r} was accepted by the adapter (TORCH_CHECK fallback removed?)")
        except RuntimeError as _e:
            _msg = str(_e)
            assert "freqs_cis" in _msg and _kind in _msg, (
                f"freqs_cis={_bad!r} rejected without a tagKind() message: {_msg}"
            )
    print("PASS forward_with_inputs_embeds_v2 freqs_cis rejects non-tensor values (IValue Any + adapter TORCH_CHECK)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, default=0)
    main(parser.parse_args().device)
