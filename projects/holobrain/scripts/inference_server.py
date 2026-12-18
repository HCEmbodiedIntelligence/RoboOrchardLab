# Project RoboOrchard
#
# Copyright (c) 2024-2025 Horizon Robotics. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
# implied. See the License for the specific language governing
# permissions and limitations under the License.

"""HoloBrain HTTP server for the HC-TJ native 30 Hz protocol (X1 / X1L).

Routes (all under ``/<server_name>``):

* ``POST hc_tj_async/v1``: open inference; disabled with ``require_control``.
* ``GET|POST hc_tj_control/v1``: authenticated control heartbeat/counters.
* ``POST hc_tj_async/v2``: authenticated inference whose result carries
  ``actions_allowed`` from the control gate.

Routes that do not match the ``require_control`` mode answer HTTP 409.

Requests always carry the head camera (``zhi_to_eye`` is the historical
name of the reference -> head camera matrix; the reference is ``base_link``
on X1L). X1L adds ``camera_names`` plus ``{cam}_{color,depth,intrinsic,
extrinsic}`` per wrist camera and, for 16-DoF models, ``fk_joint_state``.
Cameras, joint count, and ``fk_joint_state`` are checked against the loaded
processor (see ``HcTjModelContract``).

Example:

.. code-block:: bash

   # Open mode: serve POST /holobrain/hc_tj_async/v1
   python projects/holobrain/scripts/inference_server.py \\
     --model_dir /path/to/export/model --inference_prefix hc_tj --port 2000

   # Controlled mode: serve control/v1 + async/v2 with a bearer token
   # (16+ characters; falls back to HC_TJ_CONTROL_TOKEN when omitted)
   python projects/holobrain/scripts/inference_server.py \\
     --model_dir /path/to/export/model --inference_prefix hc_tj \\
     --require_control true --control_token "${HC_TJ_CONTROL_TOKEN}"

   # Minimal v1 request (.npy uploads; see _REQUIRED_FIELDS)
   curl -X POST http://127.0.0.1:2000/holobrain/hc_tj_async/v1 \\
     -F head_color=@color.npy -F head_depth=@depth.npy \\
     -F head_intrinsic=@intrinsic.npy -F zhi_to_eye=@zhi_to_eye.npy \\
     -F current_state=@state.npy -F joint_names='[...16 names...]' \\
     -F instruction="pick the block"
"""

import argparse
import json
import os
import secrets
import sys
import time
from io import BytesIO
from pathlib import Path
from threading import Lock
from typing import Any, Callable

_REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
try:
    sys.path.remove(str(_REPOSITORY_ROOT))
except ValueError:
    pass
sys.path.insert(0, str(_REPOSITORY_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from flask import Flask, jsonify, request  # noqa: E402
from gevent.pywsgi import WSGIServer  # noqa: E402
from robo_orchard_core.utils.cli import (  # noqa: E402
    SettingConfig,
    pydantic_from_argparse,
)
from robo_orchard_core.utils.logging import LoggerManager  # noqa: E402

from projects.holobrain.scripts.hc_tj_async_core import (  # noqa: E402
    ACTION_HORIZON,
    ACTION_HZ,
    HcTjModelContract,
    ProtocolError,
    validate_inference_request,
)
from projects.holobrain.scripts.hc_tj_control import (  # noqa: E402
    ControlledInference,
    ServiceControlGate,
    make_control_server,
)
from robo_orchard_lab.models.holobrain.pipeline import (  # noqa: E402
    HoloBrainInferencePipeline,
)
from robo_orchard_lab.models.holobrain.processor import (  # noqa: E402
    MultiArmManipulationInput,
)

logger = LoggerManager().get_child(__name__)

_REQUIRED_FIELDS = (
    "head_color",
    "head_depth",
    "head_intrinsic",
    "zhi_to_eye",
    "current_state",
    "joint_names",
    "instruction",
)


class Config(SettingConfig):
    """Serve a HoloBrain pipeline over the HC-TJ asynchronous protocol."""

    model_dir: str = "models"
    """The directory of the model, including the model_config,
    ckpt and pipeline, you could get it from the scripts/export.py script."""
    inference_prefix: str = "inference"
    """The prefix of the inference pipeline config file."""
    port: int = 2000
    """The port of the server."""
    server_name: str = "holobrain"
    """The name of the server."""
    require_control: bool = False
    """Fence actions with ownership; use authenticated v2 inference only."""
    control_token: str = ""
    """Control bearer token; defaults to HC_TJ_CONTROL_TOKEN environment."""


args: Config = pydantic_from_argparse(
    Config, argparse.ArgumentParser(description=Config.__doc__)
)
_require_control = args.require_control
_control_token = (
    args.control_token
    or os.environ.get("HC_TJ_CONTROL_TOKEN")
    or os.environ.get("HC_TJ_GATEWAY_TOKEN", "")
)
if _require_control and len(_control_token) < 16:
    raise ValueError("controlled inference requires a token of 16+ characters")

pipeline = HoloBrainInferencePipeline.load_pipeline(
    directory=args.model_dir,
    inference_prefix=args.inference_prefix,
    device="cuda",
    load_weights=True,
    load_impl="native",
)
pipeline.model.eval()
logger.info(f"Model server {args.server_name} started on port {args.port}")


def _processor_contract(processor: Any) -> HcTjModelContract | None:
    """Derive the request layout consumed by a loaded HoloBrain processor."""
    if processor is None:
        return None
    from robo_orchard_lab.dataset.hc_tj import ApplyWaistToBaseEgo
    from robo_orchard_lab.dataset.horizon_manipulation.transforms import (
        AddItems,
    )

    joint_dim = None
    fk_joint_dim = 0
    for transform in getattr(processor, "transforms", ()):
        if isinstance(transform, AddItems) and (
            "joint_mask" in transform.items
        ):
            joint_dim = len(transform.items["joint_mask"])
        elif isinstance(transform, ApplyWaistToBaseEgo):
            fk_joint_dim = len(transform.waist_joint_id)
    cam_names = getattr(processor.cfg, "cam_names", None)
    return HcTjModelContract(
        cam_names=tuple(cam_names) if cam_names else None,
        joint_dim=joint_dim,
        fk_joint_dim=fk_joint_dim,
    )


_model_contract = _processor_contract(getattr(pipeline, "processor", None))
logger.info(f"Deployed model contract: {_model_contract}")

app = Flask(__name__)
_pipeline_lock = Lock()
_control_gate = ServiceControlGate()
_controlled_inference = ControlledInference(_control_gate)
if _require_control:
    # Bound authenticated model uploads before decoding their contents.
    app.config["MAX_CONTENT_LENGTH"] = 32_000_000


def _load_npy(request_data: dict[str, Any], name: str) -> np.ndarray:
    """Load one wire array without dtype coercion or pickle support."""
    try:
        return np.load(BytesIO(request_data[name].read()), allow_pickle=False)
    except (KeyError, TypeError, ValueError) as error:
        raise ProtocolError(f"{name} must be a valid .npy upload") from error


def _form_int(request_data: dict[str, Any], name: str) -> int | None:
    """Parse an optional form field that must be a canonical integer."""
    raw = request_data.get(name)
    if raw is None:
        return None
    try:
        value = int(raw)
    except (TypeError, ValueError):
        value = None
    if value is None or str(value) != str(raw):
        raise ProtocolError(f"{name} must be an integer")
    return value


def _decode_hc_tj_async_request(
    request_data: dict[str, Any],
) -> tuple[MultiArmManipulationInput, tuple[str, ...]]:
    """Decode the strict model-native HC-TJ/X1L asynchronous request."""
    missing = [name for name in _REQUIRED_FIELDS if name not in request_data]
    if missing:
        raise ProtocolError(f"missing required fields: {missing}")
    try:
        joint_names = json.loads(request_data["joint_names"])
    except (TypeError, json.JSONDecodeError):
        joint_names = None
    if not isinstance(joint_names, list):
        raise ProtocolError("joint_names must be a JSON string array")

    extra_cameras: dict[str, tuple[Any, Any, Any, Any]] = {}
    if "camera_names" in request_data:
        try:
            camera_names = json.loads(request_data["camera_names"])
        except (TypeError, json.JSONDecodeError):
            camera_names = None
        if (
            not isinstance(camera_names, list)
            or not camera_names
            or camera_names[0] != "head"
            or len(set(camera_names)) != len(camera_names)
            or not all(isinstance(c, str) and c for c in camera_names)
        ):
            raise ProtocolError(
                "camera_names must be a unique JSON array starting with 'head'"
            )
        for cam_name in camera_names[1:]:
            req_keys = (
                f"{cam_name}_color",
                f"{cam_name}_depth",
                f"{cam_name}_intrinsic",
                f"{cam_name}_extrinsic",
            )
            missing_cam = [k for k in req_keys if k not in request_data]
            if missing_cam:
                raise ProtocolError(
                    f"missing required camera fields for {cam_name!r}: "
                    f"{missing_cam}"
                )
            extra_cameras[cam_name] = tuple(
                _load_npy(request_data, key) for key in req_keys
            )  # type: ignore[assignment]

    validated = validate_inference_request(
        head_color=_load_npy(request_data, "head_color"),
        head_depth=_load_npy(request_data, "head_depth"),
        head_intrinsic_mat=_load_npy(request_data, "head_intrinsic"),
        # Historical wire name for reference -> head camera.
        head_ref_to_cam_mat=_load_npy(request_data, "zhi_to_eye"),
        current_state=_load_npy(request_data, "current_state"),
        joint_names=joint_names,
        instruction=request_data["instruction"],
        extra_cameras=extra_cameras or None,
        fk_joint_state=(
            _load_npy(request_data, "fk_joint_state")
            if "fk_joint_state" in request_data
            else None
        ),
        remaining_actions=(
            _load_npy(request_data, "remaining_actions")
            if "remaining_actions" in request_data
            else None
        ),
        delay_horizon=_form_int(request_data, "delay_horizon"),
        contract=_model_contract,
    )
    remaining = validated.remaining_actions
    return (
        MultiArmManipulationInput(
            image={cam: [obs.color] for cam, obs in validated.cameras.items()},
            depth={cam: [obs.depth] for cam, obs in validated.cameras.items()},
            history_joint_state=[validated.current_state],
            fk_joint_state=validated.fk_joint_state,
            intrinsic={
                cam: obs.intrinsic_mat
                for cam, obs in validated.cameras.items()
            },
            t_world2cam={  # T_world2cam: reference -> camera.
                cam: obs.ref_to_cam_mat
                for cam, obs in validated.cameras.items()
            },
            instruction=validated.instruction,
            remaining_actions=(
                remaining[None] if remaining is not None else None
            ),
            delay_horizon=validated.delay_horizon,
        ),
        validated.joint_names,
    )


def _pipeline_has_rtc() -> bool:
    """Return whether the loaded decoder owns the RTC plugin."""
    model = getattr(pipeline.model, "module", pipeline.model)
    decoder = getattr(model, "decoder", None)
    plugin_type = type(getattr(decoder, "async_inference_plugin", None))
    return (
        plugin_type.__name__ == "RTCInferencePlugin"
        and plugin_type.__module__
        == "robo_orchard_lab.models.rtc_plugin.rtc_plugin"
    )


def _infer_hc_tj_async(request_data: dict[str, Any]) -> dict[str, Any]:
    """Run one serialized HC-TJ inference and return native 30 Hz actions."""
    started = time.perf_counter()
    model_input, joint_names = _decode_hc_tj_async_request(request_data)
    joint_dim = len(joint_names)
    if model_input.remaining_actions is not None and not _pipeline_has_rtc():
        raise ProtocolError(
            "remaining_actions requires the loaded model to configure "
            "RTCInferencePlugin"
        )
    grad_cam = request_data.get("grad_cam", "false")
    if grad_cam not in ("true", "false"):
        raise ProtocolError("grad_cam must be true or false")
    selectors = {}
    for name, upper in (
        ("joint", joint_dim),
        ("step", ACTION_HORIZON),
    ):
        index = _form_int(request_data, f"grad_cam_{name}")
        if index is None:
            continue
        if not 0 <= index < upper:
            raise ProtocolError(f"grad_cam_{name} must be in [0, {upper})")
        if grad_cam != "true":
            raise ProtocolError("Grad-CAM selectors require grad_cam=true")
        selectors[name] = index

    decoded = time.perf_counter()
    explanation = None
    with _pipeline_lock:
        locked = time.perf_counter()
        if grad_cam == "true":
            from projects.holobrain.scripts.hc_tj_grad_cam import (
                infer_with_grad_cam,
            )

            output, explanation = infer_with_grad_cam(
                pipeline, model_input, **selectors
            )
        else:
            with torch.inference_mode():
                output = pipeline(model_input)
    actions = torch.as_tensor(output.action).detach().cpu().numpy()
    finished = time.perf_counter()
    total_ms = (finished - started) * 1000
    logger.info(
        "[inference-diag] decode_ms=%.2f lock_wait_ms=%.2f "
        "pipeline_and_copy_ms=%.2f total_ms=%.2f capacity_hz=%.3f "
        "points=%d horizon_s=%.3f",
        (decoded - started) * 1000,
        (locked - decoded) * 1000,
        (finished - locked) * 1000,
        total_ms,
        1000 / max(total_ms, 0.001),
        len(actions),
        len(actions) / ACTION_HZ,
    )
    if (
        actions.ndim != 2
        or actions.shape[1] != joint_dim
        or not 0 < len(actions) <= ACTION_HORIZON
        or not np.all(np.isfinite(actions))
    ):
        raise RuntimeError(
            "pipeline returned invalid HC-TJ actions; expected finite "
            f"[1..{ACTION_HORIZON},{joint_dim}], got {actions.shape}"
        )
    if output.task_progress is not None:
        # Progress line displayed by the local launcher.
        print(f"[task_progress] {output.task_progress.item():.1%}", flush=True)
    return {
        "actions": actions.astype(np.float32).tolist(),
        "joint_names": list(joint_names),
        "action_hz": ACTION_HZ,
        "action_horizon": len(actions),
        "inference_ms": (finished - decoded) * 1000,
        **({"grad_cam": explanation} if explanation is not None else {}),
    }


def _reject(controlled: bool):
    """Return an error response unless the route fits the service mode.

    Controlled routes additionally require the bearer token, checked before
    any request body is decoded.
    """
    if _require_control != controlled:
        error = (
            "controlled inference requires v2"
            if _require_control
            else "controlled inference is not enabled"
        )
        return jsonify({"error": error}), 409
    if controlled and not secrets.compare_digest(
        request.headers.get("Authorization", ""), f"Bearer {_control_token}"
    ):
        return jsonify({"error": "unauthorized"}), 401
    return None


def _serve_inference(run: Callable[[dict[str, Any]], dict[str, Any]]):
    """Run inference on the multipart request and map errors to HTTP."""
    try:
        return jsonify(run({**request.files, **request.form}))
    except ProtocolError as error:
        logger.warning("Rejected HC-TJ inference request: %s", error)
        return jsonify({"error": str(error), "error_type": "protocol"}), 400
    except Exception as error:
        logger.exception("HC-TJ inference failed")
        return jsonify({"error": str(error), "error_type": "inference"}), 500


@app.route(f"/{args.server_name}/hc_tj_async/v1", methods=["POST"])
def hc_tj_async_model_infer():
    """Serve the strict HC-TJ 30 Hz, 16-axis asynchronous protocol."""
    return _reject(controlled=False) or _serve_inference(_infer_hc_tj_async)


@app.route(f"/{args.server_name}/hc_tj_control/v1", methods=["GET", "POST"])
def hc_tj_control_update():
    """Apply control or read counters without waiting for the model."""
    if rejected := _reject(controlled=True):
        return rejected
    if request.method == "GET":
        with _control_gate.lock:
            return jsonify(
                {
                    "server_instance": _control_gate.server_instance,
                    "inference_submitted": _controlled_inference.submitted,
                    "inference_dropped": _controlled_inference.dropped,
                }
            )
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "control heartbeat must be an object"}), 400
    try:
        return jsonify(_control_gate.update(data))
    except ValueError as error:
        return jsonify({"error": str(error)}), 409


@app.route(f"/{args.server_name}/hc_tj_async/v2", methods=["POST"])
def hc_tj_controlled_model_infer():
    """Compute continuously; mark whether this result may execute.

    Authentication protects model access. Ownership gates only execution of
    the result, so OFF/HOLD/MANUAL still perform model inference.
    """

    def run(data: dict[str, Any]) -> dict[str, Any]:
        return _controlled_inference.run(
            str(data.get("control_window", "")),
            str(data.get("control_server", "")),
            lambda: _infer_hc_tj_async(data),
        )

    return _reject(controlled=True) or _serve_inference(run)


if __name__ == "__main__":
    # Controlled mode: a native request thread owns the single model slot and
    # control requests use separate threads, so no gevent loop waits on the
    # native model lock.
    http_server = (
        make_control_server("", args.port, app)
        if _require_control
        else WSGIServer(("", args.port), app)
    )
    try:
        http_server.serve_forever()
    except KeyboardInterrupt:
        logger.info("Model server %s stopped", args.server_name)
    finally:
        if _require_control:
            http_server.server_close()
        else:
            http_server.stop()
