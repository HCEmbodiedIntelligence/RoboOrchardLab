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


import argparse
import json
import logging
import os
import secrets
import sys
import time
from io import BytesIO
from pathlib import Path
from threading import Lock
from typing import Any

_REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
try:
    sys.path.remove(str(_REPOSITORY_ROOT))
except ValueError:
    pass
sys.path.insert(0, str(_REPOSITORY_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from flask import Flask, Response, jsonify, request  # noqa: E402
from gevent.pywsgi import WSGIServer  # noqa: E402
from robo_orchard_core.utils.cli import (  # noqa: E402
    SettingConfig,
    pydantic_from_argparse,
)
from robo_orchard_core.utils.logging import LoggerManager  # noqa: E402

from projects.holobrain.scripts.hc_tj_async_core import (  # noqa: E402
    ACTION_HORIZON,
    ACTION_HZ,
    HC_TJ_JOINT_NAMES,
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
    MultiArmManipulationOutput,
)

logger = LoggerManager().get_child(__name__)

CONTROL_HZ = 200  # Hz for realbot control
TRAINING_HZ = 30  # Hz for training
INTERPOLATION = CONTROL_HZ / TRAINING_HZ
TRI_CAMERA_PROFILE = "tri_camera_dual_arm"
HC_TJ_PROFILE = "hc_tj"


class Config(SettingConfig):
    model_dir: str = "models"
    """The directory of the model, including the model_config,
    ckpt and pipeline, you could get it from the scripts/export.py script."""
    inference_prefix: str = "inference"
    """The prefix of the inference pipeline config file."""
    port: int = 2000
    """The port of the server."""
    server_name: str = "holobrain"
    """The name of the server."""
    num_joints: int = 7
    """The number of joints."""
    valid_action_step: int = 64
    """The number of valid action steps."""
    input_profile: str = TRI_CAMERA_PROFILE
    """Request schema: ``tri_camera_dual_arm`` or hc_tj-specific ``hc_tj``."""
    require_control: bool = False
    """Fence actions with ownership; use authenticated v2 inference only."""
    control_token: str = ""
    """Control bearer token; defaults to HC_TJ_CONTROL_TOKEN environment."""


parser = argparse.ArgumentParser(description=Config.__doc__)
try:
    args: Config = pydantic_from_argparse(Config, parser)
except SystemExit as e:
    # Handle the case where the script is run with --help
    if e.code == 2:
        parser.print_help()
    exit(0)

_require_control = getattr(args, "require_control", False)
_control_token = (
    getattr(args, "control_token", "")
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

app = Flask(__name__)
_pipeline_lock = Lock()
_control_gate = ServiceControlGate()
_controlled_inference = ControlledInference(_control_gate)
if _require_control:
    # Bound authenticated model uploads before decoding their contents.
    app.config["MAX_CONTENT_LENGTH"] = 32_000_000


def _load_npy(request_data: dict[str, Any], name: str, dtype) -> np.ndarray:
    """Load one multipart ``.npy`` field with an explicit dtype."""
    return np.load(BytesIO(request_data[name].read())).astype(dtype)


def _load_npy_wire(request_data: dict[str, Any], name: str) -> np.ndarray:
    """Load one v1 wire array without dtype coercion or pickle support."""
    try:
        return np.load(BytesIO(request_data[name].read()), allow_pickle=False)
    except (KeyError, TypeError, ValueError) as error:
        raise ProtocolError(f"{name} must be a valid .npy upload") from error


def _decode_hc_tj_async_request(
    request_data: dict[str, Any],
) -> MultiArmManipulationInput:
    """Decode the strict model-native 16-axis HC-TJ v1 protocol."""
    required = (
        "head_color",
        "head_depth",
        "head_intrinsic",
        "zhi_to_eye",
        "current_state",
        "joint_names",
        "instruction",
    )
    missing = [name for name in required if name not in request_data]
    if missing:
        raise ProtocolError(f"missing required fields: {missing}")
    try:
        joint_names = json.loads(request_data["joint_names"])
    except (TypeError, json.JSONDecodeError) as error:
        raise ProtocolError(
            "joint_names must be a JSON string array"
        ) from error
    if not isinstance(joint_names, list) or not all(
        isinstance(name, str) for name in joint_names
    ):
        raise ProtocolError("joint_names must be a JSON string array")

    remaining = (
        _load_npy_wire(request_data, "remaining_actions")
        if "remaining_actions" in request_data
        else None
    )
    raw_delay = request_data.get("delay_horizon")
    try:
        delay_horizon = int(raw_delay) if raw_delay is not None else None
    except (TypeError, ValueError) as error:
        raise ProtocolError("delay_horizon must be an integer") from error
    if raw_delay is not None and str(delay_horizon) != str(raw_delay):
        raise ProtocolError("delay_horizon must be an integer")

    validated = validate_inference_request(
        head_color=_load_npy_wire(request_data, "head_color"),
        head_depth=_load_npy_wire(request_data, "head_depth"),
        head_intrinsic_mat=_load_npy_wire(request_data, "head_intrinsic"),
        zhi_to_eye_mat=_load_npy_wire(request_data, "zhi_to_eye"),
        current_state=_load_npy_wire(request_data, "current_state"),
        joint_names=joint_names,
        instruction=request_data["instruction"],
        remaining_actions=remaining,
        delay_horizon=delay_horizon,
    )
    return MultiArmManipulationInput(
        image={"head": [validated.head_color]},
        depth={"head": [validated.head_depth]},
        history_joint_state=[validated.current_state],
        intrinsic={"head": validated.head_intrinsic_mat},
        t_world2cam={"head": validated.zhi_to_eye_mat},
        instruction=validated.instruction,
        remaining_actions=(
            validated.remaining_actions[None]
            if validated.remaining_actions is not None
            else None
        ),
        delay_horizon=validated.delay_horizon,
    )


def _pipeline_has_rtc() -> bool:
    """Return whether the loaded decoder owns the RTC plugin."""
    model = pipeline.model
    if hasattr(model, "module"):
        model = model.module
    decoder = getattr(model, "decoder", None)
    plugin = getattr(decoder, "async_inference_plugin", None)
    plugin_type = type(plugin)
    return (
        plugin_type.__name__ == "RTCInferencePlugin"
        and plugin_type.__module__
        == "robo_orchard_lab.models.rtc_plugin.rtc_plugin"
    )


def _infer_hc_tj_async(request_data: dict[str, Any]) -> dict[str, Any]:
    """Run one serialized HC-TJ inference and return native 30 Hz actions."""
    request_started = time.perf_counter()
    model_input = _decode_hc_tj_async_request(request_data)
    decode_ms = (time.perf_counter() - request_started) * 1000
    if model_input.remaining_actions is not None and not _pipeline_has_rtc():
        raise ProtocolError(
            "remaining_actions requires the loaded model to configure "
            "RTCInferencePlugin"
        )
    grad_cam = request_data.get("grad_cam", "false")
    if grad_cam not in ("true", "false"):
        raise ProtocolError("grad_cam must be true or false")
    selectors = {}
    for name, upper in (("joint", 16), ("step", ACTION_HORIZON)):
        value = request_data.get(f"grad_cam_{name}")
        if value is not None:
            try:
                index = int(value)
            except (TypeError, ValueError) as error:
                raise ProtocolError(
                    f"grad_cam_{name} must be an integer"
                ) from error
            if str(index) != str(value) or not 0 <= index < upper:
                raise ProtocolError(f"grad_cam_{name} must be in [0, {upper})")
            if grad_cam != "true":
                raise ProtocolError("Grad-CAM selectors require grad_cam=true")
            selectors[name] = index
    start_time = time.perf_counter()
    explanation = None
    with _pipeline_lock:
        pipeline_started = time.perf_counter()
        lock_wait_ms = (pipeline_started - start_time) * 1000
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
    inference_ms = (time.perf_counter() - start_time) * 1000
    actions = torch.as_tensor(output.action).detach().cpu().numpy()
    total_ms = (time.perf_counter() - request_started) * 1000
    logger.info(
        "[inference-diag] decode_ms=%.2f lock_wait_ms=%.2f "
        "pipeline_and_copy_ms=%.2f total_ms=%.2f capacity_hz=%.3f "
        "points=%d horizon_s=%.3f",
        decode_ms,
        lock_wait_ms,
        (time.perf_counter() - pipeline_started) * 1000,
        total_ms,
        1000 / max(total_ms, 0.001),
        len(actions),
        len(actions) / ACTION_HZ,
    )
    if (
        actions.ndim != 2
        or actions.shape[1] != len(HC_TJ_JOINT_NAMES)
        or not 0 < len(actions) <= ACTION_HORIZON
        or not np.all(np.isfinite(actions))
    ):
        raise RuntimeError(
            "pipeline returned invalid HC-TJ actions; expected finite "
            "[1..64,16], "
            f"got {actions.shape}"
        )
    _print_task_progress(output)
    return {
        "actions": actions.astype(np.float32).tolist(),
        "joint_names": list(HC_TJ_JOINT_NAMES),
        "action_hz": ACTION_HZ,
        "action_horizon": len(actions),
        "inference_ms": inference_ms,
        **({"grad_cam": explanation} if explanation is not None else {}),
    }


def _decode_hc_tj_request(
    request_data: dict[str, Any],
) -> MultiArmManipulationInput:
    """Decode hc_tj's head RGB-D, zhi_Link-to-eye and 14-joint schema."""
    intrinsic = np.eye(4, dtype=np.float64)
    intrinsic[:3, :3] = _load_npy(request_data, "head_intrinsic", np.float64)
    right_arm_state = _load_npy(request_data, "right_arm_state", np.float32)
    left_arm_state = _load_npy(request_data, "left_arm_state", np.float32)
    joint_state = np.concatenate([right_arm_state, left_arm_state], axis=-1)[
        None, :
    ]
    return MultiArmManipulationInput(
        image={"head": [_load_npy(request_data, "head_color", np.uint8)]},
        depth={
            "head": [
                _load_npy(request_data, "head_depth", np.float64) / 1000.0
            ]
        },
        history_joint_state=joint_state,
        intrinsic={"head": intrinsic},
        t_world2cam={
            "head": _load_npy(request_data, "head_world2cam", np.float64)
        },
        instruction=request_data.get("instruction", ""),
    )


def decode_request(request_data: dict[str, Any]) -> MultiArmManipulationInput:
    """Decode a multipart request according to the configured robot profile."""
    if args.input_profile == HC_TJ_PROFILE:
        return _decode_hc_tj_request(request_data)
    if args.input_profile != TRI_CAMERA_PROFILE:
        raise ValueError(f"Unsupported input profile: {args.input_profile!r}")
    images = {
        "left": [
            np.load(BytesIO(request_data["left_color"].read())).astype(
                np.uint8
            )
        ],
        "right": [
            np.load(BytesIO(request_data["right_color"].read())).astype(
                np.uint8
            )
        ],
        "middle": [
            np.load(BytesIO(request_data["middle_color"].read())).astype(
                np.uint8
            )
        ],
    }

    depths = {
        "left": [
            np.load(BytesIO(request_data["left_depth"].read())).astype(
                np.float64
            )
            / 1000.0
        ],
        "right": [
            np.load(BytesIO(request_data["right_depth"].read())).astype(
                np.float64
            )
            / 1000.0
        ],
        "middle": [
            np.load(BytesIO(request_data["middle_depth"].read())).astype(
                np.float64
            )
            / 1000.0
        ],
    }

    left_arm_state = np.load(
        BytesIO(request_data["left_arm_state"].read())
    ).astype(np.float32)
    right_arm_state = np.load(
        BytesIO(request_data["right_arm_state"].read())
    ).astype(np.float32)
    joint_state = np.concatenate([left_arm_state, right_arm_state], axis=-1)[
        None, :
    ]

    intrinsics = np.eye(4)[None].repeat(3, axis=0)
    intrinsics[0, :3] = np.load(
        BytesIO(request_data["left_intrinsic"].read())
    ).astype(np.float64)
    intrinsics[1, :3] = np.load(
        BytesIO(request_data["right_intrinsic"].read())
    ).astype(np.float64)
    intrinsics[2, :3] = np.load(
        BytesIO(request_data["middle_intrinsic"].read())
    ).astype(np.float64)
    intrinsics = {
        "left": intrinsics[0],
        "right": intrinsics[1],
        "middle": intrinsics[2],
    }

    remaining_actions = (
        np.load(BytesIO(request_data["remaining_actions"].read())).astype(
            np.float32
        )[None]
        if request_data.get("remaining_actions") is not None
        else None
    )

    if remaining_actions is not None and remaining_actions.size > 0:
        # downsample the remaining actions
        remaining_actions = (
            torch.nn.functional.interpolate(
                torch.from_numpy(remaining_actions).permute(0, 2, 1),
                scale_factor=1 / INTERPOLATION,
                mode="linear",
                align_corners=True,
            )
            .permute(0, 2, 1)
            .numpy()
        )
    else:
        remaining_actions = None

    return MultiArmManipulationInput(
        image=images,
        depth=depths,
        history_joint_state=joint_state,  # type: ignore
        intrinsic=intrinsics,
        instruction=request_data.get("instruction", ""),
        remaining_actions=remaining_actions,
        delay_horizon=int(request_data.get("delay_horizon", 0)),
    )


def infer(request_data):
    """Run inference and return the legacy interpolated action response."""
    try:
        model_input = decode_request(request_data)
        with _pipeline_lock:
            output = pipeline(model_input)
        actions = output.action

        actions = torch.nn.functional.interpolate(
            actions.permute(1, 0)[None],
            scale_factor=INTERPOLATION,
            mode="linear",
            align_corners=True,
        )[0].permute(1, 0)
        actions = actions[: int(args.valid_action_step * INTERPOLATION)]

        action_values = actions.cpu().numpy()
        if args.input_profile == HC_TJ_PROFILE:
            res = dict(
                right_arm_actions=action_values[:, : args.num_joints].tolist(),
                left_arm_actions=action_values[:, args.num_joints :].tolist(),
                action_horizon=len(actions),
            )
        else:
            res = dict(
                left_arm_actions=action_values[:, : args.num_joints].tolist(),
                right_arm_actions=action_values[:, args.num_joints :].tolist(),
                action_horizon=len(actions),
            )
        _print_task_progress(output)
        return res
    except Exception as e:
        logging.exception(f"Error during inference: {e}")
        return None


def _print_task_progress(output: MultiArmManipulationOutput) -> None:
    """Emit the optional progress line displayed by the local launcher."""
    if output.task_progress is not None:
        print(f"[task_progress] {output.task_progress.item():.1%}", flush=True)


@app.route(f"/{args.server_name}", methods=["POST"])
def model_infer():
    if _require_control:
        return jsonify({"error": "controlled inference requires v2"}), 409
    try:
        data = {**request.files, **request.form}

        required_keys = [
            "left_color",
            "middle_color",
            "right_color",
            "left_depth",
            "middle_depth",
            "right_depth",
            "left_intrinsic",
            "middle_intrinsic",
            "right_intrinsic",
            "left_arm_state",
            "right_arm_state",
            "instruction",
        ]
        if args.input_profile == HC_TJ_PROFILE:
            required_keys = [
                "head_color",
                "head_depth",
                "head_intrinsic",
                "head_world2cam",
                "right_arm_state",
                "left_arm_state",
                "instruction",
            ]
        for key in required_keys:
            if key not in data:
                return jsonify({"error": f"Missing key: {key}"}), 400

        res = infer(data)
        if res is None:
            return jsonify({"error": "Inference failed"}), 500
        return Response(json.dumps(res), mimetype="application/json")
    except Exception as e:
        logging.error(f"Error in endpoint: {e}")
        return jsonify({"error": str(e)}), 500


@app.route(f"/{args.server_name}/hc_tj_async/v1", methods=["POST"])
def hc_tj_async_model_infer():
    """Serve the strict HC-TJ 30 Hz, 16-axis asynchronous protocol."""
    if _require_control:
        return jsonify({"error": "controlled inference requires v2"}), 409
    try:
        data = {**request.files, **request.form}
        return jsonify(_infer_hc_tj_async(data))
    except ProtocolError as error:
        logger.warning("Rejected HC-TJ asynchronous request: %s", error)
        return jsonify({"error": str(error), "error_type": "protocol"}), 400
    except Exception as error:
        logger.exception("HC-TJ asynchronous inference failed")
        return jsonify({"error": str(error), "error_type": "inference"}), 500


@app.route(f"/{args.server_name}/hc_tj_control/v1", methods=["GET", "POST"])
def hc_tj_control_update():
    """Apply control or read counters without waiting for the model."""
    if not _require_control:
        return jsonify({"error": "controlled inference is not enabled"}), 409
    if not secrets.compare_digest(
        request.headers.get("Authorization", ""), f"Bearer {_control_token}"
    ):
        return jsonify({"error": "unauthorized"}), 401
    if getattr(request, "method", "POST") == "GET":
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
    """Compute continuously; mark whether this result may execute."""
    if not _require_control:
        return jsonify({"error": "controlled inference is not enabled"}), 409
    if not secrets.compare_digest(
        request.headers.get("Authorization", ""), f"Bearer {_control_token}"
    ):
        return jsonify({"error": "unauthorized"}), 401
    try:
        # Authentication protects model access. Ownership gates only execution
        # of the result, so OFF/HOLD/MANUAL still perform model inference.
        data = {**request.files, **request.form}
        window = str(data.get("control_window", ""))
        server = str(data.get("control_server", ""))
        result = _controlled_inference.run(
            window, server, lambda: _infer_hc_tj_async(data)
        )
        return jsonify(result)
    except ProtocolError as error:
        return jsonify({"error": str(error), "error_type": "protocol"}), 400
    except Exception as error:
        logger.exception("Controlled HC-TJ inference failed")
        return jsonify({"error": str(error), "error_type": "inference"}), 500


if __name__ == "__main__":
    if _require_control:
        # A native request thread owns the single model slot. Control requests
        # use separate threads; no gevent loop waits on a native model lock.
        http_server = make_control_server("", args.port, app)
    else:
        http_server = WSGIServer(("", args.port), app)
    try:
        http_server.serve_forever()
    except KeyboardInterrupt:
        logger.info("Model server %s stopped", args.server_name)
    finally:
        if _require_control:
            http_server.server_close()
        else:
            http_server.stop()
