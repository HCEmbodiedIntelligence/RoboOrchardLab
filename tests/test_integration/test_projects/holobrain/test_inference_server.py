# Project RoboOrchard
#
# Copyright (c) 2024-2026 Horizon Robotics. All Rights Reserved.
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

import importlib.util
import json
import sys
import types
import unittest
from contextlib import redirect_stdout
from io import BytesIO, StringIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from projects.holobrain.scripts.hc_tj_async_core import (
    HC_TJ_JOINT_NAMES,
    X1L_JOINT_NAMES,
    HcTjModelContract,
)

SCRIPT_PATH = (
    Path(__file__).resolve().parents[4]
    / "projects"
    / "holobrain"
    / "scripts"
    / "inference_server.py"
)


class _FakeSettingConfig:
    pass


class _FakeLogger:
    def info(self, *_args, **_kwargs):
        return None

    warning = info
    error = info
    exception = info


class _FakeLoggerManager:
    def get_child(self, _name):
        return _FakeLogger()


class _FakeModel:
    def __init__(self):
        self.decoder = types.SimpleNamespace(async_inference_plugin=None)

    def eval(self):
        return None


class _FakePipeline:
    load_kwargs = None

    def __init__(self):
        self.model = _FakeModel()

    @classmethod
    def load_pipeline(cls, **kwargs):
        cls.load_kwargs = kwargs
        return cls()

    def __call__(self, model_input):
        dim = len(model_input.history_joint_state[0])
        return types.SimpleNamespace(
            action=torch.zeros((64, dim)), task_progress=None
        )


class _FakeMultiArmManipulationInput:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


class _FakeFlaskApp:
    def route(self, *_args, **_kwargs):
        def _decorator(func):
            return func

        return _decorator


def _load_script_module(inference_prefix: str = "inference"):
    fake_cli_module = types.ModuleType("robo_orchard_core.utils.cli")
    fake_cli_module.SettingConfig = _FakeSettingConfig
    fake_cli_module.pydantic_from_argparse = lambda _config, _parser: (
        types.SimpleNamespace(
            model_dir="/tmp/model",
            inference_prefix=inference_prefix,
            port=2000,
            server_name="holobrain",
            require_control=False,
            control_token="",
        )
    )

    fake_logging_module = types.ModuleType("robo_orchard_core.utils.logging")
    fake_logging_module.LoggerManager = _FakeLoggerManager

    fake_pipeline_module = types.ModuleType(
        "robo_orchard_lab.models.holobrain.pipeline"
    )
    fake_pipeline_module.HoloBrainInferencePipeline = _FakePipeline

    fake_processor_module = types.ModuleType(
        "robo_orchard_lab.models.holobrain.processor"
    )
    fake_processor_module.MultiArmManipulationInput = (
        _FakeMultiArmManipulationInput
    )
    fake_processor_module.MultiArmManipulationOutput = types.SimpleNamespace

    fake_flask_module = types.ModuleType("flask")
    fake_flask_module.Flask = lambda *_args, **_kwargs: _FakeFlaskApp()
    fake_flask_module.Response = object
    fake_flask_module.jsonify = lambda payload: payload
    fake_flask_module.request = object()

    fake_gevent_module = types.ModuleType("gevent.pywsgi")
    fake_gevent_module.WSGIServer = object

    spec = importlib.util.spec_from_file_location(
        "holobrain_inference_server_script", SCRIPT_PATH
    )
    module = importlib.util.module_from_spec(spec)
    assert spec is not None
    assert spec.loader is not None

    patched_modules = {
        "robo_orchard_core.utils.cli": fake_cli_module,
        "robo_orchard_core.utils.logging": fake_logging_module,
        "robo_orchard_lab.models.holobrain.pipeline": fake_pipeline_module,
        "robo_orchard_lab.models.holobrain.processor": fake_processor_module,
        "flask": fake_flask_module,
        "gevent.pywsgi": fake_gevent_module,
    }
    sys.modules[spec.name] = module
    with patch.dict(sys.modules, patched_modules):
        spec.loader.exec_module(module)
    return module


class InferenceServerScriptTest(unittest.TestCase):
    @staticmethod
    def _npy(value):
        payload = BytesIO()
        np.save(payload, value)
        payload.seek(0)
        return payload

    def _valid_async_request(self):
        return {
            "head_color": self._npy(np.zeros((4, 6, 3), dtype=np.uint8)),
            "head_depth": self._npy(np.ones((4, 6), dtype=np.float32)),
            "head_intrinsic": self._npy(np.eye(4, dtype=np.float64)),
            "zhi_to_eye": self._npy(np.eye(4, dtype=np.float64)),
            "current_state": self._npy(np.zeros(16, dtype=np.float32)),
            "joint_names": json.dumps(HC_TJ_JOINT_NAMES),
            "instruction": "pick the block",
        }

    def test_loads_pipeline_with_cli_inference_prefix(self):
        _FakePipeline.load_kwargs = None

        _load_script_module(inference_prefix="robotwin2_0")

        self.assertIsNotNone(_FakePipeline.load_kwargs)
        self.assertEqual(
            _FakePipeline.load_kwargs["inference_prefix"],
            "robotwin2_0",
        )
        self.assertEqual(_FakePipeline.load_kwargs["directory"], "/tmp/model")

    def test_decodes_and_returns_native_16_axis_actions(self):
        module = _load_script_module()
        model_input, joint_names = module._decode_hc_tj_async_request(
            self._valid_async_request()
        )
        self.assertEqual(model_input.history_joint_state[0].shape, (16,))
        self.assertEqual(joint_names, HC_TJ_JOINT_NAMES)

        with redirect_stdout(StringIO()) as stdout:
            output = module._infer_hc_tj_async(self._valid_async_request())

        self.assertEqual(np.asarray(output["actions"]).shape, (64, 16))
        self.assertEqual(output["joint_names"], list(HC_TJ_JOINT_NAMES))
        self.assertEqual(output["action_hz"], 30)
        self.assertEqual(stdout.getvalue(), "")

    def test_controlled_inference_prints_zero_task_progress(self):
        module = _load_script_module()
        module._require_control = True
        module._control_token = "test-control-token"
        module.request = types.SimpleNamespace(
            headers={"Authorization": "Bearer test-control-token"},
            files=self._valid_async_request(),
            form={},
        )
        prediction = types.SimpleNamespace(
            action=torch.zeros((64, 16)), task_progress=torch.tensor(0.0)
        )
        with (
            patch.object(module, "pipeline", return_value=prediction),
            redirect_stdout(StringIO()) as stdout,
        ):
            response = module.hc_tj_controlled_model_infer()

        self.assertEqual(response["status"], "ok")
        self.assertEqual(response["action_horizon"], 64)
        self.assertNotIn("task_progress", response)
        self.assertEqual(stdout.getvalue(), "[task_progress] 0.0%\n")

    def test_rejects_wrong_shape_and_rtc_without_plugin(self):
        module = _load_script_module()
        bad = self._valid_async_request()
        bad["current_state"] = self._npy(np.zeros(14, dtype=np.float32))
        with self.assertRaisesRegex(ValueError, "current_state"):
            module._decode_hc_tj_async_request(bad)

        request_data = self._valid_async_request()
        request_data["remaining_actions"] = self._npy(
            np.zeros((3, 16), dtype=np.float32)
        )
        request_data["delay_horizon"] = "1"
        with self.assertRaisesRegex(ValueError, "RTCInferencePlugin"):
            module._infer_hc_tj_async(request_data)

    def test_passes_remaining_actions_when_rtc_is_configured(self):
        module = _load_script_module()
        rtc_type = type(
            "RTCInferencePlugin",
            (),
            {"__module__": ("robo_orchard_lab.models.rtc_plugin.rtc_plugin")},
        )
        module.pipeline.model.decoder.async_inference_plugin = rtc_type()
        request_data = self._valid_async_request()
        request_data["remaining_actions"] = self._npy(
            np.zeros((3, 16), dtype=np.float32)
        )
        request_data["delay_horizon"] = "1"

        model_input, _ = module._decode_hc_tj_async_request(request_data)

        self.assertEqual(model_input.remaining_actions.shape, (1, 3, 16))
        request_data = self._valid_async_request()
        request_data["remaining_actions"] = self._npy(
            np.zeros((3, 16), dtype=np.float32)
        )
        request_data["delay_horizon"] = "1"
        output = module._infer_hc_tj_async(request_data)

        self.assertEqual(output["action_horizon"], 64)

    def test_async_endpoint_returns_protocol_error_response(self):
        module = _load_script_module()
        module.request = types.SimpleNamespace(files={}, form={})

        payload, status = module.hc_tj_async_model_infer()

        self.assertEqual(status, 400)
        self.assertEqual(payload["error_type"], "protocol")
        self.assertIn("missing required fields", payload["error"])

    def test_rejects_non_canonical_integer_fields(self):
        module = _load_script_module()
        request_data = self._valid_async_request()
        request_data["remaining_actions"] = self._npy(
            np.zeros((3, 16), dtype=np.float32)
        )
        request_data["delay_horizon"] = "01"
        with self.assertRaisesRegex(ValueError, "delay_horizon"):
            module._decode_hc_tj_async_request(request_data)

        request_data = self._valid_async_request()
        request_data["grad_cam_joint"] = "3"
        with self.assertRaisesRegex(ValueError, "require grad_cam=true"):
            module._infer_hc_tj_async(request_data)

        request_data = self._valid_async_request()
        request_data["grad_cam"] = "true"
        request_data["grad_cam_step"] = "64"
        with self.assertRaisesRegex(ValueError, r"grad_cam_step must be in"):
            module._infer_hc_tj_async(request_data)

    def test_decodes_x1l_multi_camera_and_waist_fk_or_20dof_request(self):
        module = _load_script_module()
        req = self._valid_async_request()
        req["camera_names"] = json.dumps(["head", "left_wrist", "right_wrist"])
        req["fk_joint_state"] = self._npy(np.zeros(4, dtype=np.float32))
        for cam in ("left_wrist", "right_wrist"):
            req[f"{cam}_color"] = self._npy(
                np.zeros((6, 8, 3), dtype=np.uint8)
            )
            req[f"{cam}_depth"] = self._npy(np.ones((6, 8), dtype=np.float32))
            req[f"{cam}_intrinsic"] = self._npy(np.eye(4, dtype=np.float64))
            req[f"{cam}_extrinsic"] = self._npy(np.eye(4, dtype=np.float64))
        model_input, joint_names = module._decode_hc_tj_async_request(req)
        self.assertEqual(joint_names, HC_TJ_JOINT_NAMES)
        self.assertEqual(
            set(model_input.image),
            {"head", "left_wrist", "right_wrist"},
        )
        self.assertEqual(model_input.fk_joint_state.shape, (4,))

        # The loaded X1L 16-DoF processor requires the measured waist.
        module._model_contract = HcTjModelContract(
            cam_names=("head", "left_wrist", "right_wrist"),
            joint_dim=16,
            fk_joint_dim=4,
        )
        req_missing_fk = self._valid_async_request()
        req_missing_fk["camera_names"] = json.dumps(
            ["head", "left_wrist", "right_wrist"]
        )
        for cam in ("left_wrist", "right_wrist"):
            req_missing_fk[f"{cam}_color"] = self._npy(
                np.zeros((6, 8, 3), dtype=np.uint8)
            )
            req_missing_fk[f"{cam}_depth"] = self._npy(
                np.ones((6, 8), dtype=np.float32)
            )
            req_missing_fk[f"{cam}_intrinsic"] = self._npy(
                np.eye(4, dtype=np.float64)
            )
            req_missing_fk[f"{cam}_extrinsic"] = self._npy(
                np.eye(4, dtype=np.float64)
            )
        with self.assertRaisesRegex(ValueError, "fk_joint_state"):
            module._decode_hc_tj_async_request(req_missing_fk)

        req20 = self._valid_async_request()
        req20["joint_names"] = json.dumps(X1L_JOINT_NAMES)
        req20["current_state"] = self._npy(np.zeros(20, dtype=np.float32))
        with self.assertRaisesRegex(ValueError, "cameras"):
            module._decode_hc_tj_async_request(req20)

        module._model_contract = None
        req20 = self._valid_async_request()
        req20["joint_names"] = json.dumps(X1L_JOINT_NAMES)
        req20["current_state"] = self._npy(np.zeros(20, dtype=np.float32))
        output20 = module._infer_hc_tj_async(req20)
        self.assertEqual(np.asarray(output20["actions"]).shape, (64, 20))
        self.assertEqual(output20["joint_names"], list(X1L_JOINT_NAMES))

    def test_derives_contract_from_loaded_processor(self):
        from robo_orchard_lab.dataset.hc_tj import ApplyWaistToBaseEgo
        from robo_orchard_lab.dataset.horizon_manipulation.transforms import (
            AddItems,
        )

        module = _load_script_module()
        self.assertIsNone(module._model_contract)

        waist_fk = ApplyWaistToBaseEgo.__new__(ApplyWaistToBaseEgo)
        waist_fk.waist_joint_id = [12, 13, 14, 15]
        processor = types.SimpleNamespace(
            cfg=types.SimpleNamespace(
                cam_names=["head", "left_wrist", "right_wrist"]
            ),
            transforms=[AddItems(joint_mask=[True] * 16), waist_fk],
        )
        self.assertEqual(
            module._processor_contract(processor),
            HcTjModelContract(
                cam_names=("head", "left_wrist", "right_wrist"),
                joint_dim=16,
                fk_joint_dim=4,
            ),
        )
        x1_processor = types.SimpleNamespace(
            cfg=types.SimpleNamespace(cam_names=["head"]),
            transforms=[AddItems(joint_mask=[True] * 16)],
        )
        module._model_contract = module._processor_contract(x1_processor)
        request = self._valid_async_request()
        model_input, _ = module._decode_hc_tj_async_request(request)
        self.assertIsNone(model_input.fk_joint_state)


if __name__ == "__main__":
    unittest.main()
