"""Exercise the previously fatal error boundary without a simulator or GPU."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from segmentation_guard import install


class ToolFailure(RuntimeError):
    pass


class GuardTest(unittest.TestCase):
    def test_no_detection_returns_to_tool_failure_handler_and_preserves_binding(self):
        response = requests.Response()
        response.status_code = 422
        response._content = json.dumps({'detail': 'SAM3 found no detections'}).encode()

        class Tools:
            held = {'right': {'binding': 'existing grounded point'}}

            def estimate(self, name, prefix):
                raise requests.HTTPError('422', response=response)

        original = Tools.estimate
        restore = install(SimpleNamespace(VerifiedTools=Tools, ToolFailure=ToolFailure))
        tool = Tools()
        try:
            try:
                tool.estimate('blue T-shaped block', None)
            except ToolFailure as exc:
                outcome = dict(status='tool_failure', error=str(exc))
            self.assertEqual(outcome['status'], 'tool_failure')
            self.assertIn('SAM3 found no detections', outcome['error'])
            self.assertEqual(tool.held['right']['binding'], 'existing grounded point')
        finally:
            restore()
        self.assertIs(Tools.estimate, original)

    def test_success_and_other_http_errors_keep_their_behavior(self):
        class Tools:
            def estimate(self, name, prefix):
                if name == 'success':
                    return {'yaw': 0.25}
                response = requests.Response()
                response.status_code = 500
                raise requests.HTTPError('server error', response=response)

        restore = install(SimpleNamespace(VerifiedTools=Tools, ToolFailure=ToolFailure))
        try:
            self.assertEqual(Tools().estimate('success', None), {'yaw': 0.25})
            with self.assertRaises(requests.HTTPError):
                Tools().estimate('other', None)
        finally:
            restore()


if __name__ == '__main__':
    unittest.main()
