"""Convert SAM3 no-detection HTTP422 into a recoverable tool outcome."""
from functools import wraps

import requests


def install(tools_module):
    tools_class = tools_module.VerifiedTools
    original = tools_class.estimate

    @wraps(original)
    def estimate(self, name, prefix):
        try:
            return original(self, name, prefix)
        except requests.HTTPError as exc:
            response = exc.response
            if response is None or response.status_code != 422:
                raise
            detail = response.text
            try:
                detail = response.json().get('detail', detail)
            except (ValueError, AttributeError):
                pass
            raise tools_module.ToolFailure(
                'SAM3 segmentation unavailable for %s (HTTP422): %s' % (name, detail)
            ) from exc

    tools_class.estimate = estimate

    def restore():
        tools_class.estimate = original

    return restore
