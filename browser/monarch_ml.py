"""Run self-contained notebook functions in a process-local PyJS runtime."""

import inspect
import json
from textwrap import dedent


def program(framework, factory):
    """Capture the editable cell on the controller, before sending it to actors."""
    if framework not in ("torch", "jax"):
        raise ValueError("Expected torch or jax")
    if factory.__closure__:
        raise ValueError("Pass closed-over values as explicit factory arguments")
    return framework, dedent(inspect.getsource(factory)), factory.__name__


async def _request(framework, *args):
    from js import monarchML

    request = json.dumps(args, allow_nan=False, ensure_ascii=False)
    try:
        reply = json.loads(await monarchML(framework, request))
    except Exception as exc:  # noqa: BLE001 - JS exceptions cannot cross a process channel
        raise RuntimeError(f"{framework} wasm64 runtime: {exc}") from None
    result = reply["result"]
    if "error" in result:
        raise RuntimeError(result["error"])
    return result["value"], reply["source"], reply["commit"]


class Model:
    """Keep tensors live between actor messages. Exchange small finite JSON values."""

    def __reduce__(self):
        raise TypeError(
            "Model handles are process-local. Send the actor reference instead."
        )

    @classmethod
    async def open(cls, spec, *inputs):
        framework, source, name = spec
        model = cls()
        model.framework = framework
        (model.key, model.version), model.source, model.commit = await _request(
            framework, "open", framework, source, name, inputs
        )
        return model

    async def call(self, method, *inputs):
        value, _, _ = await _request(self.framework, "call", self.key, method, inputs)
        return value

    async def close(self):
        await _request(self.framework, "close", self.key)
