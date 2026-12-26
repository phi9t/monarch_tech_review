"""Executed once in each PyJS memory64 interpreter. Only JSON crosses heaps."""

import importlib
import itertools
import json
import traceback

_models = {}
_ids = itertools.count(1)


def _dispatch(request):
    try:
        op, *args = json.loads(request)
        if op == "open":
            framework, source, name, inputs = args
            module = importlib.import_module(framework)
            namespace = {"__name__": "monarch_model"}
            exec(compile(source, "<worker model>", "exec"), namespace)  # noqa: S102 - trusted notebook cell
            model = namespace[name](*inputs)
            key = next(_ids)
            _models[key] = model
            value = [key, module.__version__]
        elif op == "call":
            key, method, inputs = args
            value = _models[key][method](*inputs)
        elif op == "close":
            _models.pop(args[0], None)
            value = None
        else:
            raise ValueError(f"Unsupported model operation {op}")
        return json.dumps({"value": value}, allow_nan=False)
    except Exception:  # noqa: BLE001 - preserve user tracebacks across interpreters
        return json.dumps({"error": traceback.format_exc()[-4000:]})
