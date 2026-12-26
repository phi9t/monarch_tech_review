"""Generate the reference index without importing PyTorch or starting workers."""

import ast
import re
from copy import copy
from functools import cache
from importlib.util import resolve_name
from pathlib import Path

import port

BASE = port.MONARCH
PY = BASE / "python"
LINK = f"https://github.com/meta-pytorch/monarch/blob/{port.REVISION}/"
FUNCTION = (ast.AsyncFunctionDef, ast.FunctionDef)
ACTOR = "monarch.actor"
ACTOR_FILE = "monarch._src.actor.actor_mesh"

# These are entry points into the course, not claims of full runtime parity.
MODULES = {
    "monarch": "21",
    "monarch.actor": "10",
    "monarch.actor.concurrent": "12",
    "monarch.common.selection": "09",
    "monarch.config": "18",
    "monarch.spmd": "18",
    "monarch.job": "17",
    "monarch.job.kubernetes": "17",
    "monarch.job.spmd": "18",
    "monarch.job.meta": "17",
    "monarch.rdma": "07b",
    "monarch.gradient": "22",
    "monarch.parallel": "22",
    "monarch.safe_torch": "21",
    "monarch.distributed_telemetry": "19",
    "monarch.builtins": "20",
    "monarch.gather_mount": "17",
    "monarch.experimental.thread_timeout": "20",
    "monarch.timer": "19",
    "monarch.tools.commands": "20",
}
TOPICS = {
    "01": "Actor endpoint current_actor_name",
    "03": "ActorError ClientHooks set_client_hooks unhandled_fault_hook",
    "09": "Point Shape Extent NDSlice Selection ValueMesh current_rank current_size",
    "11": "Context context this_proc shutdown_context ActorMesh",
    "12": "Channel Port PortReceiver concurrent_endpoint",
    "13": "send as_endpoint",
    "14": "ProcId Uid",
    "15": "ChannelTransport enable_transport",
    "16": "MeshFailure DeliveryFailure DeliveryFailureKind InvalidReferenceReason TransportFailureReason UndeliverableMessageEnvelope UndeliverableReason",
    "17": "HostMesh ProcMesh this_host attach attach_to_workers default_bootstrap_cmd run_worker_loop_forever run_worker_loop_until_shutdown start_worker_loop_forever get_or_spawn_controller mast_reserve",
    "18": "configure configured clear_runtime_config get_runtime_config get_global_config config",
    "19": "traced span get_meter TelemetryConfig",
    "20": "debug_controller MeshAdminConfig",
    "22": "grad_generator grad_function Stream get_active_stream Simulator set_meta",
}
BY_NAME = {name: ch for ch, names in TOPICS.items() for name in names.split()}


# Short reading notes for exports, native stubs and members without docstrings.
# Each key is the public path relative to monarch. The link always leads to the
# upstream definition, or the declaration when the dependency is external.
NOTES = {
    "ActorFuture": "This lazy alias targets monarch.future.ActorFuture, absent from this source tree. See monarch.actor.Future for actor calls.",
    "Extent": "Ordered dimension labels and sizes, independent of a particular placement of ranks.",
    "Extent.nelements": "Number of logical points, the product of the dimension sizes.",
    "Extent.labels": "Dimension names in axis order.",
    "Extent.sizes": "Dimension lengths in the same order as labels.",
    "Extent.region": "Construct the dense region spanned by these dimensions.",
    "Future.result": "Wait for a tensor operation, then return its value or raise its error. A timeout raises TimeoutError.",
    "Future.done": "Poll for completion without waiting.",
    "Future.exception": "Wait for completion and return the failure or None. A timeout raises TimeoutError.",
    "Future.add_callback": "Register a callback for delivery of the result.",
    "OpaqueRef.value": "Read or replace the referenced object on the worker.",
    "OpaqueRef.check_worker": "Reject client access to worker-local data outside propagation.",
    "RemoteProcessGroup.delete_ref": "Queue deletion of a worker-side group reference while the client is active.",
    "RemoteProcessGroup.drop": "Release this process group reference if still live.",
    "RemoteProcessGroup.size": "Number of processes across the selected mesh dimensions.",
    "RemoteProcessGroup.dropped": "Whether the group reference has been released.",
    "Shape.ndslice": "Offset, sizes and strides describing the underlying rank selection.",
    "Shape.from_bytes": "Deserialize a shape from its byte representation.",
    "Shape.unity": "Create the scalar shape containing a single point.",
    "Shape.extent": "Read the logical axis names and lengths of this shape.",
    "Shape.region": "Read the named region including the selection of underlying ranks.",
    "Simulator": "Create a simulated host-by-GPU mesh with a controller and optional IR graph.",
    "Stream": "A named execution stream used to order operations on remote tensors.",
    "Stream.activate": "Use this stream for operations inside a context manager.",
    "Tensor.drop": "Release the tensor and all aliases that share its reference.",
    "Tensor.dropped": "Whether the tensor reference has been released.",
    "Tensor.reduce_": "Reduce this tensor in place over selected mesh dimensions.",
    "Tensor.slice_mesh": "Select a tensor view by slicing the mesh that holds it.",
    "Tensor.delete_ref": "Unregister this alias and request deletion of its remote reference.",
    "builtins": "Import monarch.builtins directly for remote logging helpers. Its package defines no nested builtins attribute for this lazy route.",
    "call_on_shard_and_fetch": "Invoke a remote function or endpoint on one shard and return a future for its result.",
    "coalescing": "Group tensor commands for one controller. Nested contexts share the outer recording.",
    "function_resolvers": "Ordered resolvers for Torch functions, string paths, Python callables and cloudpickle fallback.",
    "get_active_mesh": "Return the active device mesh. Raises ValueError outside a mesh context.",
    "get_active_stream": "Return the stream currently selected for tensor operations.",
    "grad_function": "Bind a callable to the autograd adapter GradFunction.apply.",
    "inspect": "Fetch one shard and wait for the local result.",
    "mast_reserve": "Alias of reserve_torchx for reserving hosts from a notebook.",
    "no_mesh": "Use no_mesh.activate() to temporarily clear the active device mesh.",
    "reduce_": "Apply a reduction in place to tensors on the requested mesh dimensions.",
    "remote": "Wrap a function or import path for remote execution with optional result propagation.",
    "show": "Fetch a shard and display it locally with torchshow.",
    "timer": "Import monarch.timer directly for ExecutionTimer. Its package defines no nested timer attribute for this lazy route.",
    "world_mesh": "Build a process backend and device mesh spanning the supplied hosts and GPUs.",
    "actor.Actor.logger": "Return the class logger with its level set to DEBUG.",
    "actor.Actor.initialized": "Placeholder that raises NotImplementedError on an actor instance. Call initialized() on its mesh.",
    "actor.Actor.stop": "Placeholder on the actor instance. Use ActorMesh.stop() for the mesh or context().actor_instance.stop() for one instance.",
    "actor.Actor.actor_addrs": "Placeholder on the actor instance. Query addresses from the initialized mesh.",
    "actor.Channel.open": "Allocate a send port and receiver in the current mailbox. Set once=True for a single response.",
    "actor.Channel.open_ranked": "Pair a send port with a receiver of (rank, value) tuples. This version does not forward once to open().",
    "actor.DeliveryFailure.kind": "Classify why the message could not be delivered.",
    "actor.Endpoint.rref": "Dispatch a call through the remote-reference path, keeping the result remote.",
    "actor.Future.result": "Blocking alias for get(), with an optional timeout.",
    "actor.Future.exception": "Return the exception raised by get(), including timeout errors, or None on success.",
    "actor.HostMesh.region": "Named selection of hosts in the underlying mesh.",
    "actor.HostMesh.stream_logs": "Whether this host mesh is configured to stream logs.",
    "actor.HostMesh.is_fake_in_process": "Whether the mesh uses in-process host emulation.",
    "actor.MeshFailure.mesh": "Actor, process or host mesh associated with this failure.",
    "actor.Port.exception": "Send an exception as the result through this port.",
    "actor.PortReceiver.ranked": "Wrap this receiver to retain the rank with every value.",
    "actor.ProcId.uid": "Underlying unique identifier of the process.",
    "actor.ProcId.label": "Optional display label for the process.",
    "actor.ProcMesh.host_mesh": "Get the host mesh for a singleton process mesh. Larger meshes raise NotImplementedError.",
    "actor.ProcMesh.from_host_mesh": "Wrap a native process mesh with its host mesh and region.",
    "actor.ProcMesh.to_table": "Render the associated device mesh as a table.",
    "actor.ProcMesh.rank_tensor": "Get a tensor of rank coordinates along one mesh dimension.",
    "actor.ProcMesh.rank_tensors": "Map each mesh dimension to its rank tensor.",
    "actor.ProcMesh.sync_workspace": "Raises NotImplementedError in this release. Use HostMesh.sync_workspace instead.",
    "actor.Uid.label": "Optional display name of this identifier.",
    "actor.Uid.is_instance": "Whether the identifier denotes a distinct instance.",
    "actor.Uid.is_singleton": "Whether the identifier denotes a singleton.",
    "actor.Uid.instance_value": "The numeric instance identifier, or None for a singleton.",
    "actor.ValueMesh.get": "Read the result at a given rank.",
    "actor.config": "Contains the switch prefix_python_logs_with_actor for actor log prefixes.",
    "actor.debug_controller": "Get or spawn the shared debug controller and wait for its reference.",
    "actor.span": "Create a named telemetry span for a block of work.",
    "spmd.SPMDActor.get_host_port": "Choose a free port and return it with the host name or IP address for rendezvous.",
    "job.DEFAULT_JOB_PATH": "Default path for saved job state, .monarch/job_state.pkl.",
    "job.JobTrait.active": "Whether the job has an attached running state.",
    "job.JobTrait.dumps": "Serialize the job with pickle.",
    "job.JobTrait.kill": "Stop the job sidecar and terminate the active job if present.",
    "job.LocalJob.process": "Get the local batch process. Raises ValueError if there is none.",
    "job.PBSJob.add_mesh": "Record a named mesh and its node count for a PBS allocation.",
    "job.ProcessJob.can_run": "Check whether live processes match the requested mesh layout.",
    "job.SlurmJob.add_mesh": "Record a named mesh and its node count for a Slurm allocation.",
    "job.kubernetes.KubeConfig.load": "Load Kubernetes client configuration for the requested environment.",
    "job.spmd.SPMDJob.can_run": "Check for an SPMD request and a nonterminal TorchX application.",
    "job.spmd.SPMDJob.run_spmd": "Parse torchrun arguments and launch the program on the worker processes.",
    "job.spmd.StoreJob.can_run": "Always returns False. Store jobs decline reuse.",
    "job.meta.MASTJob": "Import for Meta’s MAST scheduler. Its backend module is absent from this public tree.",
    "rdma.RDMAAction.fetch_add": "Reserved atomic fetch-and-add operation. Raises NotImplementedError in this release.",
    "rdma.RDMAAction.compare_and_swap": "Reserved atomic compare-and-swap operation. Raises NotImplementedError in this release.",
    "rdma.RDMABuffer": "Expose a one-dimensional contiguous tensor or memoryview for remote transfers.",
    "rdma.RDMABuffer.size": "Size of the underlying transfer buffer in bytes.",
    "rdma.RDMAReadTransferWarning": "Warning category for RDMA read transfers, filtered to report once.",
    "rdma.RDMATcpFallbackWarning": "Warn that TCP transfers are being used because ibverbs hardware is unavailable.",
    "rdma.RDMAWriteTransferWarning": "Warning category for RDMA write transfers, filtered to report once.",
    "gradient.GradientGenerator": "Native iterator over gradient results for specified roots and differentiation targets.",
    "parallel.PipelineParallelism.stage_to_rank": "Look up the rank assigned to a pipeline stage.",
    "parallel.PipelineParallelism.initialize": "Initialize the pipeline stages on their assigned meshes.",
    "parallel.PipelineParallelism.copy_params_to_new_model": "Copy model parameters across corresponding single-module stages.",
    "parallel.PipelineParallelism.configure_optimizers": "Build an optimizer from each stage’s parameters.",
    "parallel.PipelineParallelism.generate_pipeline_ir_schedule": "Construct a pipeline schedule for a batch divisible into equal microbatches.",
    "parallel.PipelineParallelism.split_inputs_outputs": "Split inputs and targets by microbatch and place them on the pipeline meshes.",
    "parallel.PipelineParallelism.run": "Split a batch and dispatch its scheduled pipeline actions.",
    "parallel.PipelineParallelism.dispatch_pp_schedule": "Organize per-rank actions for execution, skipping empty slots.",
    "parallel.PipelineParallelism.run_action": "Execute one scheduled action for a stage and microbatch.",
    "parallel.get_parameter_udf": "Remote wrapper for retrieving a named parameter from a module.",
    "safe_torch.torch": "PyTorch imported on a short-lived thread to isolate thread state during initialization.",
    "distributed_telemetry.profiler": "Use profiler.profile to capture distributed traces for a block of Python.",
    "builtins.log_remote": "Write a log entry from a worker at the requested severity.",
    "builtins.set_logging_level_remote": "Change the remote logger’s minimum severity.",
    "timer.ExecutionTimer.start": "Begin a named timing interval on CPU or CUDA.",
    "timer.ExecutionTimer.stop": "Finish a timing interval and record its elapsed time.",
    "tools.commands.DEFAULT_JOB_PATH": "Default command-line job state file, .monarch/job_state.pkl.",
    "tools.commands.MONARCH_DIR": "The .monarch directory holding job metadata.",
    "tools.commands.kill": "Ask the TorchX runner to cancel the specified server handle.",
    "tools.commands.load_current_job": "Load the job associated with the current context.",
    "tools.commands.torchx_runner": "Build a TorchX runner using the configured scheduler factories.",
    "MeshTrait.sizes": "Map each dimension label to its length in this mesh view.",
    "MeshTrait.extent": "Get the ordered labels and sizes of the mesh view.",
    # hyperactor_mesh/src/proc_agent.rs, MESH_ORPHAN_TIMEOUT
    "mesh_orphan_timeout": "Owner keepalive expiry for orphan cleanup of actors, processes and hosts. The native default is 60 seconds.",
}


@cache
def tree(path):
    return ast.parse(path.read_text())


def assign(module, name):
    return next(
        (
            n.value
            for n in module.body
            if isinstance(n, ast.Assign)
            and any(ast.unparse(t) == name for t in n.targets)
        ),
        None,
    )


@cache
def locate(module):
    stem = PY.joinpath(*module.split("."))
    return next(
        (
            p
            for p in [
                stem / "__init__.py",
                stem.with_suffix(".py"),
                stem.with_suffix(".pyi"),
            ]
            if p.is_file()
        ),
        None,
    )


def resolve(module, name, seen=()):
    if (module, name) in seen or not (path := locate(module)):
        return None
    visited = (*seen, (module, name))
    root = tree(path)
    if module == "monarch":
        routes = assign(root, "_public_api")
        for key, value in zip(routes.keys, routes.values):
            if key.value == name:
                # Keep the exact lazy entry for missing targets (e.g. ActorFuture).
                # An importable package alone does not guarantee the named attribute.
                return resolve(*ast.literal_eval(value), visited) or (path, key)
    if module == "monarch.safe_torch" and name == "torch":
        # This export is bound globally by a worker thread running _import().
        loader = resolve(module, "_import", visited)[1]
        return path, next(n for n in loader.body if isinstance(n, ast.Import))
    for node in reversed(root.body):
        if isinstance(node, (*FUNCTION, ast.ClassDef)) and node.name == name:
            return path, node
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if (alias.asname or alias.name) != name:
                    continue
                package = (
                    module if path.stem == "__init__" else module.rpartition(".")[0]
                )
                base = resolve_name("." * node.level + (node.module or ""), package)
                match = resolve(base, alias.name, visited)
                if match:
                    return match
                target = locate(f"{base}.{alias.name}")
                if target:
                    return target, tree(target)
                return path, alias
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(isinstance(t, ast.Name) and t.id == name for t in targets):
                if isinstance(node.value, ast.Name):
                    match = resolve(module, node.value.id, visited)
                    if match:
                        return match
                return path, node
    return None


def line_link(path, node):
    # A module export references the whole file, not its copyright header.
    url = LINK + path.relative_to(BASE).as_posix()
    return url if isinstance(node, ast.Module) else f"{url}#L{node.lineno}"


def describe(node):
    if not isinstance(node, (ast.Module, ast.ClassDef, *FUNCTION)):
        return ""
    doc = (ast.get_docstring(node) or "").split("\n\n")[0]
    doc = " ".join(doc.replace("``", "`").split())
    return doc if len(doc) < 350 else doc[:345].rsplit(" ", 1)[0] + "…"


def signature(node):
    if isinstance(node, ast.AnnAssign):
        return " · " + ast.unparse(node.annotation)
    constructor = isinstance(node, ast.ClassDef)
    if constructor:
        node = next(
            (
                n
                for n in reversed(node.body)
                if isinstance(n, FUNCTION) and n.name in {"__init__", "__new__"}
            ),
            None,
        )
    if not isinstance(node, FUNCTION):
        return ""
    decorators = {ast.unparse(d) for d in node.decorator_list}
    result = ast.unparse(node.returns) if node.returns else ""
    if "property" in decorators:
        return " · " + (result or "property")
    # Never change nodes in the cached source tree.
    args = copy(node.args)
    positional = args.posonlyargs or args.args
    if positional and positional[0].arg in {"self", "cls"}:
        if args.posonlyargs:
            args.posonlyargs = positional[1:]
        else:
            args.args = positional[1:]
    if "returns_future" in decorators:
        result = f"Future[{result or 'Any'}]"
    sig = f"({ast.unparse(args)})"
    return sig + (" → " + result if result and not constructor else "")


def entry(path, node, title, chapter, category, available=False):
    key = title.removeprefix("monarch.")
    if key.startswith("actor.Extent"):
        key = key.removeprefix("actor.")
    return {
        "name": title,
        "kind": category,
        "chapter": chapter,
        "summary": describe(node) or NOTES.get(key, ""),
        "signature": signature(node),
        "url": line_link(path, node),
        "browser": available,
    }


def api_entries():
    runtime = tree(Path(__file__).with_name("runtime.py"))
    in_port = set(ast.literal_eval(assign(runtime, "actor.__all__")))
    for module, default in MODULES.items():
        path = locate(module)
        public = assign(tree(path), "__all__")
        names = ast.literal_eval(public)
        for name in sorted(set(names)):
            ch = BY_NAME.get(name, default)
            src, obj = resolve(module, name)
            yield entry(
                src,
                obj,
                f"{module}.{name}",
                ch,
                "Export",
                module == ACTOR and name in in_port,
            )
            if isinstance(obj, ast.ClassDef):
                yield from methods(src, obj, f"{module}.{name}", ch)
    # ActorMesh and MeshTrait are returned/inherited interfaces, not actor.__all__ entries.
    for module, name in [
        (ACTOR_FILE, "ActorMesh"),
        ("monarch._src.actor.shape", "MeshTrait"),
    ]:
        src, obj = resolve(module, name)
        yield from methods(src, obj, name, "09")
    config = locate("monarch.config")
    args = next(
        n
        for n in ast.walk(tree(config))
        if isinstance(n, ast.ClassDef) and n.name == "ConfigureArgs"
    )
    configure = resolve("monarch.config", "configure")[1]
    doc = ast.get_docstring(configure)
    for field in args.body:
        if not isinstance(field, ast.AnnAssign):
            continue
        key = field.target.id
        item = entry(
            config, field, key, "07b" if key.startswith("rdma_") else "18", "Setting"
        )
        annotation = field.annotation
        if (
            isinstance(annotation, ast.Subscript)
            and ast.unparse(annotation.value) == "NotRequired"
        ):
            annotation = annotation.slice
        item["signature"] = " · " + ast.unparse(annotation)
        match = re.search(rf"^ +{key}: (.*(?:\n {{12,}}.*)*)", doc, re.MULTILINE)
        if match:
            item["summary"] = " ".join(match[1].replace("``", "`").split())
        yield item


def methods(path, cls, title, chapter):
    # Keep concrete definitions after overloads, but link a property to its getter.
    members = {
        n.name: n
        for n in cls.body
        if isinstance(n, FUNCTION)
        and not any(
            isinstance(d, ast.Attribute) and d.attr in {"setter", "deleter"}
            for d in n.decorator_list
        )
    }
    for name, obj in members.items():
        if name.startswith("_") and not name.startswith(
            ("_handle_", "__supervise__", "__cleanup__")
        ):
            continue
        yield entry(path, obj, f"{title}.{name}", chapter, "Member")


def documents():
    root = BASE / "docs/source"
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix not in {".md", ".rst", ".py"}:
            continue
        rel = path.relative_to(root).as_posix()
        if path.suffix == ".py" and (
            not rel.startswith("examples/") or path.stem.startswith("_")
        ):
            continue
        if rel.startswith("books/") and path.stem in {"SUMMARY", "README"}:
            continue
        kind = "Example" if path.suffix == ".py" else "Guide"
        title = (
            rel.removesuffix(path.suffix).replace("books/", "").replace("/src/", " / ")
        )
        yield {
            "name": title,
            "kind": kind,
            "url": LINK + str(path.relative_to(BASE)),
            "summary": "Pinned upstream " + kind.lower() + " · " + rel,
        }


def index():
    result = [*api_entries(), *documents()]
    keys = [(r["kind"], r["name"]) for r in result]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate reference rows")
    return result
