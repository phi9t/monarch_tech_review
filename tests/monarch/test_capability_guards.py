import pytest


# References investigated for this repo's Monarch API surface:
# - https://meta-pytorch.org/monarch/
# - https://meta-pytorch.org/monarch/generated/examples/index.html
# - https://docs.pytorch.org/tutorials/intermediate/monarch_distributed_tutorial.html
# - https://meta-pytorch.org/monarch/generated/examples/ping_pong.html
# - https://meta-pytorch.org/monarch/actors.html#error-handling-in-meshes


def test_notebook_referenced_monarch_symbols_exist():
    """Imports used across notebooks/01–08 and 07b (public API only)."""
    import monarch  # noqa: F401

    from monarch.actor import (
        Actor,
        Channel,
        MeshFailure,
        Port,
        current_rank,
        endpoint,
        get_or_spawn_controller,
        send,
        this_host,
        this_proc,
    )
    from monarch.job import job_load
    from monarch.job.spmd import serve
    from monarch.rdma import (
        RDMAAction,
        RDMABuffer,
        get_rdma_backend,
        is_ibverbs_available,
    )
    from monarch.spmd import SPMDActor

    for sym in (
        Actor,
        Channel,
        Port,
        MeshFailure,
        current_rank,
        endpoint,
        get_or_spawn_controller,
        send,
        this_host,
        this_proc,
        job_load,
        serve,
        RDMAAction,
        RDMABuffer,
        get_rdma_backend,
        is_ibverbs_available,
        SPMDActor,
    ):
        assert sym is not None


def test_rl_primitives_and_zorplex_importable():
    """Dataclasses / task specs used by NB08 and export smoke."""
    import dataclasses

    from rl_primitives import Trajectory, TrainMetrics
    from zorplex_rl import TASK_SPECS, get_spec

    assert "compositional" in TASK_SPECS
    traj_names = {f.name for f in dataclasses.fields(Trajectory)}
    assert "reward" in traj_names and "input_ids" in traj_names and "failure_mode" in traj_names
    metric_names = {f.name for f in dataclasses.fields(TrainMetrics)}
    assert "loss" in metric_names and "avg_reward" in metric_names and "policy_version" in metric_names

    task = get_spec("compositional", seed=0).generate_task()
    assert hasattr(task, "question") and hasattr(task, "correct_answer")


def test_monarch_utils_services_importable():
    from monarch_utils.services import Service, register_service  # noqa: F401

    assert Service is not None
    assert register_service is not None


@pytest.mark.rdma_optional
def test_rdma_capability_smoke_or_skip():
    from monarch.rdma import RDMABuffer, is_ibverbs_available

    if not is_ibverbs_available():
        pytest.skip("RDMA over ibverbs is not available in this environment")

    assert RDMABuffer is not None
