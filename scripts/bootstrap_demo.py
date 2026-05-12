#!/usr/bin/env python3
"""
Demonstration of local Monarch bootstrapping for teaching.

This script mirrors the notebook pattern (single controller + `this_host()`):
1. `this_host()` yields a `HostMesh` for the machine you are on
2. `spawn_procs()` allocates worker processes (here: three ranks on one host)
3. `spawn(..., Actor)` builds an `ActorMesh` and `@endpoint` RPC works across ranks

On a real cluster, workers are launched by the scheduler (Slurm, etc.); the client
then uses `attach_to_workers` / job APIs to obtain a host mesh. Locally we skip that
and drive everything from one Python process.

This replaced older `create_local_host_mesh` (removed in recent Monarch releases).
"""

import sys
from typing import Dict

from monarch.actor import Actor, endpoint, current_rank, this_host


# =============================================================================
# What happens in a real cluster
# =============================================================================

CLUSTER_EXPLANATION = """
## What happens when you use SlurmJob

When you call `SlurmJob(meshes={"trainers": 4}).apply()`, here's what happens:

1. **Job Submission**: Monarch submits an sbatch script to SLURM:
   ```bash
   #!/bin/bash
   #SBATCH --nodes=4
   srun python -c 'from monarch.actor import run_worker_loop_forever; \\
                   run_worker_loop_forever(address="tcp://$(hostname):22222", \\
                                          ca="trust_all_connections")'
   ```

2. **Worker Startup**: Each node runs `run_worker_loop_forever`:
   - Opens a listening port (e.g., 22222)
   - Waits for client connections
   - Can host processes and actors

3. **Client Connection**: When you call `job.state()`:
   - Monarch queries SLURM for allocated hostnames
   - Calls `attach_to_workers(workers=["tcp://node1:22222", "tcp://node2:22222", ...])`
   - Returns a HostMesh connected to all workers

4. **Actor Execution**:
   - `host_mesh.spawn_procs()` spawns Python processes on each worker
   - `proc_mesh.spawn("name", Actor)` instantiates actors in those processes
   - Endpoint calls are routed to the correct actors

The key insight: **Workers are just servers waiting for work**.
The scheduler (SLURM, Kubernetes, etc.) handles launching them.
The client (your notebook/script) connects and orchestrates.
"""


# =============================================================================
# Local demo: this_host + spawn_procs (same pattern as notebooks/01)
# =============================================================================

class HelloActor(Actor):
    """Simple actor that demonstrates distributed execution."""

    def __init__(self, config: Dict):
        self.rank = current_rank().rank
        self.config = config
        print(f"[HelloActor rank={self.rank}] Initialized with config: {config}")

    @endpoint
    def greet(self, name: str) -> str:
        return f"Hello {name} from rank {self.rank}!"

    @endpoint
    def get_info(self) -> Dict:
        return {
            "rank": self.rank,
            "config": self.config,
            "python": sys.executable,
        }


def main():
    print("=" * 70)
    print("Monarch Cluster Bootstrap Demo")
    print("=" * 70)
    print(CLUSTER_EXPLANATION)
    print("=" * 70)
    print("\n## Live Demo on one host (`this_host`)\n")

    print("Step 1: Get host mesh (single machine / controller)")
    host = this_host()

    print("\nStep 2: Spawn worker processes on that host")
    print("        This uses three ranks (like three GPUs on one node).")
    proc_mesh = host.spawn_procs(per_host={"gpus": 3})

    print("\nStep 3: Spawn actors on the process mesh")
    actors = proc_mesh.spawn("hello", HelloActor, {"role": "demo"})

    print("\nStep 4: Call actor endpoints (broadcast-style gather)")
    results = actors.greet.call("World").get()
    print("\n        Results from greet.call('World'):")
    for point, result in results.items():
        print(f"          {point}: {result}")

    print("\nStep 5: Slice to a single rank and call `call_one`")
    actor_0 = actors.slice(gpus=0)
    info = actor_0.get_info.call_one().get()
    print(f"        Info from rank 0: rank={info['rank']}")

    print("\n" + "=" * 70)
    print("Demo complete!")
    print("=" * 70)


if __name__ == "__main__":
    main()
