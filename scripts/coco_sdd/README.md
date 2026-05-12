# Coco + Subagent-Driven Development (same session)

[Coco](https://bytedance.larkoffice.com/wiki/Er28whaTUiRgMekHLvDcISWmnXc) (`~/.local/bin/coco`) can run **`--print --yolo`** one-shot prompts; this mirrors the **Superpowers** workflow (implement → spec compliance → quality) without Cursor Task tools.

## Local Monarch build first

Fast wheel-based env (recommended when crates.io/zvariant breaks source `uv sync`):

```bash
MONARCH_VENDOR_WHEEL_ONLY=1 ./scripts/build_vendored_monarch_without_tensor_engine.sh
```

Full source attempt (`USE_TENSOR_ENGINE=0`):

```bash
./scripts/build_vendored_monarch_without_tensor_engine.sh
```

## Coco SDD dispatch

Executable: `./scripts/coco_sdd/dispatch.sh`

1. **Implementer**

   ```bash
   ./scripts/coco_sdd/dispatch.sh implement scripts/coco_sdd/example_task_monarch_lab.md
   ```

   Capture stdout to `reports/task-N-implement.txt` (or tee).

2. **Spec reviewer** (only after implementer DONE)

   ```bash
   ./scripts/coco_sdd/dispatch.sh spec-review scripts/coco_sdd/example_task_monarch_lab.md reports/task-N-implement.txt
   ```

3. **Quality reviewer** (only after spec passes)

   ```bash
   ./scripts/coco_sdd/dispatch.sh quality-review scripts/coco_sdd/example_task_monarch_lab.md reports/task-N-implement.txt BASE_SHA HEAD_SHA
   ```

## Optional Coco flags

Pass through trailing args:

```bash
./scripts/coco_sdd/dispatch.sh implement scripts/coco_sdd/my_task.md -d --query-timeout 2h
```

Isolated Git worktree (Coco builtin):

```bash
export COCO_DISPATCH_FLAGS='--worktree coco-sdd-1'
./scripts/coco_sdd/dispatch.sh implement scripts/coco_sdd/my_task.md
```

## Constraints

Per **subagent-driven-development**: one Coco call per phase; rerun implementer after reviewers fail; never skip spec review before quality.
