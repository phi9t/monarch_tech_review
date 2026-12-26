"""Check the generated reference against the pinned upstream source tree."""

import ast
from collections import Counter
from pathlib import Path
from unittest import TestCase, skipUnless

import catalog


@skipUnless(catalog.PY.is_dir(), "Requires the third_party/monarch submodule")
class TestCatalog(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = catalog.index()
        cls.api = {r["name"]: r for r in cls.rows if "signature" in r}

    def test_scope_and_links(self):
        self.assertEqual(
            Counter(row["kind"] for row in self.rows),
            {"Export": 170, "Member": 217, "Guide": 104, "Example": 20, "Setting": 56},
        )
        chapters = {
            p.stem.partition("_")[0]
            for p in Path(__file__).with_name("lessons").glob("*.py")
        }
        files = {}
        for row in self.rows:
            with self.subTest(name=row["name"]):
                self.assertTrue(row["summary"].strip())
                self.assertTrue(row["url"].startswith(catalog.LINK))
                relative, _, line = (
                    row["url"].removeprefix(catalog.LINK).partition("#L")
                )
                path = catalog.BASE / relative
                self.assertTrue(path.is_file())
                if line:
                    if path not in files:
                        files[path] = path.read_text().splitlines()
                    self.assertTrue(1 <= int(line) <= len(files[path]))
                if "chapter" in row:
                    self.assertIn(row["chapter"], chapters)

    def test_browser_badges_are_limited_to_port_exports(self):
        runtime = ast.parse(Path(__file__).with_name("runtime.py").read_text())
        names = ast.literal_eval(catalog.assign(runtime, "actor.__all__"))
        marked = {name for name, row in self.api.items() if row["browser"]}
        self.assertEqual(marked, {"monarch.actor." + name for name in names})
        self.assertNotIn("monarch.Future", marked)

    def test_aliases_link_to_implementations_or_the_missing_route(self):
        targets = {
            "monarch.NDSlice": "_rust_bindings/monarch_hyperactor/shape.pyi#L13",
            "monarch.function_resolvers": "common/function.py#L94",
            "monarch.mast_reserve": "notebook.py#L445",
            "monarch.ActorFuture": "__init__.py#L129",
            "monarch.timer.ExecutionTimer": "timer/execution_timer.py#L19",
            "monarch.builtins.log_remote": "builtins/log.py#L18",
            "monarch.gradient.GradientGenerator": "gradient/_gradient_generator.pyi#L12",
            "monarch.job.DEFAULT_JOB_PATH": "_src/job/job.py#L898",
            "monarch.tools.commands.DEFAULT_JOB_PATH": "_src/tools/commands.py#L416",
        }
        for name, location in targets.items():
            self.assertEqual(
                self.api[name]["url"], catalog.LINK + "python/monarch/" + location
            )
        self.assertIn("absent", self.api["monarch.ActorFuture"]["summary"])

    def test_callable_property_and_setting_signatures(self):
        self.assertEqual(
            self.api["monarch.actor.HostMesh.stop"]["signature"], "() → Future[None]"
        )
        self.assertEqual(
            self.api["monarch.actor.Port.return_undeliverable"]["signature"], " · bool"
        )
        self.assertTrue(
            self.api["monarch.actor.Extent"]["signature"].startswith("(labels:")
        )
        self.assertIn(
            "explicit_response_port", self.api["monarch.actor.endpoint"]["signature"]
        )
        self.assertEqual(
            self.api["rdma_max_nics_per_buffer"]["signature"], " · int | None"
        )
        self.assertIn("60 seconds", self.api["mesh_orphan_timeout"]["summary"])
        self.assertIn(
            "Groups must be disjoint", self.api["rdma_peer_device_affinity"]["summary"]
        )
