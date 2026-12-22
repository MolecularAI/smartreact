"""Regression tests for running parallel enumeration under spawn/forkserver.

With the ``spawn`` and ``forkserver`` start methods (the default on macOS,
Windows and Python >= 3.14), every worker re-imports the main script.  A script
that starts a pool at import time (no ``if __name__ == "__main__":`` guard)
must fail fast with an actionable error instead of hanging, and a guarded
script -- the README batch example -- must work.
"""

from __future__ import annotations

import multiprocessing
import os
import pickle
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

import smartreact
from smartreact import KeyGenerator, ReactionEnumerator
from smartreact.enumerator import _worker_init
from smartreact.keygen import _new_process_pool
from smartreact.keys import build_template_index
from smartreact.templates import load_templates

GUARD_MESSAGE = "protect the entry point"
SUBPROCESS_TIMEOUT = 180

_START_METHODS = multiprocessing.get_all_start_methods()

# The README batch example, run under an explicitly selected start method.
GUARDED_SCRIPT = """
import multiprocessing
from smartreact import ReactionEnumerator

pairs = [
    ("c1ccc(Br)cc1", "c1ccc(B(O)O)cc1"),
    ("c1ccc(I)cc1", "CCN"),
    ("CC(=O)O", "CCNC"),
]

if __name__ == "__main__":
    multiprocessing.set_start_method("{method}")
    with ReactionEnumerator(n_cores=2) as enumerator:
        results = enumerator.enumerate_pairs(pairs, parallel=True)
        cleaned = enumerator.enumerate_pairs(pairs, parallel=True, clean_smiles=True)
    for result in results + cleaned:
        print("RESULT", result.reaction_name, ",".join(result.products))
"""

# The same workload without the __main__ guard.
UNGUARDED_SCRIPT = """
import multiprocessing
from smartreact import ReactionEnumerator

multiprocessing.set_start_method("{method}", force=True)
enumerator = ReactionEnumerator(n_cores=2)
enumerator.enumerate_pairs(
    [("c1ccc(Br)cc1", "c1ccc(B(O)O)cc1"), ("c1ccc(I)cc1", "CCN")], parallel=True
)
print("UNREACHABLE")
"""


def _run_script(tmp_path: Path, source: str) -> subprocess.CompletedProcess[str]:
    """Run *source* as a ``__main__`` script in a fresh interpreter."""
    script = tmp_path / "script.py"
    script.write_text(textwrap.dedent(source), encoding="utf-8")
    # Make the package under test importable whether or not it is installed.
    src_dir = str(Path(smartreact.__file__).resolve().parent.parent)
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [src_dir, env.get("PYTHONPATH")]))
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return subprocess.run(
        [sys.executable, str(script)],
        capture_output=True,
        text=True,
        timeout=SUBPROCESS_TIMEOUT,
        env=env,
        cwd=tmp_path,
        stdin=subprocess.DEVNULL,
    )


@pytest.fixture
def bootstrapping_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make this process look like a spawn worker still importing ``__main__``."""
    monkeypatch.setattr(multiprocessing.current_process(), "_inheriting", True, raising=False)


class TestNewProcessPool:
    def test_creates_pool_normally(self):
        pool = _new_process_pool(1)
        try:
            assert pool.submit(abs, -3).result(timeout=60) == 3
        finally:
            pool.shutdown(wait=True)

    @pytest.mark.usefixtures("bootstrapping_worker")
    def test_refuses_inside_bootstrapping_worker(self):
        with pytest.raises(RuntimeError, match=GUARD_MESSAGE):
            _new_process_pool(2)

    @pytest.mark.usefixtures("bootstrapping_worker")
    def test_enumerator_pool_refused_and_not_cached(self):
        e = ReactionEnumerator(n_cores=2)
        with pytest.raises(RuntimeError, match=GUARD_MESSAGE):
            e._get_pool()  # noqa: SLF001
        assert e._pool is None  # noqa: SLF001

    @pytest.mark.usefixtures("bootstrapping_worker")
    def test_keygen_pool_refused_and_not_cached(self):
        kg = KeyGenerator(n_cores=2)
        with pytest.raises(RuntimeError, match=GUARD_MESSAGE):
            kg._get_pool()  # noqa: SLF001
        assert kg._pool is None  # noqa: SLF001


@pytest.mark.parametrize(
    "method",
    [
        pytest.param(m, marks=pytest.mark.skipif(m not in _START_METHODS, reason=f"no {m}"))
        for m in ("spawn", "forkserver")
    ],
)
def test_guarded_readme_example_runs(tmp_path: Path, method: str):
    proc = _run_script(tmp_path, GUARDED_SCRIPT.format(method=method))
    assert proc.returncode == 0, proc.stderr
    results = [line.split()[1:] for line in proc.stdout.splitlines() if line.startswith("RESULT")]
    expected = [
        ["suzuki", "c1ccc(-c2ccccc2)cc1"],
        ["B-H", "CCNc1ccccc1"],
        ["amide_coupling", "CCN(C)C(C)=O"],
    ]
    assert results == expected * 2


class TestWorkerInitializerPayload:
    """Workers rebuild templates from ``reaction_list`` instead of receiving them.

    A multi-MB initializer is pickled once per worker under spawn/forkserver,
    and CPython blocks the parent forever writing it to a worker that died at
    startup (the unguarded-script case below).
    """

    @pytest.fixture
    def spawn_default(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(multiprocessing, "get_start_method", lambda *a, **k: "spawn")

    @staticmethod
    def _initializer(e: ReactionEnumerator, monkeypatch: pytest.MonkeyPatch):
        captured = {}

        def fake_pool(max_workers, **kwargs):
            captured.update(kwargs)
            return object()

        monkeypatch.setattr("smartreact.enumerator._new_process_pool", fake_pool)
        e._get_pool()  # noqa: SLF001
        return captured["initializer"]

    @pytest.mark.usefixtures("spawn_default")
    def test_initializer_is_small_under_spawn(self, monkeypatch: pytest.MonkeyPatch):
        e = ReactionEnumerator(n_cores=2)
        initializer = self._initializer(e, monkeypatch)
        assert len(pickle.dumps(initializer)) < 4096
        assert initializer.args[:2] == (None, None)

    @pytest.mark.usefixtures("spawn_default")
    def test_replaced_templates_are_shipped(self, monkeypatch: pytest.MonkeyPatch):
        e = ReactionEnumerator(n_cores=2)
        e.templates = [t for t in e.templates if t.name == "suzuki"]
        e.template_index = build_template_index(e.templates)
        initializer = self._initializer(e, monkeypatch)
        assert initializer.args[0] is e.templates

    def test_generator_reaction_list_is_replayable(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(multiprocessing, "get_start_method", lambda *a, **k: "spawn")
        e = ReactionEnumerator(reaction_list=(n for n in ["suzuki", "amide_coupling"]))
        initializer = self._initializer(e, monkeypatch)
        assert initializer.args[3] == ("suzuki", "amide_coupling")

    @pytest.mark.parametrize("reaction_list", ["all", ("suzuki", "amide_coupling")])
    def test_worker_rebuilds_same_templates(self, monkeypatch, reaction_list):
        import smartreact.enumerator as enum_mod

        monkeypatch.setattr(enum_mod, "_WORKER_TEMPLATES", None)
        monkeypatch.setattr(enum_mod, "_WORKER_TEMPLATE_INDEX", None)
        _worker_init(None, None, None, reaction_list)
        expected = load_templates(reaction_list=reaction_list)
        assert expected == enum_mod._WORKER_TEMPLATES  # noqa: SLF001
        assert build_template_index(expected) == enum_mod._WORKER_TEMPLATE_INDEX  # noqa: SLF001


@pytest.mark.parametrize(
    "method",
    [
        pytest.param(m, marks=pytest.mark.skipif(m not in _START_METHODS, reason=f"no {m}"))
        for m in ("spawn", "forkserver")
    ],
)
def test_unguarded_script_fails_fast_with_guard_hint(tmp_path: Path, method: str):
    proc = _run_script(tmp_path, UNGUARDED_SCRIPT.format(method=method))
    assert proc.returncode != 0
    assert "UNREACHABLE" not in proc.stdout
    assert GUARD_MESSAGE in proc.stderr
    assert 'if __name__ == "__main__":' in proc.stderr
