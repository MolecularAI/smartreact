from __future__ import annotations

import itertools
import logging
import multiprocessing
import os
from collections.abc import Iterable, Iterator, Sequence
from concurrent.futures import BrokenExecutor, ProcessPoolExecutor
from functools import partial
from typing import Literal

from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

from .cleaning import clean_smiles as _clean_smiles
from .keygen import KeyGenerator, _new_process_pool
from .keys import build_template_index, candidate_templates, extract_key_strings
from .templates import load_templates
from .types import ReactionResult, ReactionTemplate

RDLogger.DisableLog("rdApp.*")  # type: ignore[attr-defined]

logger = logging.getLogger(__name__)

_RXN_CACHE: dict[str, AllChem.ChemicalReaction] = {}
_WORKER_TEMPLATES: list[ReactionTemplate] | None = None
_WORKER_TEMPLATE_INDEX: dict[tuple[str, str], list[int]] | None = None


def _get_rxn(smarts: str) -> AllChem.ChemicalReaction | None:
    rxn = _RXN_CACHE.get(smarts)
    if rxn is None:
        rxn = AllChem.ReactionFromSmarts(smarts)  # type: ignore[attr-defined]
        if rxn is not None:
            _RXN_CACHE[smarts] = rxn
    return rxn


def _collect_products(
    rxn: AllChem.ChemicalReaction,
    m1: Chem.Mol,
    m2: Chem.Mol,
    orders: Sequence[int],
) -> set[str]:
    """Run a reaction in the given orientations and collect unique product SMILES."""
    products: set[str] = set()
    for order in orders:
        args = (m1, m2) if order == 0 else (m2, m1)
        try:
            outcomes = rxn.RunReactants(args)
        except Exception:
            continue
        for outcome in outcomes or []:
            for pmol in outcome or []:
                if pmol is None:
                    continue
                try:
                    s = Chem.MolToSmiles(pmol, canonical=True, isomericSmiles=True)
                    if not s:
                        raise ValueError("MolToSmiles returned empty string")
                except Exception:
                    try:
                        r_smiles = [Chem.MolToSmiles(m) for m in args]
                        rxn_smarts = AllChem.ReactionToCXSmarts(rxn)  # type: ignore[attr-defined]
                    except Exception:
                        r_smiles = ["?", "?"]
                        rxn_smarts = "?"
                    logger.error(
                        "Product mol produced invalid SMILES. Reactants: %s, SMARTS: %s",
                        r_smiles,
                        rxn_smarts,
                    )
                    continue
                products.add(s)
    return products


def _worker_init(
    templates: list[ReactionTemplate] | None = None,
    template_index: dict[tuple[str, str], list[int]] | None = None,
    log_file: str | None = None,
    reaction_list: Literal["all"] | tuple[str, ...] | None = None,
) -> None:
    """Configure templates, the key-pair template index, and logging in worker processes.

    Pass either ``templates`` (shipped to the worker as-is) or ``reaction_list``,
    in which case the worker loads the bundled templates and builds the index
    itself.  Rebuilding takes ~0.1 s, whereas the full template set pickles to
    several MB per worker under ``spawn``/``forkserver``.  A payload that large
    also makes CPython block the parent forever if a worker dies during startup
    (e.g. a script without an ``if __name__ == "__main__":`` guard).
    """
    global _WORKER_TEMPLATES, _WORKER_TEMPLATE_INDEX
    if templates is None and reaction_list is not None:
        templates = load_templates(reaction_list=reaction_list)
        if template_index is None:
            template_index = build_template_index(templates)
    if templates is not None:
        _WORKER_TEMPLATES = templates
    if template_index is not None:
        _WORKER_TEMPLATE_INDEX = template_index
    if not log_file:
        return
    try:
        handlers: list[logging.Handler] = [
            logging.FileHandler(log_file, mode="a", encoding="utf-8"),
            logging.StreamHandler(),
        ]
    except Exception:
        return
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=handlers,
        force=True,
    )


def _worker_run_pair(
    s1: str,
    s2: str,
    m1: Chem.Mol | None,
    m2: Chem.Mol | None,
    keys1: set[str],
    keys2: set[str],
    sort_reactants: bool = True,
) -> list[ReactionResult]:
    """Run all applicable templates for one pair in a worker process.

    Templates and the key-pair template index are pre-loaded into
    ``_WORKER_TEMPLATES`` / ``_WORKER_TEMPLATE_INDEX`` via the pool initializer,
    so they are not serialized per-task.  ``m1``/``m2`` are parsed once per
    unique molecule by the caller and reused across all of that molecule's
    pairs, rather than re-parsed for every pair occurrence.  Candidate
    templates are found via an index lookup over the pair's own (typically
    small) key sets, rather than scanning every template.
    """
    assert _WORKER_TEMPLATES is not None, "_WORKER_TEMPLATES not initialised in worker"
    assert _WORKER_TEMPLATE_INDEX is not None, "_WORKER_TEMPLATE_INDEX not initialised in worker"

    if m1 is None or m2 is None:
        return []

    ra, rb = tuple(sorted([s1, s2])) if sort_reactants else (s1, s2)
    results: list[ReactionResult] = []
    candidates = candidate_templates(keys1, keys2, _WORKER_TEMPLATE_INDEX)
    for idx in sorted(candidates):
        templ = _WORKER_TEMPLATES[idx]
        orders = candidates[idx]
        rxn = _get_rxn(templ.smarts)
        if rxn is None:
            continue
        products = _collect_products(rxn, m1, m2, orders)
        if not products:
            logger.debug(
                "No valid products from %s reaction (template_id=%d): %s + %s. "
                "Keys matched (%s) but reaction failed to produce valid SMILES.",
                templ.name,
                templ.template_id,
                s1,
                s2,
                templ.reactant_categories,
            )
            continue
        results.append(
            ReactionResult(
                reactant_a=ra, reactant_b=rb, reaction_name=templ.name, products=sorted(products)
            )
        )
    return results


def _worker_run_pairs_batch(
    pairs: list[tuple[str, str]],
    smiles_mols: dict[str, Chem.Mol | None],
    smiles_keys: dict[str, set[str]],
    sort_reactants: bool = True,
) -> list[ReactionResult]:
    """Process a batch of pairs in a single worker call.

    Receiving a whole batch minimises IPC round-trips: the main process
    sends exactly ``n_cores`` tasks instead of one per pair.  ``smiles_mols``
    is parsed once per unique molecule by the caller rather than re-parsed
    here for every pair; parsing costs roughly 5x what shipping the parsed
    ``Mol`` does, so this is a clear win whenever molecules recur across
    pairs (as they do in combinatorial enumeration).

    ``smiles_mols`` and ``smiles_keys`` are restricted by the caller to the
    molecules this batch actually references.  Every ``submit`` pickles its
    arguments independently, so passing the chunk-wide dicts would serialise
    them once per batch -- ``n_cores`` copies of data each worker mostly
    cannot use.
    """
    results: list[ReactionResult] = []
    for s1, s2 in pairs:
        results.extend(
            _worker_run_pair(
                s1,
                s2,
                smiles_mols[s1],
                smiles_mols[s2],
                smiles_keys[s1],
                smiles_keys[s2],
                sort_reactants,
            )
        )
    return results


class ReactionEnumerator:
    """
    Enumerate products for pairs of SMILES using SMARTS templates + Keys.

    Parameters
    ----------
    reaction_list:
        Iterable of reaction names to use, or ``'all'`` (default).
        Defaults to all available templates.
    n_cores:
        Used only when ``parallel=True`` in ``enumerate_pairs()``.
        ``-1`` or ``0`` means "all available cores".
    log_file:
        Optional path to log file for worker processes (append mode).
    """

    def __init__(
        self,
        reaction_list: Literal["all"] | Iterable[str] = "all",
        n_cores: int = 1,
        log_file: str | None = None,
    ) -> None:
        if n_cores in (-1, 0):
            self.n_cores = os.cpu_count() or 1
        else:
            self.n_cores = max(1, int(n_cores))

        self.keygen = KeyGenerator(n_cores=self.n_cores)
        self._reaction_list: Literal["all"] | tuple[str, ...]
        if isinstance(reaction_list, str):
            # Raises ValueError unless reaction_list == "all".
            self.templates: list[ReactionTemplate] = load_templates(reaction_list=reaction_list)
            self._reaction_list = "all"
        else:
            # Materialise once: it is consumed here and replayed in each worker.
            self._reaction_list = tuple(reaction_list)
            self.templates = load_templates(reaction_list=self._reaction_list)
        self._bundled_templates = self.templates
        self.template_index = build_template_index(self.templates)
        self.log_file = log_file
        self._pool: ProcessPoolExecutor | None = None

    def _get_pool(self) -> ProcessPoolExecutor:
        if self._pool is None:
            forking = multiprocessing.get_start_method() == "fork"
            if self.templates is self._bundled_templates and not forking:
                # spawn/forkserver pickle the initializer for every worker: send
                # the (tiny) reaction list and let workers rebuild the templates.
                initializer = partial(_worker_init, None, None, self.log_file, self._reaction_list)
            else:
                # fork inherits the parent's memory, so nothing is pickled; also
                # used when ``self.templates`` was replaced after construction.
                initializer = partial(
                    _worker_init, self.templates, self.template_index, self.log_file
                )
            self._pool = _new_process_pool(self.n_cores, initializer=initializer)
        return self._pool

    def close(self) -> None:
        """Shut down the worker pool, waiting for any running tasks to finish.

        Called automatically on context-manager exit. Safe to call more than once.
        """
        keygen = getattr(self, "keygen", None)
        if keygen is not None:
            keygen.close()
        pool = getattr(self, "_pool", None)
        if pool is not None:
            self._pool = None
            pool.shutdown(wait=True, cancel_futures=True)

    def __enter__(self) -> ReactionEnumerator:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __del__(self) -> None:
        # Must not raise: module globals may already be None during interpreter shutdown.
        try:
            pool = getattr(self, "_pool", None)
            if pool is not None:
                self._pool = None
                pool.shutdown(wait=False, cancel_futures=True)
        except Exception:
            pass

    def _keys_for_smiles(self, smiles: str) -> set[str]:
        return extract_key_strings(self.keygen.classify(str(smiles)))

    def _enumerate_pair_from_mols(
        self,
        s1: str,
        s2: str,
        m1: Chem.Mol | None,
        m2: Chem.Mol | None,
        keys1: set[str],
        keys2: set[str],
        sort_reactants: bool = True,
    ) -> list[ReactionResult]:
        """Core enumeration logic given already-parsed molecules.

        If ``sort_reactants`` is ``True`` (default), ``reactant_a`` and
        ``reactant_b`` of each result hold the two SMILES in sorted order.
        Otherwise they hold ``s1`` and ``s2`` in the order passed in.

        Callers that process many pairs (``_process_chunk``) parse each
        unique SMILES once and reuse the ``Mol`` across all of that
        molecule's pairs, rather than calling this once per pair with a
        freshly parsed molecule every time.
        """
        if m1 is None or m2 is None:
            return []

        results: list[ReactionResult] = []
        candidates = candidate_templates(keys1, keys2, self.template_index)
        for idx in sorted(candidates):
            templ = self.templates[idx]
            orders = candidates[idx]

            rxn = _get_rxn(templ.smarts)
            if rxn is None:
                continue

            products = _collect_products(rxn, m1, m2, orders)
            if not products:
                logger.debug(
                    "No valid products from %s reaction (template_id=%d): %s + %s. "
                    "Keys matched (%s: %s + %s) but reaction failed.",
                    templ.name,
                    templ.template_id,
                    s1,
                    s2,
                    templ.reactant_categories,
                    keys1,
                    keys2,
                )
                continue

            ra, rb = tuple(sorted([s1, s2])) if sort_reactants else (s1, s2)
            results.append(
                ReactionResult(
                    reactant_a=ra,
                    reactant_b=rb,
                    reaction_name=templ.name,
                    products=sorted(products),
                )
            )
        return results

    def _enumerate_pair_from_keys(
        self,
        s1: str,
        s2: str,
        keys1: set[str],
        keys2: set[str],
        sort_reactants: bool = True,
    ) -> list[ReactionResult]:
        m1 = Chem.MolFromSmiles(s1)
        m2 = Chem.MolFromSmiles(s2)
        return self._enumerate_pair_from_mols(s1, s2, m1, m2, keys1, keys2, sort_reactants)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def enumerate_pair(
        self, s1: str, s2: str, clean_smiles: bool = False, sort_reactants: bool = True
    ) -> list[ReactionResult]:
        """
        Enumerate all products for a single pair of SMILES across all
        configured reaction templates.

        Parameters
        ----------
        s1, s2:
            SMILES strings for the two reactants.
        clean_smiles:
            If ``True``, standardize each SMILES before enumeration.
            Returns ``[]`` if either molecule cannot be parsed after cleaning.
        sort_reactants:
            If ``True`` (default), ``reactant_a`` and ``reactant_b`` of each result
            hold the two SMILES in sorted order. If ``False``, they hold ``s1``
            and ``s2`` in the order given, so the caller controls the reactant order.
        """
        if clean_smiles:
            c1 = _clean_smiles(s1)
            c2 = _clean_smiles(s2)
            if c1 is None or c2 is None:
                logger.warning(
                    "Skipping pair (%s, %s): cleaning failed for %s.",
                    s1,
                    s2,
                    s1 if c1 is None else s2,
                )
                return []
            s1, s2 = c1, c2

        k1 = self._keys_for_smiles(s1)
        k2 = self._keys_for_smiles(s2)
        return self._enumerate_pair_from_keys(s1, s2, k1, k2, sort_reactants)

    def products_for_pair(
        self, s1: str, s2: str, clean_smiles: bool = False, sort_reactants: bool = True
    ) -> list[str]:
        """Return only unique product SMILES for a pair.

        Parameters
        ----------
        clean_smiles:
            If ``True``, standardize each SMILES before enumeration.
        sort_reactants:
            Passed to :meth:`enumerate_pair`.
        """
        res = self.enumerate_pair(s1, s2, clean_smiles=clean_smiles, sort_reactants=sort_reactants)
        return sorted({p for r in res for p in r.products})

    def _process_chunk(
        self,
        pair_list: list[tuple[str, str]],
        parallel: bool,
        clean_smiles: bool,
        precomputed_keys: dict[str, set[str]] | None,
        sort_reactants: bool = True,
    ) -> Iterator[ReactionResult]:
        """Enumerate reactions for a materialised list of pairs and yield results."""
        if not pair_list:
            return

        if clean_smiles:
            unique_dirty = list({s for pair in pair_list for s in pair})
            if parallel and self.n_cores > 1:
                with _new_process_pool(self.n_cores) as ex:
                    clean_results: dict[str, str | None] = dict(
                        zip(unique_dirty, ex.map(_clean_smiles, unique_dirty), strict=True)
                    )
            else:
                clean_results = {s: _clean_smiles(s) for s in unique_dirty}

            cleaned: list[tuple[str, str]] = []
            for a, b in pair_list:
                ca, cb = clean_results[a], clean_results[b]
                if ca is None or cb is None:
                    logger.warning(
                        "Skipping pair (%s, %s): cleaning failed for %s.",
                        a,
                        b,
                        a if ca is None else b,
                    )
                    continue
                cleaned.append((ca, cb))
            pair_list = cleaned
            if not pair_list:
                return

        unique_smiles = list({s for pair in pair_list for s in pair})
        smiles_mols: dict[str, Chem.Mol | None] = {s: Chem.MolFromSmiles(s) for s in unique_smiles}

        if precomputed_keys is not None:
            missing = [s for s in unique_smiles if s not in precomputed_keys]
            if missing:
                logger.debug(
                    "%d SMILES not found in precomputed_keys; computing keys now.",
                    len(missing),
                )
                missing_results = self.keygen.classify_many(missing, parallel=(self.n_cores > 1))
                extra = {res.smiles: extract_key_strings(res) for res in missing_results}
                smiles_keys: dict[str, set[str]] = {**precomputed_keys, **extra}
            else:
                smiles_keys = precomputed_keys
        else:
            key_results = self.keygen.classify_many(unique_smiles, parallel=(self.n_cores > 1))
            smiles_keys = {res.smiles: extract_key_strings(res) for res in key_results}

        if not parallel or self.n_cores == 1:
            for a, b in pair_list:
                yield from self._enumerate_pair_from_mols(
                    a,
                    b,
                    smiles_mols[a],
                    smiles_mols[b],
                    smiles_keys[a],
                    smiles_keys[b],
                    sort_reactants,
                )
            return

        chunk_size = max(1, len(pair_list) // self.n_cores)
        batches = [pair_list[i : i + chunk_size] for i in range(0, len(pair_list), chunk_size)]

        ex = self._get_pool()
        # Ship each worker only the molecules its own batch references: submit
        # pickles its arguments per call, so passing the chunk-wide dicts would
        # serialise them n_cores times over.
        futures = [
            ex.submit(
                _worker_run_pairs_batch,
                batch,
                {s: smiles_mols[s] for pair in batch for s in pair},
                {s: smiles_keys[s] for pair in batch for s in pair},
                sort_reactants,
            )
            for batch in batches
        ]
        try:
            for fut in futures:
                yield from fut.result()
        except BrokenExecutor:
            # A worker crashed (e.g. OOM inside RDKit). Clear the broken pool so
            # the next call automatically spawns a fresh one, then re-raise.
            pool, self._pool = self._pool, None
            if pool is not None:
                pool.shutdown(wait=False, cancel_futures=True)
            raise
        finally:
            # Cancel any futures not yet consumed (e.g. generator abandoned early).
            # cancel() is a no-op on already-running futures, so this is always safe.
            for fut in futures:
                fut.cancel()

    def enumerate_pairs_lazy(
        self,
        pairs: Iterable[tuple[str, str]],
        parallel: bool = False,
        clean_smiles: bool = False,
        precomputed_keys: dict[str, set[str]] | None = None,
        chunk_size: int = 50_000,
        sort_reactants: bool = True,
    ) -> Iterator[ReactionResult]:
        """
        Enumerate reactions for many reactant pairs, yielding results as each
        chunk completes.  Memory usage is bounded by ``chunk_size`` rather than
        the total number of pairs.

        Parameters
        ----------
        pairs:
            Iterable of ``(smiles_a, smiles_b)``.  Need not be materialised in
            memory — a generator is fine.
        parallel:
            If ``True``, use a ``ProcessPoolExecutor`` with ``self.n_cores`` workers.
        clean_smiles:
            If ``True``, standardize each SMILES before enumeration.
        precomputed_keys:
            Optional mapping of SMILES → key strings (see
            :func:`~smartreact.preprocessing.preprocess_smiles`).
        chunk_size:
            Number of pairs processed per iteration.  Larger values amortise
            key-classification overhead at the cost of higher peak memory.
        sort_reactants:
            If ``True`` (default), each result lists its reactants in sorted
            order. If ``False``, it lists them in the order of the input pair.
        """
        pairs_iter = iter(pairs)
        while chunk := [(str(a), str(b)) for a, b in itertools.islice(pairs_iter, chunk_size)]:
            yield from self._process_chunk(
                chunk, parallel, clean_smiles, precomputed_keys, sort_reactants
            )

    def enumerate_pairs(
        self,
        pairs: Iterable[tuple[str, str]],
        parallel: bool = False,
        clean_smiles: bool = False,
        precomputed_keys: dict[str, set[str]] | None = None,
        sort_reactants: bool = True,
    ) -> list[ReactionResult]:
        """
        Enumerate reactions for many reactant pairs.

        Parameters
        ----------
        pairs:
            Iterable of ``(smiles_a, smiles_b)``.
        parallel:
            If ``True``, use a ``ProcessPoolExecutor`` with ``self.n_cores`` workers.
        clean_smiles:
            If ``True``, standardize each SMILES before enumeration. Pairs where
            either molecule fails cleaning are skipped.
        precomputed_keys:
            Optional mapping of SMILES to pre-classified Key strings, as returned
            by :func:`~smartreact.preprocessing.preprocess_smiles`. Avoids
            re-classifying molecules that have already been processed. Keys for
            any SMILES not present in the mapping are computed on the fly.
        sort_reactants:
            If ``True`` (default), each result lists its reactants in sorted
            order. If ``False``, it lists them in the order of the input pair.
        """
        pair_list = [(str(a), str(b)) for a, b in pairs]
        return list(
            self._process_chunk(pair_list, parallel, clean_smiles, precomputed_keys, sort_reactants)
        )


__all__ = ["ReactionEnumerator"]
