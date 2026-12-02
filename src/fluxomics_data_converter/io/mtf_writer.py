"""MTF (Metabolic Text Format) writer for influx_si format.

MTF is a multi-file format used by influx_si for 13C metabolic flux analysis.
Each model consists of multiple files with a shared basename:
    - .netw: Network definition (reactions with atom transitions)
    - .linp: Label input (tracer specifications)
    - .miso: MS isotopomer measurements
    - .mflux: Flux measurements
    - .cnstr: Constraints (NET and XCH)
    - .tvar: Variable types and starting values
    - .opt: Options/command arguments
"""

import re
from pathlib import Path
from typing import Optional, Dict, List, Tuple
from collections import defaultdict

from ..core.core import FluxomicsData, LabelingExperiments
from ..model.atom_mapping import AtomMap
from ._linear import decimal, formula_text, linear_terms, relation_terms


class MTFWriter:
    """Serialiser for influx_si MTF (Metabolic Text Format) files.

    Writes a :class:`~fluxomics_data_converter.FluxomicsData` to the
    multi-file MTF format.  One experiment is written per call; when the
    model contains more than one experiment ``experiment_name`` must be
    provided.

    How model features map onto influx_si (see docs/formats.md):

    - A reaction with alternative atom maps (a symmetric molecule) becomes
      twin reactions ``R___1``, ``R___2``, ... tied by ``.cnstr``
      equalities (:meth:`_symmetric_twins`).
    - A tracer label with ``purity`` is written as the full isotopomer
      mixture 13CFLUX makes of it (:meth:`_write_linp`).
    - An efflux gets an output-only ``_ext`` product; a coefficient other
      than 1 is allowed only on a metabolite without label atoms.

    Known limitations
    -----------------
    - Reactions are grouped under a single ``"Other"`` pathway heading
      because ``Reaction`` does not carry a ``pathway`` attribute.
    - Irreversible reactions are written with the ``"->>"``  arrow
      (net ≥ 0), not ``"->"`` (unconstrained net).
    - ``.tvar`` writes the stored values only; reversible reactions
      without a stored exchange flux get no XCH row, which influx_i (the
      INST solver) rejects.

    Example::

        writer = MTFWriter()
        writer.write(model, "output/ecoli", experiment_name="default")
        # or use the convenience function:
        from fluxomics_data_converter.io import write_mtf
        write_mtf(model, "output/ecoli", experiment_name="default")
    """

    def __init__(self):
        """Initialise the writer with empty state; call write() to serialise."""
        self._model: Optional[FluxomicsData] = None
        self._experiment: Optional[LabelingExperiments] = None
        self._metabolite_atom_counts: Dict[str, int] = {}
        # Reaction id -> (twin id, atom map, flux share) for reactions
        # written as twins (see _symmetric_twins); twin id -> reaction id
        self._twins: Dict[str, List[Tuple[str, AtomMap, float]]] = {}
        self._twin_of: Dict[str, str] = {}
        # Measured flux id -> coefficients of the formula it stands for, for
        # measurements of more than one flux (see _write_mflux)
        self._measured_formulas: Dict[str, Dict[str, float]] = {}

    def _compute_metabolite_atom_counts(self) -> Dict[str, int]:
        """Infer atom counts for each metabolite from atom transitions.

        Returns:
            A dict mapping metabolite ID to atom count.
        """
        counts: Dict[str, int] = {}
        for atom_mapping in self._model.model.atom_mappings.values():
            if not atom_mapping.maps:
                continue
            atom_map = next(iter(atom_mapping.maps.values()))
            for src_addr in atom_map.mapping.values():
                counts[src_addr.mol] = max(
                    counts.get(src_addr.mol, 0), src_addr.index
                )
            for prod_addr in atom_map.mapping.keys():
                counts[prod_addr.mol] = max(
                    counts.get(prod_addr.mol, 0), prod_addr.index
                )
        return counts

    def _sink_metabolites(self) -> List[str]:
        """Find the pools that get an ``<pool>_out`` drain reaction.

        influx_si treats a metabolite that no reaction consumes as an
        output: it is not balanced and its measurements are silently
        ignored.  A drain keeps such a pool internal.  A pool produced by a
        reversible reaction is consumed by its backward direction (influx_si
        counts both sides of a reversible reaction), so it needs no drain.
        Input pools and ``*_ext`` pools (the external products of existing
        drains, e.g. ``E_ext`` from ``E_out: E ->> E_ext``) get none either.

        Returns:
            The pool ids, sorted.
        """
        produced: set = set()
        consumable: set = set()
        for rxn in self._model.model.reactions:
            produced.update(rxn.products)
            consumable.update(rxn.reactants)
            if rxn.reversibility:
                consumable.update(rxn.products)
        input_pools = {
            tracer.metabolite
            for exp in self._model.experiments
            for tracer in exp.tracers
        }
        return sorted(
            m
            for m in (produced - consumable - input_pools)
            if not m.endswith("_ext")
        )

    def _atom_count(self, metab_id: str) -> int:
        """Return the number of label atoms a metabolite carries.

        Returns:
            ``Metabolite.atoms``, else the count seen in the atom maps, else 0.
        """
        metab = next(
            (m for m in self._model.model.metabolites if m.id == metab_id),
            None,
        )
        return (
            (metab.atoms if metab else None)
            or self._metabolite_atom_counts.get(metab_id)
            or 0
        )

    def _check_coefficients(self) -> None:
        """Refuse coefficients influx_si cannot use.

        influx_si accepts a coefficient other than 1 (``3.0*ATP``) only on a
        metabolite without label atoms: its label balance takes outflows
        from the atom transitions alone, so ``0.488 Ala`` in a biomass
        reaction would leave alanine's label balance wrong.

        Raises:
            ValueError: If a reaction has such a coefficient on a labelled
                metabolite, or on one it lists more than once.
        """
        unwritable: Dict[str, List[str]] = {}
        for rxn in self._model.model.reactions:
            for met, coefficient in rxn.unlisted_coefficients().items():
                listed = rxn.reactants + rxn.products
                if self._atom_count(met) or listed.count(met) != 1:
                    unwritable.setdefault(rxn.id, []).append(
                        f"{coefficient:g} {met}"
                    )
        if unwritable:
            detail = "; ".join(
                f"{rxn_id}: "
                + ", ".join(terms[:4])
                + (", ..." if len(terms) > 4 else "")
                for rxn_id, terms in unwritable.items()
            )
            raise ValueError(
                f"influx_si allows stoichiometric coefficients other than 1 "
                f"only on metabolites without label atoms, so these "
                f"reactions cannot be written: {detail}. Model each such "
                f"coefficient as its own efflux reaction (with atoms) tied "
                f"to the main reaction by a .cnstr equality, then convert."
            )

    def _symmetric_twins(
        self,
    ) -> Dict[str, List[Tuple[str, AtomMap, float]]]:
        """Split each reaction with alternative atom maps into twins.

        A ``.netw`` reaction has one atom transition.  A reaction whose atom
        maps differ (a symmetric molecule such as succinate can be formed
        in two orientations) is written as one reaction per map, each
        carrying an equal share of the flux, tied together by NET (and, if
        reversible, XCH) equalities in ``.cnstr``.  These are the twins
        influx_si itself makes from a ``(abcd+dcba)`` label.  A twin is
        named after its map (FluxML's ``R24___1``), else
        ``<reaction>___<k>``; every other file names the twins instead of
        the reaction.

        Returns:
            Reaction id to its ``(twin id, atom map, flux share)`` list, for
            the reactions that need twins.

        Raises:
            ValueError: If a reaction's maps have unequal weights, or a twin
                id is already taken.
        """
        ids = {r.id for r in self._model.model.reactions}
        twins: Dict[str, List[Tuple[str, AtomMap, float]]] = {}
        for rxn in self._model.model.reactions:
            mapping = self._model.model.atom_mappings.get(rxn.id)
            if not mapping or len(mapping.maps) < 2:
                continue
            maps = list(mapping.maps.items())
            if len({frozenset(m.mapping.items()) for _, m in maps}) == 1:
                continue
            weights = mapping.weights or {}
            if len({round(weights.get(k, 1.0), 12) for k, _ in maps}) > 1:
                raise ValueError(
                    f"Reaction {rxn.id!r}: its atom maps have unequal "
                    f"weights {weights}; MTF twins share a flux equally."
                )
            names = [
                key
                if key.startswith(rxn.id) and re.fullmatch(r"[^\s+():]+", key)
                else f"{rxn.id}___{i}"
                for i, (key, _) in enumerate(maps, start=1)
            ]
            if len(set(names)) < len(names) or set(names) & ids:
                raise ValueError(
                    f"Reaction {rxn.id!r}: twin ids {names} for its atom "
                    f"maps clash with each other or with reaction ids."
                )
            twins[rxn.id] = [
                (name, atom_map, 1.0 / len(maps))
                for name, (_, atom_map) in zip(names, maps)
            ]
        return twins

    def _twin_terms(self, coefficients: Dict[str, float]) -> Dict[str, float]:
        """Replace each twinned reaction in a formula by its twins' sum.

        Returns:
            The coefficients with ``R`` replaced by ``R___1 + R___2 ...``.
        """
        result: Dict[str, float] = {}
        for name, coefficient in coefficients.items():
            for twin, _, _ in self._twins.get(name, [(name, None, 1.0)]):
                result[twin] = result.get(twin, 0.0) + coefficient
        return result

    def _mentions_twinned(self, text: str) -> bool:
        """Tell whether a formula names a reaction written as twins.

        Returns:
            True if a twinned reaction id occurs as a whole token.
        """
        return any(
            re.search(rf"(?<![\w.]){re.escape(rxn_id)}(?![\w.])", text)
            for rxn_id in self._twins
        )

    @staticmethod
    def _coefficients(reaction) -> Dict[str, float]:
        """Return a reaction's signed stoichiometric coefficients.

        Returns:
            Metabolite id to coefficient (negative for reactants).
        """
        if reaction.stoichiometry_dict:
            return dict(reaction.stoichiometry_dict)
        coefficients: Dict[str, float] = defaultdict(float)
        for met_id in reaction.reactants:
            coefficients[met_id] -= 1.0
        for met_id in reaction.products:
            coefficients[met_id] += 1.0
        return dict(coefficients)

    def write(
        self,
        model: FluxomicsData,
        base_path: str,
        experiment_name: Optional[str] = None,
    ) -> None:
        """Write FluxomicsData to MTF files.

        Args:
            model: FluxomicsData to write
            base_path: Path to base filename (without extension).
                       For example: "output/e_coli" will create
                       "output/e_coli.netw", "output/e_coli.linp", etc.
            experiment_name: Name of experiment to write. If None and model
                            has a single experiment, uses that. If None and
                            model has multiple experiments, raises ValueError.

        Raises:
            ValueError: If experiment_name is not found, or if multiple
                experiments exist and experiment_name is None.
        """  # noqa: DOC502 - also raised by the checks it calls
        self._model = model
        base_path = Path(base_path)
        self._metabolite_atom_counts = self._compute_metabolite_atom_counts()
        self._check_coefficients()
        self._twins = self._symmetric_twins()
        self._twin_of = {
            twin: rxn_id
            for rxn_id, twins in self._twins.items()
            for twin, _, _ in twins
        }
        self._measured_formulas = {}

        # Select experiment
        if experiment_name:
            self._experiment = model.get_experiments(experiment_name)
            if not self._experiment:
                raise ValueError(f"Experiment '{experiment_name}' not found")
        elif len(model.experiments) == 1:
            self._experiment = model.experiments[0]
        elif len(model.experiments) > 1:
            raise ValueError(
                "Multiple experiments exist. Please specify experiment_name."
            )
        else:
            self._experiment = None

        # Ensure output directory exists
        base_path.parent.mkdir(parents=True, exist_ok=True)

        # Write each file
        self._write_netw(base_path.with_suffix(".netw"))

        if self._experiment and self._experiment.tracers:
            self._write_linp(base_path.with_suffix(".linp"))

        if self._experiment and self._experiment.measurement:
            if self._experiment.measurement.model.labeling_measurement:
                self._write_miso(base_path.with_suffix(".miso"))
            if self._experiment.measurement.model.flux_measurement:
                self._write_mflux(base_path.with_suffix(".mflux"))

        if (
            model.constraints
            or (self._experiment and self._experiment.constraints)
            or self._twins
            or self._measured_formulas
        ):
            self._write_cnstr(base_path.with_suffix(".cnstr"))

        if self._experiment and self._experiment.simulation:
            self._write_tvar(base_path.with_suffix(".tvar"))

        self._write_opt(base_path.with_suffix(".opt"))

    def _write_opt(self, filepath: Path) -> None:
        """Write .opt file with influx_si command-line options.

        --clownr and --zc handle near-zero fluxes at the starting point
        (e.g. when the stored simulation values are not mass-balanced for
        the chosen F/D parameterisation).  These are standard options used
        by influx_si reference examples.
        """
        if filepath.exists():
            return
        lines = [
            "Id\tComment\tName\tValue",
            "\t\tcommandArgs\t--clownr 1.e-3 --zc 1.e-4",
        ]
        with open(filepath, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

    def _write_netw(self, filepath: Path) -> None:
        """Write .netw file containing reaction network with atom transitions.

        Format: reaction_id: substrate (ATOMS) + substrate (atoms) ->
        product (ATOMS)
        """
        lines = []
        lines.append("# Network definition")
        lines.append("# Generated by fluxomics_data_converter")
        lines.append("#")

        # Group reactions by pathway if available
        reactions_by_pathway: Dict[str, List] = defaultdict(list)
        for reaction in self._model.model.reactions:
            pathway = getattr(reaction, "pathway", None) or "Other"
            reactions_by_pathway[pathway].append(reaction)

        for pathway, reactions in reactions_by_pathway.items():
            lines.append(f"# {pathway}")
            lines.append("# " + "-" * 60)

            for reaction in reactions:
                if reaction.id in self._twins:
                    for twin, atom_map, _ in self._twins[reaction.id]:
                        lines.append(
                            self._format_reaction(reaction, twin, atom_map)
                        )
                else:
                    lines.append(self._format_reaction(reaction))

            lines.append("#")

        # Add drain reactions for sink metabolites (see _sink_metabolites)
        sink_metabolites = self._sink_metabolites()
        if sink_metabolites:
            lines.append(
                "# Drain reactions (auto-generated for sink metabolites)"
            )
            lines.append("# " + "-" * 60)
            for metab_id in sink_metabolites:
                lines.append(self._efflux(f"{metab_id}_out", metab_id, "->>"))
            lines.append("#")

        with open(filepath, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

    def _sink_name(self, base: str) -> str:
        """Name an external product that no model metabolite already uses.

        Returns:
            ``<base>_ext``, or ``<base>_ext2``, ... if that is taken.
        """
        taken = {m.id for m in self._model.model.metabolites}
        name, k = f"{base}_ext", 1
        while name in taken:
            k += 1
            name = f"{base}_ext{k}"
        return name

    def _efflux(self, rxn_id: str, metab_id: str, arrow: str) -> str:
        """Write ``metab -> metab_ext``, the atoms followed into the sink.

        influx_si needs a product on every reaction and the same atoms on
        both sides; the ``_ext`` product only this reaction makes is an
        output to influx_si, so the flux leaves the network.

        Returns:
            The ``.netw`` line.
        """
        sink = self._sink_name(metab_id)
        atom_count = self._atom_count(metab_id)
        if not atom_count:
            return f"{rxn_id}: {metab_id} {arrow} {sink}"
        atoms = "".join(
            "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"[i]
            for i in range(min(atom_count, 52))
        )
        return f"{rxn_id}: {metab_id} ({atoms}) {arrow} {sink} ({atoms})"

    def _format_reaction(
        self,
        reaction,
        rxn_id: Optional[str] = None,
        atom_map: Optional[AtomMap] = None,
    ) -> str:
        """Format a single reaction line for .netw file.

        Args:
            reaction: The model reaction.
            rxn_id: Id to write (a twin's), default the reaction's.
            atom_map: Atom map to write, default the reaction's first.

        Returns:
            The formatted reaction string.
        """
        rxn_id = rxn_id or reaction.id
        reversible = reaction.reversibility

        # Get atom transition if exists
        if atom_map is None:
            atom_mapping = self._model.model.atom_mappings.get(reaction.id)
            if atom_mapping and atom_mapping.maps:
                atom_map = next(iter(atom_mapping.maps.values()))

        # Build reactant and product strings
        coefficients = reaction.unlisted_coefficients()
        reactants_str = self._format_compounds(
            reaction.reactants, atom_map, True, coefficients
        )
        products_str = self._format_compounds(
            reaction.products, atom_map, False, coefficients
        )

        # Build arrow based on reversibility
        arrow = "<->" if reversible else "->>"

        # Handle efflux reactions with no products.  influx_si cannot read
        # an empty right-hand side, and needs balanced atoms: write an
        # external product that only this reaction makes (so influx_si
        # treats it as an output), carrying the reactant's atoms.  13CFLUX
        # fixes the exchange flux of a reaction without products at 0 and
        # leaves the net flux's sign free, which is influx_si's "->"; a
        # "<->" here would make the product a balanced pool.
        if not reaction.products:
            arrow = "->" if reversible else "->>"
            if len(reaction.reactants) == 1 and not coefficients:
                return self._efflux(rxn_id, reaction.reactants[0], arrow)
            return (
                f"{rxn_id}: {reactants_str} {arrow} {self._sink_name(rxn_id)}"
            )

        return f"{rxn_id}: {reactants_str} {arrow} {products_str}"

    def _format_compounds(
        self,
        compounds: List[str],
        atom_map: Optional[AtomMap],
        is_reactant: bool,
        coefficients: Optional[Dict[str, float]] = None,
    ) -> str:
        """Format compounds with atom transitions for .netw file.

        A coefficient from *coefficients* (only unlabelled metabolites, see
        :meth:`_check_coefficients`) is written as ``3*ATP``.

        Returns:
            The formatted compounds string.
        """
        if not compounds:
            return ""

        parts = []
        compound_counts: Dict[str, int] = {}

        for cpd_id in compounds:
            # Track instance for repeated compounds
            compound_counts[cpd_id] = compound_counts.get(cpd_id, 0) + 1
            instance = compound_counts[cpd_id]

            # Get atom letters if atom transition exists
            atoms_str = ""
            if atom_map is not None:
                if is_reactant:
                    # For reactants, collect atoms that are sources
                    atoms = self._get_reactant_atoms(atom_map, cpd_id, instance)
                else:
                    # For products, collect atoms that are targets
                    atoms = self._get_product_atoms(atom_map, cpd_id, instance)

                if atoms:
                    atoms_str = f" ({atoms})"

            coefficient = (coefficients or {}).get(cpd_id)
            prefix = (
                f"{decimal(abs(coefficient))}*"
                if coefficient is not None
                else ""
            )
            parts.append(f"{prefix}{cpd_id}{atoms_str}")

        return " + ".join(parts)

    def _get_reactant_atoms(self, atom_map, cpd_id: str, instance: int) -> str:
        """Get atom letter notation for a reactant compound.

        Returns:
            The atom letter string for the reactant.
        """
        # Build a mapping from (cpd, instance, atom_idx) -> letter
        # based on the product side mappings

        # First, collect all reactant atoms used in products
        reactant_atoms: Dict[Tuple[str, int, int], str] = {}
        letters = (
            "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
        )
        letter_idx = 0

        # Iterate through all product atoms in order
        sorted_product_atoms = sorted(
            atom_map.mapping.keys(), key=lambda a: (a.mol, a.instance, a.index)
        )

        # Assign letters based on first appearance in products
        for prod_addr in sorted_product_atoms:
            src_addr = atom_map.mapping[prod_addr]
            key = (src_addr.mol, src_addr.instance, src_addr.index)
            if key not in reactant_atoms:
                if letter_idx < len(letters):
                    reactant_atoms[key] = letters[letter_idx]
                    letter_idx += 1

        # Now collect atoms for this specific reactant
        atoms = []
        for (mol, inst, idx), letter in sorted(
            reactant_atoms.items(), key=lambda x: x[0][2]
        ):
            if mol == cpd_id and inst == instance:
                atoms.append((idx, letter))

        # Sort by atom index and return letters
        atoms.sort(key=lambda x: x[0])
        return "".join(letter for _, letter in atoms)

    def _get_product_atoms(self, atom_map, cpd_id: str, instance: int) -> str:
        """Get atom letter notation for a product compound.

        Returns:
            The atom letter string for the product.
        """
        # Same letter assignment as reactants
        reactant_atoms: Dict[Tuple[str, int, int], str] = {}
        letters = (
            "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
        )
        letter_idx = 0

        sorted_product_atoms = sorted(
            atom_map.mapping.keys(), key=lambda a: (a.mol, a.instance, a.index)
        )

        for prod_addr in sorted_product_atoms:
            src_addr = atom_map.mapping[prod_addr]
            key = (src_addr.mol, src_addr.instance, src_addr.index)
            if key not in reactant_atoms:
                if letter_idx < len(letters):
                    reactant_atoms[key] = letters[letter_idx]
                    letter_idx += 1

        # Now collect atoms for this specific product in product order
        atoms = []
        for prod_addr in sorted_product_atoms:
            if prod_addr.mol == cpd_id and prod_addr.instance == instance:
                src_addr = atom_map.mapping[prod_addr]
                key = (src_addr.mol, src_addr.instance, src_addr.index)
                letter = reactant_atoms.get(key, "?")
                atoms.append((prod_addr.index, letter))

        # Sort by atom index and return letters
        atoms.sort(key=lambda x: x[0])
        return "".join(letter for _, letter in atoms)

    def _write_linp(self, filepath: Path) -> None:
        r"""Write .linp file containing tracer specifications.

        Format (TSV): Id\tComment\tSpecie\tIsotopomer\tValue

        influx_si has no purity setting: it feeds exactly the isotopomers
        listed.  A tracer whose labels carry a purity (which in 13CFLUX also
        gives the unlabelled positions natural ¹³C abundance) is therefore
        written as the full mixture it stands for (see
        :meth:`Tracers.isotopomer_fractions`).
        """
        lines = []
        lines.append("Id\tComment\tSpecie\tIsotopomer\tValue")

        if self._experiment and self._experiment.tracers:
            for tracer in self._experiment.tracers:
                metabolite = tracer.metabolite
                if any(label.purity is not None for label in tracer.labels):
                    fractions = tracer.isotopomer_fractions().items()
                else:
                    fractions = [
                        (label.labeled_pattern, label.fraction)
                        for label in tracer.labels
                    ]
                for isotopomer, fraction in fractions:
                    lines.append(f"\t\t{metabolite}\t{isotopomer}\t{fraction}")

        with open(filepath, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

    def _write_miso(self, filepath: Path) -> None:
        r"""Write .miso file containing MS isotopomer measurements.

        Format (TSV):
        Id\tComment\tSpecie\tFragment\tDataset\tIsospecies\tValue\tSD\tTime
        """
        lines = []
        lines.append(
            "Id\tComment\tSpecie\tFragment\tDataset\tIsospecies\tValue\tSD\tTime"
        )

        if (
            self._experiment
            and self._experiment.measurement
            and self._experiment.measurement.model.labeling_measurement
        ):
            labeling = self._experiment.measurement.model.labeling_measurement
            data = (
                self._experiment.measurement.data.data
                if self._experiment.measurement.data
                else []
            )

            # Build a lookup from datum id to datum
            {d.id: d for d in data}

            for group in labeling.groups:
                # Parse group expression to get metabolite and fragment
                expression = (
                    group.expression.textual if group.expression else group.id
                )

                # Parse expression like "Ala[2,3]" or "AKG"
                metabolite, fragment = self._parse_ms_expression(expression)

                # Find all data points for this group
                # Group ID format varies, so we search for matching data
                for datum in data:
                    if datum.id.startswith(group.id):
                        # Extract isospecies: prefer "group:M0" id split,
                        # fall back to datum.weight field (FML-parsed datums).
                        parts = datum.id.split(":")
                        if len(parts) > 1:
                            isospecies = parts[-1]
                        elif datum.weight is not None:
                            isospecies = f"M{datum.weight}"
                        else:
                            isospecies = ""

                        time_str = (
                            str(datum.time) if datum.time is not None else ""
                        )

                        lines.append(
                            f"\t\t{metabolite}\t{fragment}\t{group.id}\t{isospecies}\t"
                            f"{datum.value}\t{datum.stddev}\t{time_str}"
                        )

        with open(filepath, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

    def _parse_ms_expression(self, expression: str) -> Tuple[str, str]:
        """Parse an MS expression into (metabolite, fragment).

        Handles expressions like 'Ala[2,3]' or 'F[1,2,3]#M0,1,2,3'.

        Strips the optional '#M...' MDV-weight suffix used by x3cflux / 13CFlux2
        before parsing, so both 'F[1,2,3]' and 'F[1,2,3]#M0,1,2,3' are handled.

        Returns:
            A tuple of (metabolite, fragment).
        """
        import re

        # Strip optional x3cflux MDV-weight suffix:
        # 'F[1,2,3]#M0,1,2,3' -> 'F[1,2,3]'
        expression = expression.split("#")[0].strip()

        # Match patterns like "Ala[2,3]" or "Ala[2+3]" or "AKG"
        match = re.match(r"^(\w+)(?:\[([^\]]+)\])?$", expression)
        if match:
            metabolite = match.group(1)
            fragment_spec = match.group(2)

            if fragment_spec:
                # Expand range notation "2-4" -> "2,3,4";
                # normalise "2+3" -> "2,3"
                fragment = self._expand_fragment_spec(fragment_spec)
            else:
                # Full molecule — derive from atom count if available
                try:
                    metabolite_obj = self._model.model.metabolites[metabolite]
                    atom_count = metabolite_obj.atoms
                except (KeyError, IndexError):
                    atom_count = None
                if atom_count:
                    fragment = ",".join(
                        str(i) for i in range(1, atom_count + 1)
                    )
                else:
                    fragment = ""

            return metabolite, fragment

        return expression, ""

    @staticmethod
    def _expand_fragment_spec(spec: str) -> str:
        """Expand a fragment spec into a comma-separated position list.

        Handles three notations:
        - ``"2,3,4"``  → ``"2,3,4"``  (passthrough)
        - ``"2+3+4"``  → ``"2,3,4"``  (+ → ,)
        - ``"2-4"``    → ``"2,3,4"``  (range expansion)
        - ``"1,3-5,7"``→ ``"1,3,4,5,7"``  (mixed)

        Returns:
            The expanded comma-separated position list.
        """
        import re

        positions: list[int] = []
        # Split on commas or '+' first
        for token in re.split(r"[,+]", spec):
            token = token.strip()
            if not token:
                continue
            range_match = re.match(r"^(\d+)-(\d+)$", token)
            if range_match:
                lo, hi = int(range_match.group(1)), int(range_match.group(2))
                positions.extend(range(lo, hi + 1))
            else:
                try:
                    positions.append(int(token))
                except ValueError:
                    pass

        return ",".join(str(p) for p in positions) if positions else spec

    def _write_mflux(self, filepath: Path) -> None:
        r"""Write .mflux file containing flux measurements.

        Format (TSV): Id\tComment\tFlux\tValue\tSD

        The Flux column names one flux.  A measurement of a formula, such as
        FluxML's ``R63-R63b``, measures a flux named after the measurement
        (``fp_1``) that a NET equality in ``.cnstr`` defines
        (``fp_1 - R63 + R63b == 0``), which is how influx_si models such
        measurements.
        """
        lines = []
        lines.append("Id\tComment\tFlux\tValue\tSD")

        if (
            self._experiment
            and self._experiment.measurement
            and self._experiment.measurement.model.flux_measurement
        ):
            flux_meas = self._experiment.measurement.model.flux_measurement
            data = (
                self._experiment.measurement.data.data
                if self._experiment.measurement.data
                else []
            )

            # Build a lookup from datum id to datum
            datum_lookup = {d.id: d for d in data}

            for net_flux in flux_meas.net_fluxes:
                flux_id = net_flux.id
                expression = (
                    net_flux.expression.textual
                    if net_flux.expression
                    else flux_id
                )

                # Find matching datum
                datum = datum_lookup.get(flux_id)
                if datum:
                    value, sd = datum.value, datum.stddev
                    terms = linear_terms(expression)
                    if terms and terms != {expression.strip(): 1.0}:
                        expression = self._measured_flux(flux_id, terms)
                    elif self._mentions_twinned(expression):
                        expression, share = self._measured_twin(expression)
                        value, sd = value * share, sd * share
                    lines.append(f"\t\t{expression}\t{value}\t{sd}")

        with open(filepath, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

    def _measured_flux(
        self, measurement_id: str, terms: Dict[str, float]
    ) -> str:
        """Name the flux a formula measurement measures (see _write_mflux).

        Returns:
            The measurement's id, or ``meas_<k>`` when that id is not a
            usable, unused flux name.
        """
        taken = (
            {r.id for r in self._model.model.reactions}
            | set(self._twin_of)
            | {m.id for m in self._model.model.metabolites}
            | set(self._measured_formulas)
        )
        name = measurement_id
        k = len(self._measured_formulas)
        while name in taken or not re.fullmatch(r"[A-Za-z_][\w.]*", name):
            k += 1
            name = f"meas_{k}"
        self._measured_formulas[name] = terms
        return name

    def _measured_twin(self, expression: str) -> Tuple[str, float]:
        """Move a flux measurement of a twinned reaction onto its first twin.

        ``.mflux`` names one flux.  The twins share the reaction's flux
        equally, so ``R = v ± s`` is exactly ``R___1 = v/n ± s/n``.

        Returns:
            The first twin's id and its share of the flux.

        Raises:
            ValueError: If the measurement is not of a single reaction.
        """
        terms = relation_terms(expression)
        coefficients = terms[0] if terms else {}
        if len(coefficients) == 1:
            ((name, coefficient),) = coefficients.items()
            if coefficient == 1.0 and name in self._twins:
                twin, _, share = self._twins[name][0]
                return twin, share
        raise ValueError(
            f"Flux measurement {expression!r} involves a reaction written as "
            f"twins; .mflux can only measure a single reaction."
        )

    def _write_cnstr(self, filepath: Path) -> None:
        r"""Write .cnstr file containing constraints.

        Format (TSV): Id\tComment\tKind\tFormula\tOperator\tValue
        """
        lines = []
        lines.append("Id\tComment\tKind\tFormula\tOperator\tValue")

        # Collect constraints from model level
        constraints = self._model.constraints

        # Also check experiment-level constraints
        if self._experiment and self._experiment.constraints:
            if constraints:
                # Merge constraints (experiment takes precedence)
                pass  # For now, just use model constraints
            else:
                constraints = self._experiment.constraints

        if constraints:
            # Write NET constraints
            if constraints.net and constraints.net.formulas:
                for formula in constraints.net.formulas:
                    op, lhs, rhs = self._constraint_row(formula.expression)
                    lines.append(f"\t\tNET\t{lhs}\t{op}\t{rhs}")

            # Write XCH constraints
            if constraints.xch and constraints.xch.formulas:
                for formula in constraints.xch.formulas:
                    op, lhs, rhs = self._constraint_row(formula.expression)
                    lines.append(f"\t\tXCH\t{lhs}\t{op}\t{rhs}")

        # Define the fluxes that formula measurements measure
        for name, terms in self._measured_formulas.items():
            definition = {name: 1.0}
            for flux, coefficient in self._twin_terms(terms).items():
                definition[flux] = definition.get(flux, 0.0) - coefficient
            formula, value = formula_text(definition)
            lines.append(f"\t\tNET\t{formula}\t==\t{value}")

        # Tie each reaction's twins together (see _symmetric_twins)
        reversible = {
            r.id: r.reversibility for r in self._model.model.reactions
        }
        for rxn_id, twins in self._twins.items():
            first = twins[0][0]
            for twin, _, _ in twins[1:]:
                lines.append(f"\t\tNET\t{first} - {twin}\t==\t0")
                if reversible[rxn_id]:
                    lines.append(f"\t\tXCH\t{first} - {twin}\t==\t0")

        with open(filepath, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

    def _constraint_row(self, expression: str) -> Tuple[str, str, str]:
        """Split a constraint into ``.cnstr`` columns.

        influx_si wants every flux in the Formula column and a number in
        the Value column, so ``0.488*R67 = bmAla`` is written as
        ``0.488*R67 - bmAla == 0``.  A reaction written as twins is
        replaced by their sum (``R`` becomes ``R___1 + R___2``).

        Returns:
            A tuple of (operator, formula, value).

        Raises:
            ValueError: If a constraint on a twinned reaction is not linear.
        """
        terms = relation_terms(expression)
        if terms is None:
            if self._mentions_twinned(expression):
                raise ValueError(
                    f"Constraint {expression!r} involves a reaction written "
                    f"as twins but is not a linear formula, so it cannot be "
                    f"rewritten over the twins."
                )
            return self._parse_constraint_expression(expression)
        coefficients, op = terms
        formula, value = formula_text(self._twin_terms(coefficients))
        return op, formula, value

    def _parse_constraint_expression(
        self, expression: str
    ) -> Tuple[str, str, str]:
        """Parse constraint expression into (operator, lhs, rhs).

        Returns:
            A tuple of (operator, lhs, rhs).
        """
        import re

        # Try to match patterns like "A = B" or "A == B" or "A >= B" or "A <= B"
        match = re.match(r"^(.+?)\s*(==|>=|<=|=)\s*(.+)$", expression)
        if match:
            lhs = match.group(1).strip()
            # influx_si knows ==, >= and <= only
            op = "==" if match.group(2) == "=" else match.group(2)
            rhs = match.group(3).strip()
            return op, lhs, rhs

        # No operator found - return as formula with ==0
        return "==", expression, "0"

    def _compute_dependent_fluxes(self) -> set:
        """Determine which net fluxes should be Dependent (D) in .tvar.

        Strategy: reactions with zero stored simulation value are D (they are
        computed from mass balance); reactions with non-zero stored values are F
        (they are the free parameters, matching the original model's intent).
        Drain reactions are always D.  If the zero-valued reactions do not form
        a valid (non-singular) basis, QR with column pivoting is used as a
        fallback.

        Returns:
            A set of reaction IDs that should be Dependent.
        """
        import numpy as np
        from scipy.linalg import qr

        reactions = list(self._model.model.reactions)
        n_rxn = len(reactions)
        rxn_names = [r.id for r in reactions]
        metabolites = list(self._model.model.metabolites)
        met_idx = {m.id: i for i, m in enumerate(metabolites)}

        input_pools = {
            t.metabolite for exp in self._model.experiments for t in exp.tracers
        }
        sink_mets = self._sink_metabolites()
        drain_ids = [f"{m}_out" for m in sink_mets]
        all_rxn_names = rxn_names + drain_ids
        n_all = len(all_rxn_names)

        # Build stoichiometric matrix (internal metabolites only)
        S = np.zeros((len(metabolites), n_all))
        for j, rxn in enumerate(reactions):
            for met_id, coefficient in self._coefficients(rxn).items():
                if met_id in met_idx:
                    S[met_idx[met_id], j] += coefficient
        for k, met_id in enumerate(sink_mets):
            if met_id in met_idx:
                S[met_idx[met_id], n_rxn + k] -= 1.0

        int_row_indices = [
            i for i, m in enumerate(metabolites) if m.id not in input_pools
        ]
        S_int = S[int_row_indices, :]
        n_int = len(int_row_indices)

        # Stored simulation values: zero-valued reactions are candidates for D
        stored_vals: Dict[str, float] = {
            name: abs(value or 0.0)
            for name, kind, value in self._reaction_flux_values()
            if kind == "NET"
        }

        # D candidates: zero-valued reactions + drain reactions
        threshold = 1e-9
        dependent: set = set(drain_ids)
        for rxn_name in rxn_names:
            if stored_vals.get(rxn_name, 0.0) <= threshold:
                dependent.add(rxn_name)

        # Validate: the D columns must span rank(S_int) rows
        d_cols = [i for i, n in enumerate(all_rxn_names) if n in dependent]
        rank_needed = int(np.linalg.matrix_rank(S_int)) if n_int > 0 else 0

        if (
            len(d_cols) == 0
            or int(np.linalg.matrix_rank(S_int[:, d_cols])) < rank_needed
        ):
            # Fallback: QR on uncovered rows to supplement D
            covered: set = set()
            for row_i in range(n_int):
                if any(S_int[row_i, c] != 0 for c in d_cols):
                    covered.add(row_i)
            uncovered = [i for i in range(n_int) if i not in covered]
            non_d_cols = [i for i in range(n_all) if i not in set(d_cols)]
            if uncovered and non_d_cols:
                S_uncov = S_int[np.ix_(uncovered, non_d_cols)]
                try:
                    _, _, perm = qr(S_uncov, pivoting=True)
                    r_uncov = int(np.linalg.matrix_rank(S_uncov))
                    for p in perm[: min(r_uncov, len(uncovered))]:
                        dependent.add(all_rxn_names[non_d_cols[p]])
                except Exception:
                    pass

        return dependent

    def _reaction_flux_values(
        self,
    ) -> List[Tuple[str, str, Optional[float]]]:
        """Return the stored flux values per model reaction and kind.

        A value stored for a twin (FluxML stores a variant reaction's values
        under ``R24___1``) is the twin's share of its reaction's flux, so it
        is scaled up to the reaction; one twin per reaction and kind is
        enough.

        Returns:
            ``(reaction id, "NET" or "XCH", value)`` in stored order.
        """
        if not (
            self._experiment
            and self._experiment.simulation
            and self._experiment.simulation.variables
        ):
            return []
        result = []
        seen = set()
        for fv in self._experiment.simulation.variables.flux_values:
            kind = "XCH" if fv.type == "xch" else "NET"
            name, value = fv.flux, fv.value
            if name in self._twin_of:
                rxn_id = self._twin_of[name]
                share = next(
                    w for twin, _, w in self._twins[rxn_id] if twin == name
                )
                name, value = rxn_id, None if value is None else value / share
            if (name, kind) not in seen:
                seen.add((name, kind))
                result.append((name, kind, value))
        return result

    def _solve_balanced_starting_values(
        self,
        dependent_ids: set,
        flux_values: list,
        drain_ids: list,
    ) -> Dict[str, float]:
        """Compute mass-balanced D starting values from stored F values.

        Solves S[:,D]*v_D = -S[:,F]*v_F (S*v=0 with F values from simulation).
        Any near-zero fluxes at the starting point are handled by influx_si's
        --clownr option written to the .opt file.

        Returns:
            A dict mapping flux name to balanced starting value.
        """
        import numpy as np

        reactions = list(self._model.model.reactions)
        n_rxn = len(reactions)
        rxn_names = [r.id for r in reactions]
        metabolites = list(self._model.model.metabolites)
        met_idx = {m.id: i for i, m in enumerate(metabolites)}

        input_pools = {
            t.metabolite for exp in self._model.experiments for t in exp.tracers
        }
        sink_mets = self._sink_metabolites()

        all_rxn_names = rxn_names + drain_ids
        n_all = len(all_rxn_names)

        S = np.zeros((len(metabolites), n_all))
        for j, rxn in enumerate(reactions):
            for met_id, coefficient in self._coefficients(rxn).items():
                if met_id in met_idx:
                    S[met_idx[met_id], j] += coefficient
        for k, met_id in enumerate(sink_mets):
            if met_id in met_idx:
                S[met_idx[met_id], n_rxn + k] -= 1.0

        int_rows = [
            i for i, m in enumerate(metabolites) if m.id not in input_pools
        ]
        S_int = S[int_rows, :]

        stored = {
            name: (value or 0.0)
            for name, kind, value in flux_values
            if kind == "NET"
        }
        d_cols = [i for i, n in enumerate(all_rxn_names) if n in dependent_ids]
        f_cols = [
            i for i, n in enumerate(all_rxn_names) if n not in dependent_ids
        ]
        d_names = [all_rxn_names[i] for i in d_cols]
        f_names = [all_rxn_names[i] for i in f_cols]

        # Measured flux values — used as fallback anchors
        measured: Dict[str, float] = {}
        if (
            self._experiment
            and self._experiment.measurement
            and self._experiment.measurement.model.flux_measurement
            and self._experiment.measurement.data
        ):
            data_map = {
                d.id: d.value for d in self._experiment.measurement.data.data
            }
            for (
                nf
            ) in self._experiment.measurement.model.flux_measurement.net_fluxes:
                v = data_map.get(nf.id)
                if v is not None:
                    measured[nf.id] = float(v)

        def _compute_d(f_vals: Dict[str, float]) -> Dict[str, float]:
            v_f = np.array([f_vals.get(n, 0.0) for n in f_names])
            try:
                v_d, *_ = np.linalg.lstsq(
                    S_int[:, d_cols], -S_int[:, f_cols] @ v_f, rcond=None
                )
            except Exception:
                v_d = np.zeros(len(d_cols))
            res = {n: float(f_vals.get(n, 0.0)) for n in f_names}
            res.update({d_names[i]: float(v_d[i]) for i in range(len(d_cols))})
            return res

        result = _compute_d({n: stored.get(n, 0.0) for n in f_names})

        # If any D drain flux is ≤ 0, fall back: measured F values stay,
        # non-measured free fluxes are set to 0 to get feasible D
        # starting values.
        drain_d = [n for n in d_names if n in drain_ids]
        if any(result.get(n, 0.0) <= 1e-9 for n in drain_d):
            f_fallback = {n: measured.get(n, 0.0) for n in f_names}
            result2 = _compute_d(f_fallback)
            if all(result2.get(n, 0.0) > 1e-9 for n in drain_d):
                result = result2

        return result

    def _write_tvar(self, filepath: Path) -> None:
        r"""Write .tvar file containing variable types and starting values.

        Format (TSV): Id\tComment\tName\tKind\tType\tValue

        Type assignment (influx_si only supports F and D; C is reserved for
        fluxes without measurements — measured fluxes must be F or D):
          D — fluxes computed from F fluxes via S*v=0 mass balance
          F — free parameters the optimizer searches over
        """
        lines = []
        lines.append("Id\tComment\tName\tKind\tType\tValue")

        if self._experiment and self._experiment.simulation:
            sim = self._experiment.simulation

            if sim.variables:
                # Drain reactions (auto-generated sinks)
                sink_ids_ = self._sink_metabolites()
                drain_ids_ = [f"{m}_out" for m in sink_ids_]

                # QR-based F/D assignment from stoichiometric null space
                dependent_ids = self._compute_dependent_fluxes()

                # Compute mass-balanced starting values
                # (solve S[:,D]*v_D = -S[:,F]*v_F)
                flux_values = self._reaction_flux_values()
                balanced = self._solve_balanced_starting_values(
                    dependent_ids,
                    flux_values,
                    drain_ids_,
                )

                # Write flux rows (F or D only — C is not valid for any
                # flux here).  The balance gives net values only.
                for flux_name, kind, stored in flux_values:
                    fdc = "D" if flux_name in dependent_ids else "F"
                    value = stored or 0.0
                    if kind == "NET":
                        value = balanced.get(flux_name, value)
                    # A twinned reaction: its first twin takes the type,
                    # the others follow from the .cnstr equalities
                    rows = [
                        (twin, fdc if i == 0 else "D", value * share)
                        for i, (twin, _, share) in enumerate(
                            self._twins.get(flux_name, [(flux_name, None, 1.0)])
                        )
                    ]
                    for name, row_type, row_value in rows:
                        lines.append(
                            f"\t\t{name}\t{kind}\t{row_type}\t{row_value}"
                        )

                # Drain-reaction entries (always D, value from balanced solve)
                for sink_id in sink_ids_:
                    drain_name = f"{sink_id}_out"
                    value = balanced.get(drain_name, 0.0)
                    lines.append(f"\t\t{drain_name}\tNET\tD\t{value}")

                # Write metabolite size values (if any)
                for met_val in sim.variables.metabolitesize_values:
                    met_name = met_val.metabolite
                    var_type = met_val.type or "F"
                    value = met_val.value if met_val.value is not None else ""

                    lines.append(f"\t\t{met_name}\tMETAB\t{var_type}\t{value}")

        with open(filepath, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")


def write_mtf(
    model: FluxomicsData,
    base_path: str,
    experiment_name: Optional[str] = None,
) -> None:
    """Convenience function to write FluxomicsData to MTF files.

    Args:
        model: FluxomicsData to write
        base_path: Path to base filename (without extension)
        experiment_name: Name of experiment to write (optional)
    """
    writer = MTFWriter()
    writer.write(model, base_path, experiment_name)
