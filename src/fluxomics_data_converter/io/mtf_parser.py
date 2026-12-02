"""MTF (Metabolic Text Format) parser for influx_si format.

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
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from collections import defaultdict
import pandas as pd

from ..core.core import (
    FluxomicsData,
    Metadata,
    MetabolicNetworkModel,
    LabelingExperiments,
)
from ..core.common import DictList, TextualOrMath, ErrorModel
from ..model.metabolite import Metabolite
from ..model.reaction import Reaction
from ..model.atom_mapping import AtomTransition
from ..model.constraint import (
    Constraints,
    NetConstraints,
    ExchangeConstraints,
    ConstraintFormula,
)
from ..experiment.tracer import Tracers, LabelComposition
from ..experiment.measurement import (
    Measurement,
    MeasurementModel,
    MeasurementData,
    LabelingMeasurement,
    FluxMeasurement,
    MetaboliteSizeMeasurement,
    MetaboliteSize,
    Group,
    NetFlux,
    Datum,
)
from ..output.simulation import (
    Simulation,
    Variables,
    FluxValue,
    MetaboliteSizeValue,
)
from ._linear import formula_text, relation_terms


class MTFParser:
    """Parser for MTF (Metabolic Text Format) files used by influx_si.

    MTF is a multi-file format. Each model is represented as a set of plain
    text files sharing the same base name but with different extensions::

        model.netw   — reaction network and atom transitions  (required)
        model.linp   — label input (tracer fractions)
        model.miso   — MS isotopomer measurements
        model.mflux  — flux measurements
        model.mmet   — metabolite pool-size measurements
        model.cnstr  — stoichiometric constraints
        model.tvar   — flux/metabolite variable types and initial values
        model.opt    — solver options (parsed but not used)

    Example::

        parser = MTFParser()
        model = parser.parse("data/ecoli")          # base path
        model = parser.parse("data/ecoli.netw")     # or the .netw file itself

    Reaction arrow conventions
    --------------------------
    - ``->``  : irreversible (net flux unconstrained)
    - ``->>`` : irreversible, net flux ≥ 0 (auto-generates a constraint)
    - ``<->`` : reversible (bidirectional)
    - ``<->>`` : reversible, net flux ≥ 0 (auto-generates a constraint)
    """

    # File extensions in MTF format
    EXTENSIONS = {
        "netw": ".netw",
        "linp": ".linp",
        "miso": ".miso",
        "mflux": ".mflux",
        "mmet": ".mmet",
        "cnstr": ".cnstr",
        "tvar": ".tvar",
        "opt": ".opt",
    }

    def __init__(self):
        """Initialise parser state; call parse() to read MTF files."""
        self._metabolites: Dict[str, Metabolite] = {}
        self._reactions: Dict[str, Reaction] = {}
        self._atom_mappings: Dict[str, AtomTransition] = {}
        # Track reactions with <->> arrow (reversible but net flux >= 0)
        self._net_positive_reactions: List[str] = []
        # Twin reaction id -> (merged reaction id, flux share); see
        # _merge_twins
        self._twin_share: Dict[str, Tuple[str, float]] = {}

    def parse(self, base_path: str) -> FluxomicsData:
        """Parse MTF files and return a FluxomicsData.

        Args:
            base_path: Path to base filename (without extension) or
                any MTF file.
                       For example: "model/e_coli" or "model/e_coli.netw"

        Returns:
            FluxomicsData containing the parsed data

        Raises:
            FileNotFoundError: If the required .netw file does not exist.
        """
        base_path = Path(base_path)

        # If given a file with extension, strip it to get base path
        if base_path.suffix in self.EXTENSIONS.values():
            base_path = base_path.with_suffix("")

        # Check that at least .netw file exists
        netw_path = base_path.with_suffix(".netw")
        if not netw_path.exists():
            raise FileNotFoundError(f"Network file not found: {netw_path}")

        # Parse network file (required); the constraints say which
        # reactions are twins of one symmetric reaction
        self._parse_network(netw_path)
        constraints = self._parse_constraints(base_path)

        # Build Model from parsed network
        model = MetabolicNetworkModel(
            metabolites=DictList(list(self._metabolites.values())),
            reactions=DictList(list(self._reactions.values())),
            atom_mappings=self._atom_mappings,
        )

        # Parse optional files
        tracers = self._parse_label_input(base_path)
        measurement = self._parse_measurements(base_path)
        constraints, measurement = self._inline_measured_fluxes(
            constraints, measurement
        )
        simulation = self._parse_variables(base_path)

        # Create experiment if we have any experimental data
        experiments = []
        if tracers or measurement or simulation:
            experiment = LabelingExperiments(
                name=base_path.stem,
                stationary=True,
                tracers=tracers or [],
                constraints=constraints,
                measurement=measurement,
                simulation=simulation,
            )
            experiments.append(experiment)

        # Create metadata
        metadata = Metadata(
            name=base_path.stem,
            comment=f"Imported from MTF format: {base_path.name}",
        )

        return FluxomicsData(
            model=model,
            metadata=metadata,
            constraints=constraints,
            experiments=experiments,
        )

    def _parse_network(self, filepath: Path) -> None:
        r"""Parse .netw file containing reaction network with atom transitions.

        Format: reaction_id:\tsubstrate (ATOMS) + substrate (atoms) ->
        product (ATOMS)
        - -> for irreversible reactions
        - <-> for reversible reactions
        - Atom transitions in parentheses using letter notation
        """
        self._metabolites = {}
        self._reactions = {}
        self._atom_mappings = {}
        self._net_positive_reactions = []
        self._twin_share = {}

        with open(filepath, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                # Skip comments and empty lines
                if not line or line.startswith("#"):
                    continue

                # Parse reaction line
                reaction = self._parse_reaction_line(line)
                if reaction:
                    rxn_obj, atom_mapping = reaction
                    self._reactions[rxn_obj.id] = rxn_obj
                    if atom_mapping:
                        self._atom_mappings[rxn_obj.id] = atom_mapping

    def _parse_reaction_line(
        self, line: str
    ) -> Optional[Tuple[Reaction, Optional[AtomTransition]]]:
        """Parse a single reaction line from .netw file.

        Returns:
            Tuple of (Reaction, AtomTransition) or None if line is invalid

        Arrow types (from influx_si documentation):
            ->   : non-reversible (exchange flux = 0, net flux can be +/-)
            ->>  : non-reversible with non-negative net flux (net flux >= 0)
            <->  : reversible
            <->> : reversible but net flux must be non-negative
        """
        # Match reaction format: id:\tsubstrates -> products
        # Order matters: match longer patterns first (<->>, ->>)
        # before shorter (<->, ->)
        # The product side uses ``.*`` (not ``.+``) so drain/output reactions
        # written with an empty product side (e.g. ``R64: PDO <->``) still
        # parse; otherwise they are dropped and any flux variable that
        # references them fails validation on round-trip.
        match = re.match(r"^(\S+):\s*(.+?)\s*(<->>|<->|->>|->)\s*(.*)$", line)
        if not match:
            return None

        rxn_id = match.group(1)
        reactants_str = match.group(2)
        arrow = match.group(3)
        products_str = match.group(4)

        # <-> and <->> are reversible; -> and ->> are not
        reversible = arrow in ("<->", "<->>")

        # Track reactions with <->> arrow (reversible but net flux >= 0)
        # These need an automatic constraint: rxn_id >= 0
        if arrow == "<->>":
            self._net_positive_reactions.append(rxn_id)

        # Parse reactants and products with atom transitions
        reactants, reactant_atoms, reactant_coeffs = self._parse_compounds(
            reactants_str
        )
        products, product_atoms, product_coeffs = self._parse_compounds(
            products_str
        )

        # Create metabolites if not already defined
        for cpd_id in reactants + products:
            if cpd_id not in self._metabolites:
                self._metabolites[cpd_id] = Metabolite(id=cpd_id)

        # Create reaction
        reaction = Reaction(
            id=rxn_id,
            reactants=reactants,
            products=products,
            reversibility=reversible,
        )
        if any(c != 1.0 for c in reactant_coeffs + product_coeffs):
            stoichiometry: Dict[str, float] = defaultdict(float)
            for cpd_id, coefficient in zip(reactants, reactant_coeffs):
                stoichiometry[cpd_id] -= coefficient
            for cpd_id, coefficient in zip(products, product_coeffs):
                stoichiometry[cpd_id] += coefficient
            reaction = reaction.with_stoichiometry(dict(stoichiometry))

        # Create atom transition if atoms are specified
        atom_mapping = None
        if reactant_atoms and product_atoms:
            atom_mapping = self._create_atom_mapping(
                rxn_id, reactants, products, reactant_atoms, product_atoms
            )

        return reaction, atom_mapping

    def _parse_compounds(
        self, compounds_str: str
    ) -> Tuple[List[str], List[Tuple[str, str]], List[float]]:
        """Parse compounds string with optional atom transitions.

        A stoichiometric coefficient precedes the id, separated by ``*`` or
        a space (``3*ATP ()``, ``3.0 ATP``); influx_si allows it only on
        metabolites without label atoms.

        Args:
            compounds_str: String like "A (abc) + B (def)"

        Returns:
            Tuple of (compound_ids, [(compound_id, atoms), ...],
            coefficients), the coefficients aligned with the ids.
        """
        compound_ids = []
        compound_atoms = []
        coefficients = []

        # Split by + and parse each compound
        parts = compounds_str.split("+")

        for part in parts:
            part = part.strip()

            # Match compound with optional coefficient and atom transition:
            # "Compound(atoms)", "Compound (atoms)", "3*Compound ()"
            match = re.match(
                r"^(?:(\d+\.?\d*|\.\d+)\s*[*\s]\s*)?(\S+?)(?:\s*\(([^)]*)\))?$",
                part,
            )
            if match:
                cpd_id = match.group(2)
                atoms = match.group(3) or ""

                compound_ids.append(cpd_id)
                coefficients.append(float(match.group(1) or 1.0))
                if atoms:
                    compound_atoms.append((cpd_id, atoms))

        return compound_ids, compound_atoms, coefficients

    def _create_atom_mapping(
        self,
        rxn_id: str,
        reactants: List[str],
        products: List[str],
        reactant_atoms: List[Tuple[str, str]],
        product_atoms: List[Tuple[str, str]],
    ) -> AtomTransition:
        """Create AtomTransition from letter notation.

        Args:
            rxn_id: Reaction ID
            reactants: Ordered list of reactant IDs
            products: Ordered list of product IDs
            reactant_atoms: List of (compound_id, atom_letters) tuples
            product_atoms: List of (compound_id, atom_letters) tuples

        Returns:
            AtomTransition object
        """
        # Use the static method from AtomTransition to parse letter notation
        atom_map = AtomTransition.parse_letter_notation(
            reactant_atoms, product_atoms
        )

        # Create single-map AtomTransition
        return AtomTransition(
            reaction_id=rxn_id,
            reactants=reactants,
            products=products,
            maps={rxn_id: atom_map},
            weights={rxn_id: 1.0},
        )

    def _parse_constraints(self, base_path: Path) -> Optional[Constraints]:
        r"""Parse .cnstr file containing constraints.

        Format (TSV): Id\tComment\tKind\tFormula\tOperator\tValue
        - Kind: NET or XCH
        - Operator: ==, >=, <=

        Also adds automatic constraints for <->> reactions (net flux >= 0).

        Returns:
            A Constraints object, or None if no constraints were found.

        Raises:
            ValueError: If an error occurs while parsing the .cnstr file.
        """
        net_formulas = []
        xch_formulas = []

        cnstr_path = base_path.with_suffix(".cnstr")
        if cnstr_path.exists():
            try:
                df = _read_table(
                    cnstr_path,
                    ["Id", "Comment", "Kind", "Formula", "Operator", "Value"],
                )

                for _, row in df.iterrows():
                    kind = str(row.get("Kind", "")).strip().upper()
                    formula = str(row.get("Formula", "")).strip()
                    operator = str(row.get("Operator", "")).strip()
                    value = row.get("Value", "")

                    if not formula or pd.isna(formula):
                        continue

                    # Build expression string
                    op_map = {"==": "=", ">=": ">=", "<=": "<="}
                    op_str = op_map.get(operator, "=")

                    # Handle value
                    if pd.isna(value) or value == "":
                        expression = formula
                    else:
                        expression = f"{formula} {op_str} {value}"

                    constraint = ConstraintFormula(expression=expression)

                    if kind == "NET":
                        net_formulas.append(constraint)
                    elif kind == "XCH":
                        xch_formulas.append(constraint)

            except Exception as e:
                raise ValueError(
                    f"Error parsing constraints file {cnstr_path}: {e}"
                )

        # Add automatic constraints for <->> reactions (net flux >= 0)
        for rxn_id in self._net_positive_reactions:
            constraint = ConstraintFormula(
                name=f"net_positive_{rxn_id}",
                expression=f"{rxn_id} >= 0",
            )
            net_formulas.append(constraint)

        net_formulas, xch_formulas = self._merge_twins(
            net_formulas, xch_formulas
        )

        if not net_formulas and not xch_formulas:
            return None

        return Constraints(
            net=NetConstraints(formulas=net_formulas) if net_formulas else None,
            xch=ExchangeConstraints(formulas=xch_formulas)
            if xch_formulas
            else None,
        )

    def _twin_groups(
        self,
        net_formulas: List[ConstraintFormula],
        xch_formulas: List[ConstraintFormula],
    ) -> Dict[str, List[str]]:
        """Find twin reactions that together are one symmetric reaction.

        influx_si writes a reaction with a symmetric molecule as twins: one
        reaction per orientation (``R_1``/``R_2``, or ``v24_a``/``v24_b``,
        or the converter's ``R24___1``/``R24___2``), each with the same
        metabolites and reversibility and one atom map, tied by NET (and,
        if reversible, XCH) equalities ``R_1 - R_2 == 0``.

        Returns:
            Merged reaction id to its twin ids, in order.
        """
        equal: Dict[str, set] = {"NET": set(), "XCH": set()}
        for kind, formulas in (("NET", net_formulas), ("XCH", xch_formulas)):
            for formula in formulas:
                terms = relation_terms(formula.expression)
                if not terms or terms[1] != "==" or len(terms[0]) != 2:
                    continue
                (a, ca), (b, cb) = terms[0].items()
                if "" not in (a, b) and abs(ca + cb) < 1e-12:
                    equal[kind].add(frozenset((a, b)))

        candidates: Dict[Tuple[str, str], List[Tuple[str, str]]] = defaultdict(
            list
        )
        for rxn_id in self._reactions:
            match = re.fullmatch(r"(.+?)(___|_)(\d+|[a-z])", rxn_id)
            if match:
                base, sep, suffix = match.groups()
                candidates[(base, sep)].append((suffix, rxn_id))

        groups: Dict[str, List[str]] = {}
        for (base, _), members in candidates.items():
            if len(members) < 2 or base in self._reactions or base in groups:
                continue
            members.sort(key=lambda m: (len(m[0]), m[0]))
            twins = [rxn_id for _, rxn_id in members]
            reactions = [self._reactions[t] for t in twins]
            first = reactions[0]
            same_shape = all(
                r.reversibility == first.reversibility
                and sorted(r.reactants) == sorted(first.reactants)
                and sorted(r.products) == sorted(first.products)
                and r.stoichiometry_dict == first.stoichiometry_dict
                and len(getattr(self._atom_mappings.get(r.id), "maps", {})) == 1
                for r in reactions
            )
            kinds = ("NET", "XCH") if first.reversibility else ("NET",)
            if same_shape and all(
                _connected(twins, equal[kind]) for kind in kinds
            ):
                groups[base] = twins
        return groups

    def _merge_twins(
        self,
        net_formulas: List[ConstraintFormula],
        xch_formulas: List[ConstraintFormula],
    ) -> Tuple[List[ConstraintFormula], List[ConstraintFormula]]:
        """Merge twin reactions into one reaction with alternative maps.

        Each group from :meth:`_twin_groups` becomes one reaction (named
        without the twin suffix) whose atom maps are the twins' maps with
        equal weights, and whose flux is the twins' sum.  The equalities
        tying the twins are dropped; other constraints are rewritten with
        ``R_k = R / n``, which holds under those equalities.  Flux
        measurements and values of a twin are scaled the same way when the
        ``.mflux`` and ``.tvar`` files are read.

        Returns:
            The NET and XCH constraints, rewritten.
        """
        groups = self._twin_groups(net_formulas, xch_formulas)
        if not groups:
            return net_formulas, xch_formulas
        for base, twins in groups.items():
            for twin in twins:
                self._twin_share[twin] = (base, 1.0 / len(twins))

        reactions: Dict[str, Reaction] = {}
        for rxn_id, reaction in self._reactions.items():
            if rxn_id not in self._twin_share:
                reactions[rxn_id] = reaction
                continue
            base = self._twin_share[rxn_id][0]
            if base in reactions:
                continue
            twins = groups[base]
            reactions[base] = Reaction(
                id=base,
                reactants=reaction.reactants,
                products=reaction.products,
                reversibility=reaction.reversibility,
                atom_transition_ids=list(twins),
            )
            self._atom_mappings[base] = AtomTransition(
                reaction_id=base,
                reactants=reaction.reactants,
                products=reaction.products,
                maps={
                    twin: next(iter(self._atom_mappings[twin].maps.values()))
                    for twin in twins
                },
                weights={twin: 1.0 / len(twins) for twin in twins},
            )
        for twin in self._twin_share:
            self._atom_mappings.pop(twin, None)
        self._reactions = reactions

        def untwin(
            formulas: List[ConstraintFormula],
        ) -> List[ConstraintFormula]:
            kept = []
            for formula in formulas:
                terms = relation_terms(formula.expression)
                if terms is None or not set(terms[0]) & set(self._twin_share):
                    kept.append(formula)
                    continue
                coefficients, op = terms
                bases = {self._twin_share.get(n, (n,))[0] for n in coefficients}
                if (
                    op == "=="
                    and len(coefficients) == 2
                    and set(coefficients) <= set(self._twin_share)
                    and len(bases) == 1
                ):
                    continue  # ties two twins together
                merged: Dict[str, float] = {}
                for name, coefficient in coefficients.items():
                    target, share = self._twin_share.get(name, (name, 1.0))
                    merged[target] = (
                        merged.get(target, 0.0) + coefficient * share
                    )
                lhs, value = formula_text(merged)
                expression = f"{lhs} {'=' if op == '==' else op} {value}"
                kept.append(
                    ConstraintFormula(name=formula.name, expression=expression)
                )
            return kept

        return untwin(net_formulas), untwin(xch_formulas)

    def _inline_measured_fluxes(
        self,
        constraints: Optional[Constraints],
        measurement: Optional[Measurement],
    ) -> Tuple[Optional[Constraints], Optional[Measurement]]:
        """Read a flux that one NET equality defines as the formula it is.

        ``.mflux`` names one flux, so a measurement of ``R63 - R63b`` is
        written as a measured flux ``fp_1`` that ``.cnstr`` defines by
        ``fp_1 - R63 + R63b == 0``.  When a measured flux is no reaction and
        exactly one NET equality, over reactions otherwise, mentions it,
        the measurement becomes that formula and the equality is dropped.

        Returns:
            The constraints and the measurement, rewritten.
        """
        if not (
            constraints
            and constraints.net
            and measurement
            and measurement.model.flux_measurement
        ):
            return constraints, measurement
        formulas = list(constraints.net.formulas)
        terms = [relation_terms(f.expression) for f in formulas]
        dropped = set()
        net_fluxes = []
        for net_flux in measurement.model.flux_measurement.net_fluxes:
            name = net_flux.expression.textual if net_flux.expression else ""
            defining = [
                i
                for i, t in enumerate(terms)
                if t and t[1] == "==" and name in t[0]
            ]
            if name in self._reactions or len(defining) != 1:
                net_fluxes.append(net_flux)
                continue
            coefficients = terms[defining[0]][0]
            scale = coefficients[name]
            formula = {
                flux: -coefficient / scale
                for flux, coefficient in coefficients.items()
                if flux != name
            }
            if not formula or not set(formula) <= set(self._reactions):
                net_fluxes.append(net_flux)
                continue
            dropped.add(defining[0])
            net_fluxes.append(
                net_flux.model_copy(
                    update={
                        "expression": TextualOrMath(
                            textual=formula_text(formula)[0]
                        )
                    }
                )
            )
        if not dropped:
            return constraints, measurement
        kept = [f for i, f in enumerate(formulas) if i not in dropped]
        constraints = constraints.model_copy(
            update={"net": NetConstraints(formulas=kept) if kept else None}
        )
        flux_measurement = measurement.model.flux_measurement.model_copy(
            update={"net_fluxes": net_fluxes}
        )
        measurement = measurement.model_copy(
            update={
                "model": measurement.model.model_copy(
                    update={"flux_measurement": flux_measurement}
                )
            }
        )
        if not constraints.net and not constraints.xch:
            constraints = None
        return constraints, measurement

    def _parse_label_input(self, base_path: Path) -> Optional[List[Tracers]]:
        r"""Parse .linp file containing tracer specifications.

        Format (TSV): Id\tComment\tMetabolite\tIsotopomer\tValue
        - Isotopomer: Binary string (e.g., "111111", "100000")
        - Value: Fraction (0-1)

        Returns:
            A list of Tracers, or None if no tracers were found.

        Raises:
            ValueError: If an error occurs while parsing the .linp file.
        """
        linp_path = base_path.with_suffix(".linp")
        if not linp_path.exists():
            return None

        tracers_dict: Dict[str, List[LabelComposition]] = defaultdict(list)

        try:
            # Force Isotopomer to be read as string to preserve
            # leading zeros (e.g., "000000")
            df = _read_table(
                linp_path,
                ["Id", "Comment", "Metabolite", "Isotopomer", "Value"],
                aliases={"Specie": "Metabolite"},
                dtype={"Isotopomer": str},
            )

            for _, row in df.iterrows():
                metabolite = str(row.get("Metabolite", "")).strip()
                isotopomer = (
                    str(row.get("Isotopomer", "")).strip()
                    if pd.notna(row.get("Isotopomer"))
                    else ""
                )
                value = row.get("Value", 1.0)

                if not metabolite or pd.isna(metabolite):
                    continue

                # Convert isotopomer to labeled_pattern (0/1 string)
                if isotopomer and not pd.isna(isotopomer):
                    labeled_pattern = isotopomer
                else:
                    continue

                fraction = float(value) if not pd.isna(value) else 1.0

                label = LabelComposition(
                    labeled_pattern=labeled_pattern,
                    fraction=fraction,
                )
                tracers_dict[metabolite].append(label)

        except Exception as e:
            raise ValueError(f"Error parsing label input file {linp_path}: {e}")

        if not tracers_dict:
            return None

        tracers = []
        for metabolite, labels in tracers_dict.items():
            tracer = Tracers(
                metabolite=metabolite,
                labels=labels,
            )
            tracers.append(tracer)

        return tracers

    def _parse_measurements(self, base_path: Path) -> Optional[Measurement]:
        """Parse measurement files (.miso, .mflux, .mmet).

        Returns:
            A Measurement object, or None if no measurements were found.
        """
        # Parse MS isotopomer measurements
        labeling_measurement, labeling_data = self._parse_miso(base_path)

        # Parse flux measurements
        flux_measurement, flux_data = self._parse_mflux(base_path)

        # Parse metabolite size measurements
        metabolitesize_measurement, mmet_data = self._parse_mmet(base_path)

        if (
            not labeling_measurement
            and not flux_measurement
            and not metabolitesize_measurement
        ):
            return None

        # Combine data
        all_data = (labeling_data or []) + (flux_data or []) + (mmet_data or [])

        return Measurement(
            model=MeasurementModel(
                labeling_measurement=labeling_measurement,
                flux_measurement=flux_measurement,
                metabolitesize_measurement=metabolitesize_measurement,
            ),
            data=MeasurementData(data=all_data),
        )

    def _parse_miso(
        self, base_path: Path
    ) -> Tuple[Optional[LabelingMeasurement], Optional[List[Datum]]]:
        r"""Parse .miso file containing MS isotopomer measurements.

        Format (TSV):
        Id\tComment\tSpecie\tFragment\tDataset\tIsospecies\tValue\tSD\tTime
        - Fragment: Comma-separated atom positions (e.g., "1,2,3,4")
        - Isospecies: Mass isotopomer label (M0, M1, M2, ...)

        Output FluxML format: <group id="MS-1"><textual>
        Suc[1-4]#M0,1,2,3,4</textual></group>

        Returns:
            A tuple of (LabelingMeasurement, list of Datum), or
            (None, None) if no measurements were found.

        Raises:
            ValueError: If an error occurs while parsing the .miso file.
        """
        miso_path = base_path.with_suffix(".miso")
        if not miso_path.exists():
            return None, None

        # First pass: collect all data by group (dataset)
        group_info: Dict[
            str, Dict
        ] = {}  # dataset -> {specie, fragment, isospecies_set}
        data: List[Datum] = []

        try:
            df = pd.read_csv(
                miso_path,
                sep="\t",
                comment="#",
                header=0,
            )

            # Standardize column names (case-insensitive, partial match)
            col_map = {}
            for col in df.columns:
                col_lower = col.strip().lower()
                if col_lower == "specie" or col_lower == "species":
                    col_map[col] = "Specie"
                elif col_lower == "fragment":
                    col_map[col] = "Fragment"
                elif col_lower == "dataset":
                    col_map[col] = "Dataset"
                elif col_lower == "isospecies":
                    col_map[col] = "Isospecies"
                elif col_lower == "value":
                    col_map[col] = "Value"
                elif col_lower == "sd" or col_lower == "std":
                    col_map[col] = "SD"
                elif col_lower == "time":
                    col_map[col] = "Time"
            df = df.rename(columns=col_map)

            for _, row in df.iterrows():
                specie = str(row.get("Specie", "")).strip()
                _frag_raw = row.get("Fragment")
                if pd.isna(_frag_raw):
                    fragment = ""
                else:
                    fragment = str(_frag_raw).strip()
                    try:
                        fragment = str(int(float(fragment)))
                    except (ValueError, OverflowError):
                        pass
                dataset = str(row.get("Dataset", "")).strip()
                isospecies = str(row.get("Isospecies", "")).strip()
                value = row.get("Value")
                sd = row.get("SD", 0.01)
                time = row.get("Time")

                if not specie or pd.isna(specie):
                    continue

                # Use dataset as group ID (e.g., "MS-1")
                group_id = (
                    dataset if dataset and not pd.isna(dataset) else specie
                )

                # Collect group info for building expression later
                if group_id not in group_info:
                    group_info[group_id] = {
                        "specie": specie,
                        "fragment": fragment,
                        "isospecies": set(),
                    }

                # Collect isospecies for this group (e.g., M0, M1, M2, ...)
                if isospecies:
                    group_info[group_id]["isospecies"].add(isospecies)

                # Create datum
                if not pd.isna(value):
                    datum_id = (
                        f"{group_id}:{isospecies}" if isospecies else group_id
                    )
                    datum = Datum(
                        id=datum_id,
                        value=float(value),
                        stddev=float(sd) if not pd.isna(sd) else 0.01,
                        time=float(time)
                        if time and not pd.isna(time)
                        else None,
                    )
                    data.append(datum)

            # Second pass: build groups with proper textual expressions
            groups: Dict[str, Group] = {}
            for group_id, info in group_info.items():
                specie = info["specie"]
                fragment = info["fragment"]
                isospecies_set = info["isospecies"]

                # Build atom fragment part
                if fragment:
                    is_cumomer = bool(
                        re.match(r"^[01xX]+$", fragment.replace(",", ""))
                    )
                    if is_cumomer:
                        atom_str = f":{fragment}"
                    else:
                        try:
                            positions = [int(p) for p in fragment.split(",")]
                            positions.sort()
                            if positions == list(
                                range(positions[0], positions[-1] + 1)
                            ):
                                if len(positions) > 2:
                                    atom_str = (
                                        f"[{positions[0]}-{positions[-1]}]"
                                    )
                                else:
                                    atom_str = f"[{
                                        (','.join(str(p) for p in positions))
                                    }]"
                            else:
                                atom_str = (
                                    f"[{','.join(str(p) for p in positions)}]"
                                )
                        except ValueError:
                            atom_str = f"[{fragment}]"
                else:
                    atom_str = ""

                # Build mass isotopomer part
                if isospecies_set:
                    all_mass = all(
                        iso.startswith("M") and iso[1:].isdigit()
                        for iso in isospecies_set
                    )
                    if all_mass:
                        sorted_iso = sorted(
                            isospecies_set,
                            key=lambda x: int(x[1:]),
                        )
                        mass_numbers = [iso[1:] for iso in sorted_iso]
                        mass_str = f"#M{','.join(mass_numbers)}"
                    else:
                        sorted_iso = sorted(isospecies_set)
                        mass_str = f":{','.join(sorted_iso)}"
                else:
                    mass_str = ""

                expression = f"{specie}{atom_str}{mass_str}"

                groups[group_id] = Group(
                    id=group_id,
                    scale="auto",
                    expression=TextualOrMath(textual=expression),
                )

        except Exception as e:
            raise ValueError(f"Error parsing miso file {miso_path}: {e}")

        if not groups:
            return None, None

        return (LabelingMeasurement(groups=list(groups.values())), data)

    def _parse_mflux(
        self, base_path: Path
    ) -> Tuple[Optional[FluxMeasurement], Optional[List[Datum]]]:
        r"""Parse .mflux file containing flux measurements.

        Format (TSV): Id\tComment\tFlux\tValue\tSD

        Returns:
            A tuple of (FluxMeasurement, list of Datum), or
            (None, None) if no measurements were found.

        Raises:
            ValueError: If an error occurs while parsing the .mflux file.
        """
        mflux_path = base_path.with_suffix(".mflux")
        if not mflux_path.exists():
            return None, None

        net_fluxes: List[NetFlux] = []
        data: List[Datum] = []

        try:
            df = _read_table(
                mflux_path, ["Id", "Comment", "Flux", "Value", "SD"]
            )

            for _, row in df.iterrows():
                flux_id = str(row.get("Flux", "")).strip()
                value = row.get("Value")
                sd = row.get("SD", 0.01)

                if not flux_id or pd.isna(flux_id):
                    continue

                # A twin's measurement is its share of the merged reaction
                if flux_id in self._twin_share:
                    flux_id, share = self._twin_share[flux_id]
                    value = value / share if not pd.isna(value) else value
                    sd = sd / share if not pd.isna(sd) else sd

                # Create net flux measurement
                # ErrorModel uses an expression to define the error
                # For absolute error with SD, use the SD value as the
                # error expression
                sd_value = float(sd) if not pd.isna(sd) else 0.01
                net_flux = NetFlux(
                    id=flux_id,
                    expression=TextualOrMath(textual=flux_id),
                    errormodel=ErrorModel(
                        expression=TextualOrMath(textual=str(sd_value))
                    ),
                )
                net_fluxes.append(net_flux)

                # Create datum
                if not pd.isna(value):
                    datum = Datum(
                        id=flux_id,
                        value=float(value),
                        stddev=float(sd) if not pd.isna(sd) else 0.01,
                    )
                    data.append(datum)

        except Exception as e:
            raise ValueError(f"Error parsing mflux file {mflux_path}: {e}")

        if not net_fluxes:
            return None, None

        return (FluxMeasurement(net_fluxes=net_fluxes), data)

    def _parse_mmet(
        self, base_path: Path
    ) -> Tuple[Optional[MetaboliteSizeMeasurement], Optional[List[Datum]]]:
        r"""Parse .mmet file containing metabolite concentration measurements.

        Format (TSV): Id\tComment\tSpecie\tValue\tSD

        Returns:
            A tuple of (MetaboliteSizeMeasurement, list of Datum), or
            (None, None) if no measurements were found.

        Raises:
            ValueError: If an error occurs while parsing the .mmet file.
        """
        mmet_path = base_path.with_suffix(".mmet")
        if not mmet_path.exists():
            return None, None

        metabolite_sizes: List[MetaboliteSize] = []
        data: List[Datum] = []

        try:
            df = pd.read_csv(
                mmet_path,
                sep="\t",
                comment="#",
                header=0,
            )

            for _, row in df.iterrows():
                specie = str(row.get("Specie", "")).strip()
                value = row.get("Value")
                sd = row.get("SD", 0.01)

                if not specie or pd.isna(specie):
                    continue

                met_size_id = f"ps_{specie}"
                sd_value = float(sd) if not pd.isna(sd) else 0.01

                met_size = MetaboliteSize(
                    id=met_size_id,
                    expression=TextualOrMath(textual=specie),
                    errormodel=ErrorModel(
                        expression=TextualOrMath(textual=str(sd_value))
                    ),
                )
                metabolite_sizes.append(met_size)

                if not pd.isna(value):
                    datum = Datum(
                        id=met_size_id,
                        value=float(value),
                        stddev=sd_value,
                    )
                    data.append(datum)

        except Exception as e:
            raise ValueError(f"Error parsing mmet file {mmet_path}: {e}")

        if not metabolite_sizes:
            return None, None

        return (
            MetaboliteSizeMeasurement(metabolite_sizes=metabolite_sizes),
            data,
        )

    def _parse_variables(self, base_path: Path) -> Optional[Simulation]:
        r"""Parse .tvar file containing variable types and starting values.

        Format (TSV): Id\tComment\tName\tKind\tType\tValue

        - Kind: NET or XCH
        - Type: F (Free), D (Dependent), C (Constrained)

        Returns:
            A Simulation object, or None if no variables were found.

        Raises:
            ValueError: If an error occurs while parsing the .tvar file.
        """
        tvar_path = base_path.with_suffix(".tvar")
        if not tvar_path.exists():
            return None

        flux_values: List[FluxValue] = []
        unknown: List[str] = []
        metab_values: List[MetaboliteSizeValue] = []

        try:
            df = _read_table(
                tvar_path, ["Id", "Comment", "Name", "Kind", "Type", "Value"]
            )

            for _, row in df.iterrows():
                name = str(row.get("Name", "")).strip()
                kind = str(row.get("Kind", "")).strip().upper()
                var_type = str(row.get("Type", "")).strip().upper()
                value = row.get("Value")

                if not name or pd.isna(name):
                    continue

                if kind == "METAB":
                    if var_type == "C" and not pd.isna(value):
                        metab_values.append(
                            MetaboliteSizeValue(
                                metabolite=name,
                                lo=float(value),
                                hi=float(value),
                                value=float(value),
                                type="C",
                            )
                        )
                    elif var_type == "F" and not pd.isna(value):
                        metab_values.append(
                            MetaboliteSizeValue(
                                metabolite=name,
                                lo=0.0,
                                hi=1e6,
                                value=float(value),
                                type="F",
                            )
                        )
                    elif var_type == "D":
                        metab_values.append(
                            MetaboliteSizeValue(
                                metabolite=name,
                                type="D",
                            )
                        )
                    continue

                if kind != "NET":
                    continue

                # A twin's value is its share of the merged reaction; the
                # first twin with a value stands for the reaction
                if name in self._twin_share:
                    name, share = self._twin_share[name]
                    value = value / share if not pd.isna(value) else value
                    known = [fv for fv in flux_values if fv.flux == name]
                    if known and (known[0].value is not None or pd.isna(value)):
                        continue
                    flux_values = [fv for fv in flux_values if fv.flux != name]

                # Determine bounds based on type
                # F = Free, D = Dependent, C = Constrained
                if var_type == "C" and not pd.isna(value):
                    # Constrained: fixed value
                    flux_value = FluxValue(
                        flux=name,
                        lo=float(value),
                        hi=float(value),
                        value=float(value),
                        type="C",
                    )
                elif var_type == "F" and not pd.isna(value):
                    # Free: starting value, wide bounds
                    flux_value = FluxValue(
                        flux=name,
                        lo=-1000.0,
                        hi=1000.0,
                        value=float(value),
                        type="F",
                    )
                elif var_type == "D":
                    # Dependent: calculated from other fluxes
                    flux_value = FluxValue(
                        flux=name,
                        type="D",
                    )
                else:
                    continue

                if name not in self._reactions:
                    # influx_si also takes fluxes that only constraints
                    # define (toy's BIOMASS_YIELD); the model has no
                    # reaction to give a starting value to
                    unknown.append(name)
                    continue
                flux_values.append(flux_value)

        except Exception as e:
            raise ValueError(f"Error parsing tvar file {tvar_path}: {e}")

        if unknown:
            warnings.warn(
                f"{tvar_path.name}: no reaction for flux variable(s) "
                f"{sorted(set(unknown))}; their starting values are not read",
                stacklevel=3,
            )

        if not flux_values and not metab_values:
            return None

        return Simulation(
            variables=Variables(
                flux_values=flux_values,
                metabolitesize_values=metab_values,
            ),
        )


def _read_table(
    path: Path,
    columns: List[str],
    aliases: Optional[Dict[str, str]] = None,
    **kwargs,
) -> pd.DataFrame:
    """Read an MTF table by its header names.

    influx_si files may carry more columns than the converter reads (its
    own ``.mflux`` adds ``Residual``/``Pvalue``, ``.tvar`` adds ``SD`` and
    ``Struct_identif``), so columns are taken by name.  A table whose
    header lacks a name is read by position, as before.

    Args:
        path: The TSV file.
        columns: The column names the caller uses.
        aliases: Header name -> name in *columns* (``Specie`` is
            influx_si's name for ``.linp``'s metabolite column).
        **kwargs: Passed on to :func:`pandas.read_csv`.

    Returns:
        The table with exactly *columns*.
    """
    df = pd.read_csv(path, sep="\t", comment="#", header=0, **kwargs)
    df = df.rename(
        columns=lambda c: (aliases or {}).get(str(c).strip(), str(c).strip())
    )
    if all(c in df.columns for c in columns):
        return df[columns]
    return pd.read_csv(
        path, sep="\t", comment="#", header=0, names=columns, **kwargs
    )


def _connected(nodes: List[str], edges: set) -> bool:
    """Tell whether undirected *edges* (frozenset pairs) connect *nodes*.

    Returns:
        True if every node is reachable from the first.
    """
    reached = {nodes[0]}
    frontier = [nodes[0]]
    while frontier:
        node = frontier.pop()
        for edge in edges:
            if node in edge:
                for other in edge - {node}:
                    if other in nodes and other not in reached:
                        reached.add(other)
                        frontier.append(other)
    return reached == set(nodes)


def parse_mtf(base_path: str) -> FluxomicsData:
    """Convenience function to parse MTF files.

    Args:
        base_path: Path to base filename (without extension) or any MTF file.

    Returns:
        FluxomicsData containing the parsed data
    """
    parser = MTFParser()
    return parser.parse(base_path)
