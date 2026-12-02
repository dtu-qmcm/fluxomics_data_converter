"""Tests for MTF (influx_si) format writer."""

import pytest
from pathlib import Path
import tempfile
import shutil

from fluxomics_data_converter.io import (
    parse_mtf,
    write_mtf,
    parse_fluxml_file,
    parse_freeflux,
)
from fluxomics_data_converter.core.core import FluxomicsData


SIMPLE_MODEL_MTF = (
    Path(__file__).parent.parent.parent
    / "data"
    / "simple_model"
    / "MTF"
    / "simple_model"
)
MTF_TOY = (
    Path(__file__).parent.parent.parent
    / "data"
    / "MTF_tests"
    / "toy_test"
    / "toy"
)
FREEFLUX_TOY = (
    Path(__file__).parent.parent.parent / "data" / "freeflux_tests" / "toy"
)
SIMPLE_MODEL_FML = (
    Path(__file__).parent.parent.parent
    / "data"
    / "simple_model"
    / "FluxML"
    / "simple_model.fml"
)


class TestMTFWriter:
    """Test MTF writer output."""

    @pytest.fixture
    def temp_dir(self):
        temp = tempfile.mkdtemp()
        yield Path(temp)
        shutil.rmtree(temp)

    @pytest.mark.skipif(
        not MTF_TOY.with_suffix(".netw").exists(),
        reason="MTF toy test data not found",
    )
    def test_write_creates_files(self, temp_dir):
        model = parse_mtf(str(MTF_TOY))
        base = temp_dir / "output"
        write_mtf(model, str(base), experiment_name="toy")

        assert base.with_suffix(".netw").exists()
        assert base.with_suffix(".linp").exists()
        assert base.with_suffix(".cnstr").exists()

    @pytest.mark.skipif(
        not MTF_TOY.with_suffix(".netw").exists(),
        reason="MTF toy test data not found",
    )
    def test_write_netw_content(self, temp_dir):
        model = parse_mtf(str(MTF_TOY))
        base = temp_dir / "output"
        write_mtf(model, str(base), experiment_name="toy")

        netw = base.with_suffix(".netw").read_text()
        assert "Network definition" in netw
        assert "V1" in netw

    @pytest.mark.skipif(
        not MTF_TOY.with_suffix(".netw").exists(),
        reason="MTF toy test data not found",
    )
    def test_write_linp_content(self, temp_dir):
        model = parse_mtf(str(MTF_TOY))
        base = temp_dir / "output"
        write_mtf(model, str(base), experiment_name="toy")

        linp = base.with_suffix(".linp").read_text()
        assert "A" in linp

    @pytest.mark.skipif(
        not MTF_TOY.with_suffix(".netw").exists(),
        reason="MTF toy test data not found",
    )
    def test_write_cnstr_content(self, temp_dir):
        model = parse_mtf(str(MTF_TOY))
        base = temp_dir / "output"
        write_mtf(model, str(base), experiment_name="toy")

        cnstr = base.with_suffix(".cnstr").read_text()
        assert "NET" in cnstr or "XCH" in cnstr

    @pytest.mark.skipif(
        not MTF_TOY.with_suffix(".netw").exists(),
        reason="MTF toy test data not found",
    )
    def test_write_multiple_experiments_requires_name(self, temp_dir):
        from fluxomics_data_converter.core.core import (
            MetabolicNetworkModel,
            LabelingExperiments,
        )
        from fluxomics_data_converter.model.metabolite import Metabolite
        from fluxomics_data_converter.model.reaction import Reaction

        m = MetabolicNetworkModel(
            metabolites=[Metabolite(id="A"), Metabolite(id="B")],
            reactions=[Reaction(id="r1", reactants=["A"], products=["B"])],
        )
        dm = FluxomicsData(
            model=m,
            experiments=[
                LabelingExperiments(name="exp1"),
                LabelingExperiments(name="exp2"),
            ],
        )
        with pytest.raises(ValueError):
            write_mtf(dm, str(temp_dir / "output"))


class TestMTFWriterFromFluxML:
    """Test writing MTF from a FluxML-parsed model."""

    @pytest.fixture
    def temp_dir(self):
        temp = tempfile.mkdtemp()
        yield Path(temp)
        shutil.rmtree(temp)

    @pytest.mark.skipif(
        not SIMPLE_MODEL_FML.exists(),
        reason="Simple model FML not found",
    )
    def test_fluxml_to_mtf(self, temp_dir):
        model = parse_fluxml_file(str(SIMPLE_MODEL_FML))
        base = temp_dir / "output"
        exp_name = model.experiments[0].name if model.experiments else None
        write_mtf(model, str(base), experiment_name=exp_name)
        assert base.with_suffix(".netw").exists()


class TestMTFWriterFromFreeflux:
    """Test writing MTF from a Freeflux-parsed model."""

    @pytest.fixture
    def temp_dir(self):
        temp = tempfile.mkdtemp()
        yield Path(temp)
        shutil.rmtree(temp)

    @pytest.mark.skipif(
        not FREEFLUX_TOY.exists(),
        reason="FreeFlux toy test data not found",
    )
    def test_freeflux_to_mtf(self, temp_dir):
        model = parse_freeflux(FREEFLUX_TOY)
        base = temp_dir / "output"
        exp_name = model.experiments[0].name if model.experiments else None
        write_mtf(model, str(base), experiment_name=exp_name)
        assert base.with_suffix(".netw").exists()


class TestMTFRoundTrip:
    """Test MTF -> MTF round-trip."""

    @pytest.fixture
    def temp_dir(self):
        temp = tempfile.mkdtemp()
        yield Path(temp)
        shutil.rmtree(temp)

    @pytest.mark.skipif(
        not MTF_TOY.with_suffix(".netw").exists(),
        reason="MTF toy test data not found",
    )
    def test_roundtrip_reactions(self, temp_dir):
        original = parse_mtf(str(MTF_TOY))
        base = temp_dir / "output"
        write_mtf(original, str(base), experiment_name="toy")
        converted = parse_mtf(str(base))

        # The writer adds drain reactions for sink metabolites, so
        # the original reactions must be a subset of the result.
        orig_ids = set(original.model.reactions.ids)
        conv_ids = set(converted.model.reactions.ids)
        assert orig_ids <= conv_ids

    @pytest.mark.skipif(
        not MTF_TOY.with_suffix(".netw").exists(),
        reason="MTF toy test data not found",
    )
    def test_roundtrip_metabolites(self, temp_dir):
        original = parse_mtf(str(MTF_TOY))
        base = temp_dir / "output"
        write_mtf(original, str(base), experiment_name="toy")
        converted = parse_mtf(str(base))

        # The writer adds _ext metabolites for drains.
        orig_ids = set(original.model.metabolites.ids)
        conv_ids = set(converted.model.metabolites.ids)
        assert orig_ids <= conv_ids

    @pytest.mark.skipif(
        not MTF_TOY.with_suffix(".netw").exists(),
        reason="MTF toy test data not found",
    )
    def test_roundtrip_atom_mappings(self, temp_dir):
        original = parse_mtf(str(MTF_TOY))
        base = temp_dir / "output"
        write_mtf(original, str(base), experiment_name="toy")
        converted = parse_mtf(str(base))

        # Drain reactions create extra atom mappings.
        assert len(original.model.atom_mappings) <= len(
            converted.model.atom_mappings
        )

    @pytest.mark.skipif(
        not MTF_TOY.with_suffix(".netw").exists(),
        reason="MTF toy test data not found",
    )
    def test_roundtrip_tracer_count(self, temp_dir):
        original = parse_mtf(str(MTF_TOY))
        base = temp_dir / "output"
        write_mtf(original, str(base), experiment_name="toy")
        converted = parse_mtf(str(base))

        orig_tracers = len(original.experiments[0].tracers)
        conv_tracers = len(converted.experiments[0].tracers)
        assert orig_tracers == conv_tracers

    @pytest.mark.skipif(
        not SIMPLE_MODEL_MTF.with_suffix(".netw").exists(),
        reason="Simple model MTF not found",
    )
    def test_roundtrip_simple_model_reactions(self, temp_dir):
        original = parse_mtf(str(SIMPLE_MODEL_MTF))
        base = temp_dir / "output"
        exp_name = (
            original.experiments[0].name if original.experiments else None
        )
        write_mtf(original, str(base), experiment_name=exp_name)
        converted = parse_mtf(str(base))

        assert set(original.model.reactions.ids) == set(
            converted.model.reactions.ids
        )


EC_BENCHMARK = (
    Path(__file__).parent.parent.parent
    / "data"
    / "benchmark"
    / "FluxML"
    / "EC.fml"
)


def _one_experiment(data: FluxomicsData, name: str) -> FluxomicsData:
    return data.model_copy(update={"experiments": [data.get_experiments(name)]})


class TestSymmetryAndPurity:
    """Symmetric reactions become twins; purity becomes the input mixture."""

    def test_ec_round_trip_is_the_same_problem(self, tmp_path):
        pytest.importorskip("fluxolink")
        from fluxomics_data_converter.link import (
            check_tool_input,
            write_tool_input,
        )

        reference = _one_experiment(
            parse_fluxml_file(str(EC_BENCHMARK)), "a_STAT"
        )
        base = tmp_path / "EC"
        ti = write_tool_input(reference, "mtf", base, experiment="a_STAT")
        netw = base.with_suffix(".netw").read_text().splitlines()
        twins = [line for line in netw if line.startswith("R24___")]
        assert len(twins) == 2 and twins[0][9:] != twins[1][9:]
        cnstr = base.with_suffix(".cnstr").read_text()
        assert "\t\tNET\tR24___1 - R24___2\t==\t0" in cnstr
        assert "\t\tXCH\tR24___1 - R24___2\t==\t0" in cnstr
        assert "EC3_out" not in netw

        back = parse_mtf(str(base))
        assert len(back.model.atom_mappings["R24"].maps) == 2
        # Only the by-design efflux sinks differ (bmAla: Ala -> Ala_ext)
        check = check_tool_input(reference, ti)
        assert check.equivalent, check.differences

    def test_constraint_and_measurement_on_a_twinned_reaction(self, tmp_path):
        from fluxomics_data_converter.model.constraint import ConstraintFormula

        source = tmp_path / "src"
        source.mkdir()
        for path in MTF_TOY.parent.glob("toy.*"):
            shutil.copy(path, source / path.name)
        with open(source / "toy.mflux", "a", encoding="utf-8") as f:
            f.write("\t\tV4_1\t0.3\t0.02\t\t\n")
        data = parse_mtf(str(source / "toy"))
        measured = {
            d.id: (d.value, d.stddev)
            for d in data.experiments[0].measurement.data.data
        }
        assert measured["V4"] == pytest.approx((0.6, 0.04))

        net = data.constraints.net
        net = net.model_copy(
            update={
                "formulas": net.formulas
                + [ConstraintFormula(expression="V4 >= 0.2")]
            }
        )
        data = data.model_copy(
            update={
                "constraints": data.constraints.model_copy(update={"net": net})
            }
        )
        base = tmp_path / "out"
        write_mtf(data, str(base), experiment_name="toy")
        assert "V4_1 + V4_2\t>=\t0.2" in base.with_suffix(".cnstr").read_text()
        assert "\t\tV4_1\t0.3\t0.02" in base.with_suffix(".mflux").read_text()

        back = parse_mtf(str(base))
        expressions = [f.expression for f in back.constraints.net.formulas]
        assert "V4 >= 0.2" in expressions
        assert not any("V4_" in e for e in expressions)

    def test_impure_tracer_is_written_as_its_mixture(self, tmp_path):
        from fluxomics_data_converter.experiment.tracer import LabelComposition

        data = parse_fluxml_file(str(SIMPLE_MODEL_FML))
        exp = data.experiments[0]
        tracer = exp.tracers[0].model_copy(
            update={
                "labels": [
                    LabelComposition(
                        labeled_pattern=label.labeled_pattern,
                        fraction=label.fraction,
                        purity=0.99,
                    )
                    for label in exp.tracers[0].labels
                ]
            }
        )
        exp = exp.model_copy(update={"tracers": [tracer, *exp.tracers[1:]]})
        data = data.model_copy(update={"experiments": [exp]})
        base = tmp_path / "simple"
        write_mtf(data, str(base))
        back = parse_mtf(str(base))
        written = {t.metabolite: t for t in back.experiments[0].tracers}
        assert written[tracer.metabolite].isotopomer_fractions() == (
            pytest.approx(tracer.isotopomer_fractions())
        )

    def test_unlabelled_coefficients_are_written_and_read(self, tmp_path):
        data = parse_mtf(str(MTF_TOY))
        rxn = data.model.reactions.get_by_id("V17")  # R () -> Q ()
        reactions = [
            rxn.with_stoichiometry({"R": -3.0, "Q": 3.0})
            if r.id == "V17"
            else r
            for r in data.model.reactions
        ]
        data = data.model_copy(
            update={
                "model": data.model.model_copy(
                    update={"reactions": type(data.model.reactions)(reactions)}
                )
            }
        )
        base = tmp_path / "out"
        write_mtf(data, str(base), experiment_name="toy")
        assert "V17: 3*R ->> 3*Q" in base.with_suffix(".netw").read_text()
        back = parse_mtf(str(base))
        assert back.model.reactions.get_by_id("V17").stoichiometry_dict == {
            "R": -3.0,
            "Q": 3.0,
        }

    def test_labelled_coefficients_are_refused(self, tmp_path):
        data = parse_mtf(str(MTF_TOY))
        reactions = [
            r.with_stoichiometry({"A": -0.5, "B": 1.0}) if r.id == "V1" else r
            for r in data.model.reactions
        ]
        data = data.model_copy(
            update={
                "model": data.model.model_copy(
                    update={"reactions": type(data.model.reactions)(reactions)}
                )
            }
        )
        with pytest.raises(ValueError, match="V1: -0.5 A"):
            write_mtf(data, str(tmp_path / "out"), experiment_name="toy")
