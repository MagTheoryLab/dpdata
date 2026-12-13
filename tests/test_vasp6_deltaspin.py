from __future__ import annotations

import io
import os
import tempfile
import unittest
import warnings

import numpy as np
from context import dpdata

OUTCAR = os.path.join("poscars", "OUTCAR.fe2.deltaspin")

MOMENT_HEADER = (
    "   ion elem cx cy cz                Mx                My                Mz               |M|\n"
)
SECOND_MOMENT_ROW = (
    "     2   Fe  1  1  1     -0.3500000098      0.0000000000      2.6770000828      2.6997832229\n"
)
ALL_ION_PREAMBLE = " Moments below list all ions in POSCAR order.\n"
SECOND_FORCE_ROW = (
    "     2   Fe  1  1  1     -0.0072805932      0.0000003982      0.0518628325\n"
)
SECOND_FORCE_ROW_UNCONSTRAINED = (
    "     2   Fe  0  0  0      0.0000000000      0.0000000000      0.0000000000\n"
)


def patched_outcar(directory, replacements, source=OUTCAR):
    """Write a copy of the fixture with a few lines replaced."""
    with open(source) as fp:
        text = fp.read()
    for old, new in replacements:
        assert old in text, f"fixture does not contain {old!r}"
        text = text.replace(old, new, 1)
    path = os.path.join(directory, "OUTCAR")
    with open(path, "w") as fp:
        fp.write(text)
    return path


class TestVasp6DeltaSpinOutcar(unittest.TestCase):
    def setUp(self):
        self.system = dpdata.LabeledSystem(OUTCAR, fmt="vasp6_deltaspin/outcar")

    def test_frame(self):
        self.assertEqual(self.system.get_nframes(), 1)
        self.assertEqual(self.system.get_natoms(), 2)
        self.assertEqual(self.system.data["atom_names"], ["Fe"])
        self.assertEqual(list(self.system.data["atom_types"]), [0, 0])
        np.testing.assert_allclose(self.system["energies"], [-14.38633426])
        np.testing.assert_allclose(
            self.system["forces"][0],
            [[0.018706, -0.016027, -0.005289], [-0.018706, 0.016027, 0.005289]],
            atol=1e-9,
        )

    def test_spins(self):
        np.testing.assert_allclose(
            self.system["spins"][0],
            [
                [0.3500000138, -0.0000000001, 2.6770001023],
                [-0.3500000098, 0.0000000000, 2.6770000828],
            ],
            atol=1e-12,
        )

    def test_force_mags(self):
        np.testing.assert_allclose(
            self.system["force_mags"][0],
            [
                [0.0072761923, 0.0000003343, 0.0518581897],
                [-0.0072805932, 0.0000003982, 0.0518628325],
            ],
            atol=1e-12,
        )

    def test_matches_plain_outcar_reader(self):
        plain = dpdata.LabeledSystem(OUTCAR, fmt="vasp/outcar")
        np.testing.assert_allclose(plain["energies"], self.system["energies"])
        np.testing.assert_allclose(plain["forces"], self.system["forces"])
        np.testing.assert_allclose(
            plain["virials"], self.system.data["virials"], atol=1e-6
        )

    def test_cell_and_coords(self):
        np.testing.assert_allclose(
            self.system["cells"][0], np.eye(3) * 2.87, atol=1e-9
        )
        np.testing.assert_allclose(
            self.system["coords"][0],
            [[0.0, 0.0, 0.0], [1.43701, 1.43328, 1.43586]],
            atol=1e-5,
        )


class TestVasp6DeltaSpinPartialConstraint(unittest.TestCase):
    def test_all_ion_moment_table_keeps_unconstrained_spin(self):
        with tempfile.TemporaryDirectory() as directory:
            path = patched_outcar(
                directory,
                [
                    (MOMENT_HEADER, ALL_ION_PREAMBLE + MOMENT_HEADER),
                    (
                        SECOND_MOMENT_ROW,
                        SECOND_MOMENT_ROW.replace("1  1  1", "0  0  0"),
                    ),
                    (SECOND_FORCE_ROW, SECOND_FORCE_ROW_UNCONSTRAINED),
                ],
            )
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                system = dpdata.LabeledSystem(path, fmt="vasp6_deltaspin/outcar")

        self.assertFalse(any("unconstrained" in str(w.message) for w in caught))
        np.testing.assert_array_equal(
            system["spins"][0, 1], [-0.3500000098, 0.0, 2.6770000828]
        )
        np.testing.assert_array_equal(system["force_mags"][0, 1], np.zeros(3))

    def test_all_ion_moment_table_rejects_missing_spin(self):
        with tempfile.TemporaryDirectory() as directory:
            path = patched_outcar(
                directory,
                [
                    (MOMENT_HEADER, ALL_ION_PREAMBLE + MOMENT_HEADER),
                    (SECOND_MOMENT_ROW, ""),
                ],
            )
            with self.assertRaisesRegex(
                ValueError, "incomplete all-ion DeltaSpin moment table"
            ):
                dpdata.LabeledSystem(path, fmt="vasp6_deltaspin/outcar")

    def test_unconstrained_atom_has_no_moment(self):
        with tempfile.TemporaryDirectory() as directory:
            path = patched_outcar(
                directory,
                [
                    (SECOND_MOMENT_ROW, ""),
                    (SECOND_FORCE_ROW, SECOND_FORCE_ROW_UNCONSTRAINED),
                ],
            )
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                system = dpdata.LabeledSystem(path, fmt="vasp6_deltaspin/outcar")

        self.assertTrue(
            any("not moment constrained" in str(warning.message) for warning in caught)
        )
        np.testing.assert_allclose(
            system["spins"][0],
            [[0.3500000138, -0.0000000001, 2.6770001023], [0.0, 0.0, 0.0]],
            atol=1e-12,
        )
        np.testing.assert_allclose(
            system["force_mags"][0],
            [[0.0072761923, 0.0000003343, 0.0518581897], [0.0, 0.0, 0.0]],
            atol=1e-12,
        )


class TestVasp6DeltaSpinConvergence(unittest.TestCase):
    UNCONVERGED = [
        (" Moment constraint      : reached", " Moment constraint      : not reached")
    ]

    def test_unconverged_constraint_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = patched_outcar(directory, self.UNCONVERGED)
            with self.assertRaises(ValueError):
                dpdata.LabeledSystem(path, fmt="vasp6_deltaspin/outcar")

    def test_unconverged_constraint_can_be_kept(self):
        with tempfile.TemporaryDirectory() as directory:
            path = patched_outcar(directory, self.UNCONVERGED)
            system = dpdata.LabeledSystem(
                path, fmt="vasp6_deltaspin/outcar", convergence_check=False
            )
        self.assertEqual(system.get_nframes(), 1)
        np.testing.assert_allclose(
            system["spins"][0][0], [0.3500000138, -0.0000000001, 2.6770001023]
        )


class TestVasp6DeltaSpinTableFormat(unittest.TestCase):
    def test_atomic_tables_preserve_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            path = patched_outcar(
                directory,
                [
                    ("VASP PROCAR LORBIT=11 Projector Spin Moment (uB)", "Moment definition: PAW projector"),
                    (
                        " Moments below list constrained atoms; omitted atoms may have induced moments.\n",
                        ALL_ION_PREAMBLE,
                    ),
                    (
                        MOMENT_HEADER,
                        " Atomic Spin Moments (uB)\n" + MOMENT_HEADER,
                    ),
                    ("Magnetic force (eV/uB)", "Atomic Magnetic Forces (eV/uB)"),
                ],
            )
            old = dpdata.LabeledSystem(OUTCAR, fmt="vasp6_deltaspin/outcar")
            new = dpdata.LabeledSystem(path, fmt="vasp6_deltaspin/outcar")
            for name in ("spins", "force_mags", "energies", "forces", "virials"):
                np.testing.assert_array_equal(new[name], old[name])

    def test_unconstrained_output_is_not_a_force_label(self):
        with tempfile.TemporaryDirectory() as directory:
            path = patched_outcar(
                directory,
                [
                    (
                        "DeltaSpin final constrained observables",
                        "DeltaSpin-style unconstrained observables",
                    ),
                    (
                        "VASP PROCAR LORBIT=11 Projector Spin Moment (uB)",
                        "Atomic Spin Moments (uB)",
                    ),
                    ("Magnetic force (eV/uB)", "Atomic Magnetic Forces (eV/uB)"),
                ],
            )
            for check in (True, False):
                with self.assertRaisesRegex(ValueError, "unconstrained spin projections"):
                    dpdata.LabeledSystem(
                        path, fmt="vasp6_deltaspin/outcar", convergence_check=check
                    )

    def test_older_table_header_is_rejected(self):
        """Only the current ``elem cx cy cz`` table layout is supported."""
        old_header = (
            "   ion         element                   x                   y                   z\n"
        )
        with tempfile.TemporaryDirectory() as directory:
            path = patched_outcar(directory, [(MOMENT_HEADER, old_header)])
            with self.assertRaises(ValueError) as context:
                dpdata.LabeledSystem(path, fmt="vasp6_deltaspin/outcar")
        self.assertIn("table header", str(context.exception))


class TestVasp6DeltaSpinPoscar(unittest.TestCase):
    INCAR = (
        "SYSTEM = Fe2\n"
        "ENCUT = 400\n"
        "MAGMOM = 0 0 5.0  0 0 5.0\n"
        "LSORBIT = .TRUE.\n"
        "LNONCOLLINEAR = .TRUE.\n"
    )

    def dump(self, directory, **kwargs):
        system = dpdata.LabeledSystem(OUTCAR, fmt="vasp6_deltaspin/outcar")
        with open(os.path.join(directory, "INCAR"), "w") as fp:
            fp.write(self.INCAR)
        path = os.path.join(directory, "POSCAR")
        system.to("vasp6_deltaspin/poscar", path, **kwargs)
        with open(os.path.join(directory, "INCAR")) as fp:
            return system, path, fp.read()

    def test_incar_keys_are_written(self):
        with tempfile.TemporaryDirectory() as directory:
            _, _, incar = self.dump(directory)

        self.assertEqual(incar.count("MAGMOM"), 1)
        self.assertIn("LDELTASPIN = .TRUE.", incar)
        self.assertIn("DELTASPIN_ATOMS = 1 1", incar)
        self.assertIn("DELTASPIN_COMPONENTS = 1 1 1", incar)
        self.assertIn(
            "MAGMOM = 0.3500000138 -0.0000000001 2.6770001023 "
            "-0.3500000098 0.0000000000 2.6770000828",
            incar,
        )
        self.assertIn(
            "M_DELTASPIN = 0.3500000138 -0.0000000001 2.6770001023 "
            "-0.3500000098 0.0000000000 2.6770000828",
            incar,
        )
        self.assertIn("ENCUT = 400", incar)
        with tempfile.TemporaryDirectory() as directory:
            system = dpdata.LabeledSystem(OUTCAR, fmt="vasp6_deltaspin/outcar")
            with open(os.path.join(directory, "INCAR"), "w") as fp:
                fp.write(self.INCAR)
            out = os.path.join(directory, "POSCAR")
            system.to("vasp6_deltaspin/poscar", out)
            back = dpdata.System(out, fmt="vasp6_deltaspin/poscar")
        np.testing.assert_allclose(back["spins"][0], system["spins"][0], atol=1e-9)
        np.testing.assert_allclose(back["coords"][0], system["coords"][0], atol=1e-6)
        np.testing.assert_allclose(back["cells"][0], system["cells"][0], atol=1e-9)

    def test_constraint_flags(self):
        with tempfile.TemporaryDirectory() as directory:
            _, _, incar = self.dump(
                directory, deltaspin_atoms=[1, 0], deltaspin_components="0 0 1"
            )
        self.assertIn("DELTASPIN_ATOMS = 1 0", incar)
        self.assertIn("DELTASPIN_COMPONENTS = 0 0 1", incar)

    def test_invalid_flags_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                self.dump(directory, deltaspin_atoms=[1, 0, 1])
            with self.assertRaises(ValueError):
                self.dump(directory, deltaspin_components="0 2 1")

    def test_missing_spins_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            system = dpdata.LabeledSystem(OUTCAR, fmt="vasp6_deltaspin/outcar")
            system.data.pop("spins")
            with open(os.path.join(directory, "INCAR"), "w") as fp:
                fp.write(self.INCAR)
            with self.assertRaises(ValueError):
                system.to(
                    "vasp6_deltaspin/poscar", os.path.join(directory, "POSCAR")
                )


class TestVasp6DeltaSpinRelax(unittest.TestCase):
    """A short DeltaSpin relaxation: one table per ionic step."""

    def setUp(self):
        self.path = os.path.join("poscars", "OUTCAR.fe2.deltaspin.relax")
        self.system = dpdata.LabeledSystem(self.path, fmt="vasp6_deltaspin/outcar")

    def test_frames(self):
        self.assertEqual(self.system.get_nframes(), 2)
        np.testing.assert_allclose(
            self.system["energies"], [-14.38633426, -14.38637256], atol=1e-9
        )

    def test_each_frame_has_its_own_table(self):
        np.testing.assert_allclose(
            self.system["force_mags"][0],
            [
                [0.0072761923, 0.0000003343, 0.0518581897],
                [-0.0072805932, 0.0000003982, 0.0518628325],
            ],
            atol=1e-12,
        )
        np.testing.assert_allclose(
            self.system["force_mags"][1],
            [
                [0.0072827933, 0.0000000660, 0.0522787697],
                [-0.0072848392, 0.0000000703, 0.0522803643],
            ],
            atol=1e-12,
        )
        np.testing.assert_allclose(
            self.system["spins"][1],
            [
                [0.3499999840, -0.0000000002, 2.6770000195],
                [-0.3499999851, -0.0000000006, 2.6770000302],
            ],
            atol=1e-12,
        )

    def test_matches_plain_outcar_reader(self):
        plain = dpdata.LabeledSystem(self.path, fmt="vasp/outcar")
        self.assertEqual(plain.get_nframes(), self.system.get_nframes())
        np.testing.assert_allclose(plain["energies"], self.system["energies"])
        np.testing.assert_allclose(plain["forces"], self.system["forces"])

    def test_full_virial_takes_precedence_per_frame(self):
        # Cartesian rows from a VASP 6 DeltaSpin Fe32 OUTCAR.
        tensor = """\
 Virial tensor (eV/cell)
                               x                             y                             z
--------------------------------------------------------------------------------------------
 x           224.683794235293135             0.001300274837711            -0.002709951633648
 y             0.001308828306185           227.061393271659199            -0.000557031115406
 z            -0.002704551330098            -0.000558405783358           227.065333929952885
--------------------------------------------------------------------------------------------

"""
        energy = "  free  energy   TOTEN"
        with tempfile.TemporaryDirectory() as directory:
            path = patched_outcar(
                directory, [(energy, tensor + energy)], source=self.path
            )
            system = dpdata.LabeledSystem(path, fmt="vasp6_deltaspin/outcar")

        expected = np.array(
            [
                [224.683794235293135, 0.001308828306185, -0.002704551330098],
                [0.001300274837711, 227.061393271659199, -0.000558405783358],
                [-0.002709951633648, -0.000557031115406, 227.065333929952885],
            ]
        )
        np.testing.assert_array_equal(system["virials"][0], expected)
        np.testing.assert_array_equal(system["virials"][1], self.system["virials"][1])

        xyz = io.StringIO()
        system.to("gpumd/xyz", xyz)
        header = xyz.getvalue().splitlines()[1]
        values = header.split('virial="')[1].split('"')[0]
        np.testing.assert_allclose(
            np.fromstring(values, sep=" "), expected.ravel(), rtol=1e-12, atol=0
        )


if __name__ == "__main__":
    unittest.main()
