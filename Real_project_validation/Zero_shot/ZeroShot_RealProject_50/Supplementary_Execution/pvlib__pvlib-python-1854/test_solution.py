import pytest
from pvlib import pvsystem


def test_pvsystem_accepts_single_array_instance():
    mount = pvsystem.FixedMount(surface_tilt=35, surface_azimuth=180)
    array = pvsystem.Array(mount=mount)

    system = pvsystem.PVSystem(arrays=array)

    assert isinstance(system.arrays, tuple)
    assert len(system.arrays) == 1
    assert system.arrays[0] is array


def test_pvsystem_single_array_preserves_array_attributes():
    mount = pvsystem.FixedMount(surface_tilt=20, surface_azimuth=90)
    array = pvsystem.Array(
        mount=mount,
        module_parameters={'pdc0': 100},
        modules_per_string=2,
        strings_per_inverter=3,
    )

    system = pvsystem.PVSystem(arrays=array)

    assert system.arrays[0].mount is mount
    assert system.arrays[0].module_parameters == {'pdc0': 100}
    assert system.arrays[0].modules_per_string == 2
    assert system.arrays[0].strings_per_inverter == 3