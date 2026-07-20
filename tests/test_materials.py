import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from waam_thermal.materials import density, specific_heat, thermal_conductivity


def test_material_properties_are_positive():
    temperature = np.linspace(25.0, 2230.0, 50)
    assert np.all(thermal_conductivity(temperature) > 0)
    assert np.all(density(temperature) > 0)
    assert np.all(specific_heat(temperature) > 0)
