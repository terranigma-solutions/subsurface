from __future__ import annotations

import os
import pathlib

import numpy as np
import pytest
import hashlib
import json

import subsurface
from subsurface import StructuredGrid, optional_requirements
from subsurface.modules.reader.volume.read_volume import pv_cast_to_structured_grid, read_VTK_structured_grid
from subsurface.modules.visualization import to_pyvista_grid, pv_plot
from tests.conftest import RequirementsLevel

pytestmark = pytest.mark.skipif(
    condition=(RequirementsLevel.READ_VOLUME) not in RequirementsLevel.REQUIREMENT_LEVEL_TO_TEST(),
    reason="Need to set the READ_VOLUME"
)


def generate_vtk_rectilinear():
    """ Use this function only to generate vtk files for testing purposes """
    pyvista = optional_requirements.require_pyvista()
    grid: pyvista.RectilinearGrid = pyvista.examples.load_rectilinear()
    grid.cell_data['Cell Number'] = range(grid.n_cells)
    grid.cell_data['Random'] = np.random.rand(grid.n_cells)
    grid.plot(scalars='Random')

    # Write vtk
    grid.save("test_rectilinear.vtk")


def generate_vtk_uniform():
    """ Use this function only to generate vtk files for testing purposes """
    pyvista = optional_requirements.require_pyvista()
    grid: pyvista.ImageData = pyvista.examples.load_uniform()
    grid.cell_data['Cell Number'] = range(grid.n_cells)
    grid.cell_data['Random'] = np.random.rand(grid.n_cells)
    grid.plot(scalars='Random')

    # Write vtk
    grid.save("test_uniform.vtk")


def generate_vtk_unstructured():
    """ Use this function only to generate vtk files for testing purposes """
    pyvista = optional_requirements.require_pyvista()
    grid: pyvista.ImageData = pyvista.examples.load_hexbeam()
    grid.cell_data['Cell Number'] = range(grid.n_cells)

    # Write vtk
    grid.save("test_unstruct.vtk")


# TODO: [x] Make vtk reader using probably pyvista
# TODO: [x] Convert to structured data
# TODO: [ ] Export to le file

pf = pathlib.Path(__file__).parent.absolute()
data_path = pf.joinpath('../../data/volume/')


@pytest.mark.liquid_earth
def test_vtk_uniform_to_structured_data() -> subsurface.StructuredData:
    # read vtk file with pyvista
    pv = optional_requirements.require_pyvista()
    filepath = data_path.joinpath('test_uniform.vtk')
    pyvista_obj: pv.DataSet = pv.read(filepath)

    pyvista_struct: pv.ImageData = pv_cast_to_structured_grid(pyvista_obj)

    active_scalars = "Cell Number"

    if PLOT := False:
        pyvista_struct.set_active_scalars(active_scalars)
        pyvista_struct.plot()

    struct: subsurface.StructuredData = subsurface.StructuredData.from_pyvista(
        pyvista_object=pyvista_obj,
        data_array_name=active_scalars
    )

    sg: subsurface.StructuredGrid = StructuredGrid(struct)

    mesh = to_pyvista_grid(sg)
    pv_plot([mesh], image_2d=True)

    assert struct.shape == (9, 9, 9)
    assert struct.bounds == {'x': (0.5, 8.5), 'y': (0.5, 8.5), 'z': (0.5, 8.5)}
    assert struct.values.min() == 0
    assert struct.values.max() == 728
    assert struct.values[2][4][6] == 524

    return struct


@pytest.mark.liquid_earth
def test_vtk_nonuniform_rectilinear_to_structured_data():
    # read vtk file with pyvista
    pv = optional_requirements.require_pyvista()
    filepath = data_path.joinpath('test_rectilinear.vtk')
    pyvista_obj: pv.DataSet = pv.read(filepath)

    pyvista_struct: pv.StructuredGrid = pv_cast_to_structured_grid(pyvista_obj)

    active_scalars = "Cell Number"

    if PLOT := False:
        pyvista_struct.set_active_scalars(active_scalars)
        pyvista_struct.plot()

    try:
        struct: subsurface.StructuredData = subsurface.StructuredData.from_pyvista(
            pyvista_object=pyvista_obj,
            data_array_name=active_scalars
        )
        raise ValueError("A NotImplementedError should have been raised.")
    except NotImplementedError as e:
        assert "Non-uniform rectilinear grid conversion is not yet implemented." in e.args[0]


CUBE_2X2X2 = """# vtk DataFile Version 3.0
2x2x2 rectilinear cube
ASCII
DATASET RECTILINEAR_GRID
DIMENSIONS 3 3 3
X_COORDINATES 3 float
0.0 0.5 1.0
Y_COORDINATES 3 float
0.0 0.5 1.0
Z_COORDINATES 3 float
0.0 0.5 1.0
CELL_DATA 8
SCALARS cell_id int 1
LOOKUP_TABLE default
0 1 2 3 4 5 6 7
"""


def _drawn_box(struct: subsurface.StructuredData) -> dict:
    """The box LiquidEarth draws for a format 2 file: the stored bounds plus half a spacing on each side."""
    binary = struct.to_binary(format_version=2)
    header = json.loads(binary[4:4 + int.from_bytes(binary[:4], "little")])
    box = {}
    for dim, size in zip(header["dims"], header["data_shape"]):
        low, high = header["bounds"][dim]
        half = (high - low) / (size - 1) / 2
        box[dim] = (low - half, high + half)
    return box


@pytest.mark.liquid_earth
def test_vtk_cube_keeps_its_full_extent__gen15011(tmp_path):
    path = tmp_path / "cube.vtk"
    path.write_text(CUBE_2X2X2)

    struct = read_VTK_structured_grid(str(path), "cell_id")

    assert struct.bounds == {'x': (0.25, 0.75), 'y': (0.25, 0.75), 'z': (0.25, 0.75)}
    assert _drawn_box(struct) == {'x': (0.0, 1.0), 'y': (0.0, 1.0), 'z': (0.0, 1.0)}
    np.testing.assert_array_equal(struct.values.ravel(order="F"), np.arange(8))


@pytest.mark.liquid_earth
def test_vtk_coordinates_are_the_cell_centres__gen15011():
    pv = optional_requirements.require_pyvista()
    # A different origin, spacing and number of cells per axis, so that swapped axes do not pass.
    grid = pv.ImageData(dimensions=(3, 4, 6), spacing=(10.0, 2.5, 0.5), origin=(-7.0, 100.0, -50.0))
    grid.cell_data["cell_id"] = np.arange(grid.n_cells)

    struct = subsurface.StructuredData.from_pyvista(grid, "cell_id")

    assert struct.shape == (2, 3, 5)
    x, y, z = np.meshgrid(*(struct.data.coords[dim].values for dim in "xyz"), indexing="ij")
    centres = np.column_stack([axis.ravel(order="F") for axis in (x, y, z)])
    np.testing.assert_allclose(centres, grid.cell_centers().points)
    np.testing.assert_array_equal(struct.values.ravel(order="F"), grid.cell_data["cell_id"])
    np.testing.assert_allclose(np.ravel(list(_drawn_box(struct).values())), grid.bounds)


def test_vtk_file_to_binary():
    struct: subsurface.StructuredData = test_vtk_uniform_to_structured_data()
    print(struct.bounds)

    struct.active_data_array_name = "Cell Number"
    binary_cell_number = struct.to_binary()

    assert hashlib.sha256(binary_cell_number).hexdigest() == '6e4c3376c7f59e328f71402abdb551b625142a2dfd1e8389339fd11ff04fc67a'

    struct.active_data_array_name = "Random"
    binary_random = struct.to_binary()
        # "Random" here is from how the file was originally created, but that file has been committed, is not randomly generated again.

    assert hashlib.sha256(binary_random).hexdigest() == '2e850a851fdc3ae8e6452fd5cc76dac7c11a79e4a367addc19f3a6cbc7019448'

    if WRITE_TO_DISK := False:
        new_file = open("test_volume_Cell Number.le", "wb")
        new_file.write(binary_cell_number)
        new_file = open("test_volume_Random.le", "wb")
        new_file.write(binary_random)


def test_vtk_file_to_structured_data__gen11818__idn63() -> subsurface.StructuredData:

    pv = optional_requirements.require_pyvista()

    devops_path = pathlib.Path(os.getenv('TERRA_PATH_DEVOPS'))
    filepath = devops_path.joinpath(r"volume/VTK/IDN-63/muon.vtk")

    pyvista_obj: pv.DataSet = pv.read(filepath)

    pyvista_struct = pv_cast_to_structured_grid(pyvista_obj)

    struct: subsurface.StructuredData = subsurface.StructuredData.from_pyvista(
        pyvista_object=pyvista_obj,
        data_array_name="model_name"
    )

    sg: subsurface.StructuredGrid = StructuredGrid(struct)

    mesh = to_pyvista_grid(sg)
    pv_plot([mesh], image_2d=True)

    assert struct.shape == (100, 139, 46)
    assert round((struct.bounds['x'][1] + struct.values.max()) / struct.values[50][70][20], 4) == 1.6388

    return struct


def test_vtk_file_to_structured_data__idn69__gen12023() -> subsurface.StructuredData:

    pv = optional_requirements.require_pyvista()

    devops_path = pathlib.Path(os.getenv('TERRA_PATH_DEVOPS'))
    filepath = devops_path.joinpath(r"volume/VTK/IDN-69/idn69.vtk")

    pyvista_obj: pv.DataSet = pv.read(filepath)

    pyvista_struct = pv_cast_to_structured_grid(pyvista_obj)

    struct: subsurface.StructuredData = subsurface.StructuredData.from_pyvista(
        pyvista_object=pyvista_obj,
        data_array_name="density"
    )

    sg: subsurface.StructuredGrid = StructuredGrid(struct)

    mesh = to_pyvista_grid(sg)
    pv_plot([mesh], image_2d=True)

    assert struct.shape == (175, 112, 163)
    assert round((struct.bounds['y'][0]/1000000 + struct.values.max()) / struct.values[90][60][80], 4) == 3.7342

    return struct


def test_vtk_unstructured():
    pv = optional_requirements.require_pyvista()
    filepath = data_path.joinpath('test_unstruct.vtk')
    pyvista_obj: pv.DataSet = pv.read(filepath)

    try:
        pv_cast_to_structured_grid(pyvista_obj)
        raise Exception("The above cast to structured grid should have raised an exception.")
    except ValueError as e:
        assert e.args[0] == "Cannot generally convert unstructured grids to structured grids."
