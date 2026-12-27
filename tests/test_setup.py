import vtk

import aero_copilot


def test_package_is_installed():
    assert aero_copilot.__version__ == "0.1.0"


def test_vtk_can_make_a_shape():
    # VTK reads the car surface files in step 1, so check it works now
    cube = vtk.vtkCubeSource()
    cube.Update()
    assert cube.GetOutput().GetNumberOfCells() == 6
