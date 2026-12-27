import pytest

torch = pytest.importorskip("torch")  # skipped where the optional ml packages are not installed

from aero_copilot.network import SurfaceNetwork  # noqa: E402
from aero_copilot.training import Cars, Predictor, Scale, field_error, train  # noqa: E402


@pytest.fixture
def made_up_cars():
    """Boxes of points where pressure and drag follow simple rules we chose."""
    torch.manual_seed(0)
    width = 0.5 + torch.rand(12, 1, 1)
    points = torch.rand(12, 400, 6) * 2 - 1
    points[..., 1:2] *= width
    pressure = -points[..., 3:4]
    fields = torch.cat([pressure, torch.zeros(12, 400, 3)], dim=-1)
    forces = torch.cat([width[:, 0], -width[:, 0]], dim=-1)
    return Cars(points, fields, forces)


def test_any_number_of_points_in_any_order():
    network = SurfaceNetwork().eval()
    points = torch.randn(2, 300, 6)
    fields, forces = network(points)
    assert fields.shape == (2, 300, 4) and forces.shape == (2, 2)
    order = torch.randperm(300)
    fields_again, forces_again = network(points[:, order])
    torch.testing.assert_close(fields_again, fields[:, order], atol=1e-4, rtol=1e-3)
    torch.testing.assert_close(forces_again, forces, atol=1e-4, rtol=1e-3)


def test_it_learns_a_simple_rule(made_up_cars):
    predictor, _ = train(made_up_cars, steps=150, points_per_car=200)
    fields, forces = predictor(made_up_cars.points)
    assert field_error(made_up_cars.fields, fields) < 0.3
    average = (made_up_cars.forces - made_up_cars.forces.mean(dim=0)).abs().mean()
    assert (made_up_cars.forces - forces).abs().mean() < average / 2


def test_saved_network_gives_the_same_answer(made_up_cars, tmp_path):
    predictor, _ = train(made_up_cars, steps=2, points_per_car=50)
    predictor.save(tmp_path / "network.pt")
    again = Predictor.load(tmp_path / "network.pt", "cpu")
    torch.testing.assert_close(again(made_up_cars.points), predictor(made_up_cars.points))


def test_scale_can_be_undone():
    values = torch.randn(5, 7, 3) * 40 + 9
    scale = Scale.of(values)
    torch.testing.assert_close(scale.restore(scale.shrink(values)), values, atol=1e-4, rtol=1e-4)
