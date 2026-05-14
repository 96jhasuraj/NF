import pytest
import torch

from core.tensor_utils import (
    get_device,
    memory_stats,
    _to_device,
    assert_shape,
    assert_dtype,
    assert_finite,
    normalize,
    batch_cosine_similarity,
    Tensorstats
)

def test_get_device_explicit_cpu():
    device = get_device("cpu")
    assert device.type == "cpu"


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA not available"
)
def test_get_device_explicit_cuda():
    device = get_device("cuda")
    assert device.type == "cuda"


def test_get_device_auto():
    device = get_device()
    assert device.type in ["cpu", "cuda"]


def test_memory_stats_cpu():
    stats = memory_stats(torch.device("cpu"))

    assert "device" in stats
    assert stats["device"] == "cpu"


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA not available"
)
def test_memory_stats_cuda():
    stats = memory_stats(torch.device("cuda"))

    assert "allocated_gb" in stats
    assert "reserved_gb" in stats
    assert "free_memory_gb" in stats

def test_to_device_cpu():
    x = torch.randn(2, 3)
    y = _to_device(x, torch.device("cpu"))

    assert y.device.type == "cpu"


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA not available"
)
def test_to_device_cuda():
    x = torch.randn(2, 3)
    y = _to_device(x, torch.device("cuda"))

    assert y.device.type == "cuda"


def test_assert_shape_success():
    x = torch.randn(2, 3)

    # should not raise
    assert_shape(x, (2, 3))


def test_assert_shape_failure():
    x = torch.randn(2, 3)

    with pytest.raises(ValueError):
        assert_shape(x, (3, 2))


def test_assert_dtype_success():
    x = torch.randn(2, 3, dtype=torch.float32)

    assert_dtype(x, torch.float32)


def test_assert_dtype_failure():
    x = torch.randn(2, 3, dtype=torch.float32)

    with pytest.raises(ValueError):
        assert_dtype(x, torch.float64)


def test_assert_finite_success():
    x = torch.tensor([1.0, 2.0, 3.0])

    assert_finite(x)


def test_assert_finite_nan():
    x = torch.tensor([1.0, float("nan")])

    with pytest.raises(ValueError):
        assert_finite(x)


def test_assert_finite_inf():
    x = torch.tensor([1.0, float("inf")])

    with pytest.raises(ValueError):
        assert_finite(x)


def test_normalize_unit_norm():
    x = torch.tensor([[3.0, 4.0]])

    y = normalize(x, dim=-1)

    norm = y.norm(dim=-1)

    assert torch.allclose(norm, torch.tensor([1.0]))


def test_normalize_shape_preserved():
    x = torch.randn(5, 10)

    y = normalize(x)

    assert y.shape == x.shape


def test_batch_cosine_similarity_identical():
    x = torch.tensor([[1.0, 0.0]])

    sim = batch_cosine_similarity(x, x)

    assert torch.allclose(sim, torch.tensor([1.0]))


def test_batch_cosine_similarity_orthogonal():
    a = torch.tensor([[1.0, 0.0]])
    b = torch.tensor([[0.0, 1.0]])

    sim = batch_cosine_similarity(a, b)

    assert torch.allclose(sim, torch.tensor([0.0]))


def test_batch_cosine_similarity_batch():
    a = torch.tensor([
        [1.0, 0.0],
        [1.0, 1.0]
    ])

    b = torch.tensor([
        [1.0, 0.0],
        [-1.0, -1.0]
    ])

    sim = batch_cosine_similarity(a, b)

    expected = torch.tensor([1.0, -1.0])

    assert torch.allclose(sim, expected, atol=1e-5)

def test_tensorstats_report_keys():
    x = torch.randn(4, 4)

    stats = Tensorstats().report(x)

    expected_keys = {
        "shape",
        "dtype",
        "device",
        "mean",
        "std",
        "min",
        "max",
        "nans",
        "infs"
    }

    assert expected_keys == set(stats.keys())


def test_tensorstats_values():
    x = torch.tensor([1.0, 2.0, 3.0])

    stats = Tensorstats().report(x)

    assert stats["shape"] == x.shape
    assert stats["dtype"] == x.dtype
    assert stats["nans"] == 0
    assert stats["infs"] == 0


def test_tensorstats_detect_nan_inf():
    x = torch.tensor([1.0, float("nan"), float("inf")])

    stats = Tensorstats().report(x)

    assert stats["nans"] == 1
    assert stats["infs"] == 1