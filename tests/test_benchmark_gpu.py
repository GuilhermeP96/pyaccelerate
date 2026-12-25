"""GPU benchmark result semantics without real accelerator hardware."""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from pyaccelerate import benchmark


class _Array:
    def astype(self, _dtype):
        return self

    def __mul__(self, _other):
        return self

    def __add__(self, _other):
        return self


def _device(backend):
    return SimpleNamespace(
        name="Fixture GPU",
        backend=backend,
        _index=0,
        memory_gb=4.0,
        shared_memory_gb=2.0,
        total_memory_gb=6.0,
        vulkan_version="",
        is_discrete=True,
    )


def _run(backend, libraries=None, *, usable=True, detected=True, size=4, iterations=2):
    gpu = _device(backend)
    gpu_module = SimpleNamespace(
        gpu_available=lambda: usable,
        best_gpu=lambda: gpu if usable else None,
        detect_all=lambda: [gpu] if detected else [],
    )
    modules = {"pyaccelerate.gpu": gpu_module, **(libraries or {})}
    with patch.dict(sys.modules, modules):
        return benchmark.run_gpu(size=size, iterations=iterations)


class TestGpuBenchmarkSemantics(unittest.TestCase):
    def test_non_positive_dimensions_are_rejected_before_backend_dispatch(self):
        for size, iterations in ((0, 1), (-1, 1), (4, 0), (4, -1)):
            for detected in (True, False):
                with self.subTest(size=size, iterations=iterations, detected=detected):
                    with patch.object(
                        benchmark, "_bench_cuda", return_value={"available": True}
                    ) as cuda:
                        result = _run(
                            "cuda", usable=detected, detected=detected,
                            size=size, iterations=iterations,
                        )
                    cuda.assert_not_called()
                    self.assertFalse(result["available"])
                    self.assertIs(result["device_detected"], detected)
                    self.assertFalse(result["compute_succeeded"])
                    self.assertEqual(result["error"], "size and iterations must be > 0")
                    self.assertNotIn("gflops", result)

    def test_cuda_success_preserves_gpu_throughput_after_synchronization(self):
        sync_calls = []

        class Device:
            def __init__(self, index):
                self.index = index

            def __enter__(self):
                return self

            def __exit__(self, *_exc):
                return False

            def synchronize(self):
                sync_calls.append(self.index)

        cupy = SimpleNamespace(
            cuda=SimpleNamespace(Device=Device),
            random=SimpleNamespace(random=lambda *_a, **_kw: _Array()),
            float32=object(),
        )
        result = _run("cuda", {"cupy": cupy})
        self.assertTrue(result["available"])
        self.assertTrue(result["device_detected"])
        self.assertTrue(result["compute_succeeded"])
        self.assertEqual(result["backend"], "cuda")
        self.assertEqual(result["detected_device"], "Fixture GPU")
        self.assertIn("gflops", result)
        self.assertNotIn("proxy_gflops", result)
        self.assertNotIn("error", result)
        self.assertEqual(sync_calls, [0, 0])

    def test_cuda_import_failure_is_not_a_successful_benchmark(self):
        result = _run("cuda", {"cupy": None})
        self.assertFalse(result["available"])
        self.assertTrue(result["device_detected"])
        self.assertFalse(result["compute_succeeded"])
        self.assertEqual(result["backend"], "cuda")
        self.assertIn("error", result)
        self.assertNotIn("gflops", result)

    def test_cuda_synchronization_failure_is_not_reported_as_success(self):
        class Device:
            def __init__(self, _index):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *_exc):
                return False

            def synchronize(self):
                raise RuntimeError("device synchronize failed")

        cupy = SimpleNamespace(
            cuda=SimpleNamespace(Device=Device),
            random=SimpleNamespace(random=lambda *_a, **_kw: _Array()),
            float32=object(),
        )
        result = _run("cuda", {"cupy": cupy})
        self.assertFalse(result["available"])
        self.assertTrue(result["device_detected"])
        self.assertFalse(result["compute_succeeded"])
        self.assertEqual(result["error"], "device synchronize failed")
        self.assertNotIn("gflops", result)

    def test_numpy_proxy_is_not_reported_as_gpu_throughput(self):
        numpy = SimpleNamespace(
            random=SimpleNamespace(random=lambda *_a: _Array()),
            float32=object(),
        )
        result = _run("opencl", {"numpy": numpy})
        self.assertFalse(result["available"])
        self.assertTrue(result["device_detected"])
        self.assertFalse(result["compute_succeeded"])
        self.assertEqual(result["detected_backend"], "opencl")
        self.assertEqual(result["detected_device"], "Fixture GPU")
        self.assertEqual(result["backend"], "cpu")
        self.assertEqual(result["device"], "CPU")
        self.assertEqual(result["proxy_backend"], "numpy")
        self.assertTrue(result["proxy_succeeded"])
        self.assertIn("proxy_gflops", result)
        self.assertNotIn("gflops", result)
        self.assertNotIn("error", result)

    def test_numpy_proxy_failure_is_not_a_successful_benchmark(self):
        result = _run("opencl", {"numpy": None})
        self.assertFalse(result["available"])
        self.assertTrue(result["device_detected"])
        self.assertFalse(result["compute_succeeded"])
        self.assertEqual(result["backend"], "cpu")
        self.assertFalse(result["proxy_succeeded"])
        self.assertIn("error", result)
        self.assertNotIn("gflops", result)
        self.assertNotIn("proxy_gflops", result)

    def test_unusable_gpu_is_distinct_from_absent_gpu(self):
        for detected in (True, False):
            with self.subTest(detected=detected):
                result = _run("none", usable=False, detected=detected)
                self.assertIs(result["device_detected"], detected)
                self.assertFalse(result["available"])
                self.assertFalse(result["compute_succeeded"])
                self.assertNotIn("gflops", result)

    def test_intel_default_queue_does_not_prove_gpu_execution(self):
        dpnp = SimpleNamespace(
            random=SimpleNamespace(random=lambda *_a: _Array()),
            float32=object(),
        )
        result = _run("intel", {"dpnp": dpnp})
        self.assertFalse(result["available"])
        self.assertTrue(result["device_detected"])
        self.assertFalse(result["compute_succeeded"])
        self.assertEqual(result["detected_backend"], "intel")
        self.assertEqual(result["backend"], "unverified")
        self.assertEqual(result["unverified_backend"], "dpnp")
        self.assertIn("unverified_time_s", result)
        self.assertNotIn("gflops", result)

    def test_intel_import_failure_is_not_a_successful_benchmark(self):
        result = _run("intel", {"dpnp": None})
        self.assertFalse(result["available"])
        self.assertTrue(result["device_detected"])
        self.assertFalse(result["compute_succeeded"])
        self.assertEqual(result["backend"], "intel")
        self.assertIn("error", result)
        self.assertNotIn("gflops", result)
