"""
Benchmark optimization functions for testing metaheuristics.

Includes unimodal, multimodal, fixed-dimension, and composite functions.
"""

import numpy as np
from typing import Callable, Tuple, List


class BenchmarkFunction:
    """Base class for benchmark functions."""
    
    def __init__(
        self, 
        name: str, 
        bounds: List[Tuple[float, float]], 
        global_optimum: float,
        optimal_solution: np.ndarray = None
    ):
        self.name = name
        self.bounds = bounds
        self.dim = len(bounds)
        self.global_optimum = global_optimum
        self.optimal_solution = optimal_solution
    
    def __call__(self, x: np.ndarray) -> float:
        """Evaluate function."""
        raise NotImplementedError


# ===== UNIMODAL FUNCTIONS =====

class Sphere(BenchmarkFunction):
    """F1: Sphere function - Unimodal, separable"""
    
    def __init__(self, dim: int = 30):
        bounds = [(-100, 100)] * dim
        super().__init__("Sphere", bounds, 0.0, np.zeros(dim))
    
    def __call__(self, x: np.ndarray) -> float:
        return np.sum(x ** 2)


class Schwefel_2_22(BenchmarkFunction):
    """F2: Schwefel 2.22 - Unimodal, non-separable"""
    
    def __init__(self, dim: int = 30):
        bounds = [(-10, 10)] * dim
        super().__init__("Schwefel 2.22", bounds, 0.0, np.zeros(dim))
    
    def __call__(self, x: np.ndarray) -> float:
        return np.sum(np.abs(x)) + np.prod(np.abs(x))


class Schwefel_1_2(BenchmarkFunction):
    """F3: Schwefel 1.2 - Unimodal, non-separable"""
    
    def __init__(self, dim: int = 30):
        bounds = [(-100, 100)] * dim
        super().__init__("Schwefel 1.2", bounds, 0.0, np.zeros(dim))
    
    def __call__(self, x: np.ndarray) -> float:
        return np.sum([np.sum(x[:i+1]) ** 2 for i in range(len(x))])


class Schwefel_2_21(BenchmarkFunction):
    """F4: Schwefel 2.21 - Unimodal"""
    
    def __init__(self, dim: int = 30):
        bounds = [(-100, 100)] * dim
        super().__init__("Schwefel 2.21", bounds, 0.0, np.zeros(dim))
    
    def __call__(self, x: np.ndarray) -> float:
        return np.max(np.abs(x))


class Rosenbrock(BenchmarkFunction):
    """F5: Rosenbrock function - Unimodal, narrow valley"""
    
    def __init__(self, dim: int = 30):
        bounds = [(-30, 30)] * dim
        super().__init__("Rosenbrock", bounds, 0.0, np.ones(dim))
    
    def __call__(self, x: np.ndarray) -> float:
        return np.sum(100 * (x[1:] - x[:-1] ** 2) ** 2 + (x[:-1] - 1) ** 2)


class Step(BenchmarkFunction):
    """F6: Step function - Discontinuous"""
    
    def __init__(self, dim: int = 30):
        bounds = [(-100, 100)] * dim
        super().__init__("Step", bounds, 0.0, np.zeros(dim))
    
    def __call__(self, x: np.ndarray) -> float:
        return np.sum(np.floor(x + 0.5) ** 2)


class Quartic(BenchmarkFunction):
    """F7: Quartic function with noise"""
    
    def __init__(self, dim: int = 30):
        bounds = [(-1.28, 1.28)] * dim
        super().__init__("Quartic", bounds, 0.0, np.zeros(dim))
    
    def __call__(self, x: np.ndarray) -> float:
        return np.sum(np.arange(1, len(x) + 1) * x ** 4) + np.random.random()


# ===== MULTIMODAL FUNCTIONS =====

class Rastrigin(BenchmarkFunction):
    """F8: Rastrigin - Highly multimodal"""
    
    def __init__(self, dim: int = 30):
        bounds = [(-5.12, 5.12)] * dim
        super().__init__("Rastrigin", bounds, 0.0, np.zeros(dim))
    
    def __call__(self, x: np.ndarray) -> float:
        return 10 * len(x) + np.sum(x ** 2 - 10 * np.cos(2 * np.pi * x))


class Ackley(BenchmarkFunction):
    """F9: Ackley - Multimodal with deep global minimum"""
    
    def __init__(self, dim: int = 30):
        bounds = [(-32, 32)] * dim
        super().__init__("Ackley", bounds, 0.0, np.zeros(dim))
    
    def __call__(self, x: np.ndarray) -> float:
        n = len(x)
        sum_sq = np.sum(x ** 2)
        sum_cos = np.sum(np.cos(2 * np.pi * x))
        return (-20 * np.exp(-0.2 * np.sqrt(sum_sq / n)) -
                np.exp(sum_cos / n) + 20 + np.e)


class Griewank(BenchmarkFunction):
    """F10: Griewank - Multimodal with product term"""
    
    def __init__(self, dim: int = 30):
        bounds = [(-600, 600)] * dim
        super().__init__("Griewank", bounds, 0.0, np.zeros(dim))
    
    def __call__(self, x: np.ndarray) -> float:
        sum_sq = np.sum(x ** 2)
        prod_cos = np.prod(np.cos(x / np.sqrt(np.arange(1, len(x) + 1))))
        return sum_sq / 4000 - prod_cos + 1


class Schwefel(BenchmarkFunction):
    """F11: Schwefel - Deceptive multimodal"""
    
    def __init__(self, dim: int = 30):
        bounds = [(-500, 500)] * dim
        optimal = np.ones(dim) * 420.9687
        super().__init__("Schwefel", bounds, 0.0, optimal)
    
    def __call__(self, x: np.ndarray) -> float:
        return 418.9829 * len(x) - np.sum(x * np.sin(np.sqrt(np.abs(x))))


class Levy(BenchmarkFunction):
    """F12: Levy function - Multimodal"""
    
    def __init__(self, dim: int = 30):
        bounds = [(-10, 10)] * dim
        super().__init__("Levy", bounds, 0.0, np.ones(dim))
    
    def __call__(self, x: np.ndarray) -> float:
        w = 1 + (x - 1) / 4
        term1 = np.sin(np.pi * w[0]) ** 2
        term2 = np.sum((w[:-1] - 1) ** 2 * (1 + 10 * np.sin(np.pi * w[:-1] + 1) ** 2))
        term3 = (w[-1] - 1) ** 2 * (1 + np.sin(2 * np.pi * w[-1]) ** 2)
        return term1 + term2 + term3


# ===== FIXED-DIMENSION MULTIMODAL FUNCTIONS =====

class Michalewicz(BenchmarkFunction):
    """F13: Michalewicz - Steep valleys"""
    
    def __init__(self, dim: int = 10, m: int = 10):
        bounds = [(0, np.pi)] * dim
        self.m = m
        # Known optimum for dim=10: -9.66015
        super().__init__("Michalewicz", bounds, -9.66015)
    
    def __call__(self, x: np.ndarray) -> float:
        i = np.arange(1, len(x) + 1)
        return -np.sum(np.sin(x) * np.sin(i * x ** 2 / np.pi) ** (2 * self.m))


class Zakharov(BenchmarkFunction):
    """F14: Zakharov function"""
    
    def __init__(self, dim: int = 30):
        bounds = [(-5, 10)] * dim
        super().__init__("Zakharov", bounds, 0.0, np.zeros(dim))
    
    def __call__(self, x: np.ndarray) -> float:
        sum1 = np.sum(x ** 2)
        sum2 = np.sum(0.5 * np.arange(1, len(x) + 1) * x)
        return sum1 + sum2 ** 2 + sum2 ** 4


# ===== MORE COMPLEX FUNCTIONS =====

class Alpine(BenchmarkFunction):
    """F15: Alpine function"""
    
    def __init__(self, dim: int = 30):
        bounds = [(-10, 10)] * dim
        super().__init__("Alpine", bounds, 0.0, np.zeros(dim))
    
    def __call__(self, x: np.ndarray) -> float:
        return np.sum(np.abs(x * np.sin(x) + 0.1 * x))


class HappyCat(BenchmarkFunction):
    """F16: Happy Cat function"""
    
    def __init__(self, dim: int = 30):
        bounds = [(-2, 2)] * dim
        super().__init__("Happy Cat", bounds, 0.0, np.ones(dim) * -1)
    
    def __call__(self, x: np.ndarray) -> float:
        alpha = 0.125
        norm_sq = np.sum(x ** 2)
        return ((norm_sq - len(x)) ** 2) ** alpha + \
               (0.5 * norm_sq + np.sum(x)) / len(x) + 0.5


# ===== BENCHMARK SUITE =====

def get_benchmark_suite(dim: int = 30) -> List[BenchmarkFunction]:
    """
    Get standard benchmark function suite.
    
    Args:
        dim: Dimensionality for scalable functions
        
    Returns:
        List of benchmark function instances
    """
    return [
        # Unimodal
        Sphere(dim),
        Schwefel_2_22(dim),
        Schwefel_1_2(dim),
        Schwefel_2_21(dim),
        Rosenbrock(dim),
        Step(dim),
        Quartic(dim),
        
        # Multimodal
        Rastrigin(dim),
        Ackley(dim),
        Griewank(dim),
        Schwefel(dim),
        Levy(dim),
        Michalewicz(min(dim, 10)),
        Zakharov(dim),
        Alpine(dim),
        HappyCat(dim),
    ]


def get_function_by_name(name: str, dim: int = 30) -> BenchmarkFunction:
    """Get specific benchmark function by name."""
    functions = {f.name: f for f in get_benchmark_suite(dim)}
    return functions.get(name)
