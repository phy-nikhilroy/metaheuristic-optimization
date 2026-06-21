# ==================================================
# Root __init__.py (main package)
# ==================================================
"""
Metaheuristic Optimization Package

Low-level hybridization of metaheuristic algorithms with GPU acceleration.

This package provides:
- Six core metaheuristic algorithms (PSO, GSA, GA, SA, TS, ACO)
- 16+ benchmark test functions
- Hybrid algorithm framework
- GPU acceleration support
- Comprehensive testing and visualization tools

Quick Start:
    from algorithms import PSO
    from benchmarks import Sphere
    
    # Define problem
    objective = Sphere(dim=30)
    
    # Create optimizer
    optimizer = PSO(
        objective_func=objective,
        bounds=objective.bounds,
        n_particles=30,
        max_iter=100
    )
    
    # Run optimization
    best_solution, best_fitness, stats = optimizer.run()
    print(f"Best fitness: {best_fitness}")

Modules:
    algorithms: Core optimization algorithms
    benchmarks: Test functions
    hybrids: Hybrid implementations
    gpu_acceleration: CUDA-accelerated versions
    utils: Visualization and analysis
    experiments: Benchmarking scripts

For detailed documentation, visit:
https://github.com/phy-nikhilroy/metaheuristic-optimization
"""

# Core imports for convenience
from algorithms import PSO, GSA, GA, SA, TS, ACO
from benchmarks import get_benchmark_suite

__version__ = '1.0.0'
__author__ = 'Nikhil Roy'
__email__ = 'phy.nikhilroy@gmail.com'
__license__ = 'MIT'

__all__ = [
    'PSO',
    'GSA',
    'GA',
    'SA',
    'TS',
    'ACO',
    'get_benchmark_suite',
]


def get_version():
    """Return package version."""
    return __version__


def list_algorithms():
    """
    List all available algorithms.
    
    Returns:
        Dictionary of algorithm names and descriptions
    """
    from algorithms import list_algorithms
    return list_algorithms()


def quick_benchmark(algorithm_name='PSO', function_name='Sphere', dim=10, verbose=True):
    """
    Quick benchmark test for demonstration.
    
    Args:
        algorithm_name: Algorithm to test
        function_name: Benchmark function to use
        dim: Problem dimensionality
        verbose: Print results
        
    Returns:
        Tuple of (best_solution, best_fitness, stats)
    """
    from algorithms import get_algorithm_by_name
    from benchmarks import get_function_by_name
    
    # Get function and algorithm
    func = get_function_by_name(function_name, dim)
    AlgorithmClass = get_algorithm_by_name(algorithm_name)
    
    # Run optimization
    optimizer = AlgorithmClass(
        objective_func=func,
        bounds=func.bounds,
        max_iter=50,
        verbose=False
    )
    
    result = optimizer.run()
    
    if verbose:
        print(f"\n{'='*50}")
        print(f"Quick Benchmark: {algorithm_name} on {function_name}")
        print(f"{'='*50}")
        print(f"Dimension: {dim}")
        print(f"Best Fitness: {result[1]:.6e}")
        print(f"Global Optimum: {func.global_optimum}")
        print(f"Error: {abs(result[1] - func.global_optimum):.6e}")
        print(f"Time: {result[2]['execution_time']:.3f}s")
        print(f"Evaluations: {result[2]['function_evaluations']}")
        print(f"{'='*50}\n")
    
    return result
