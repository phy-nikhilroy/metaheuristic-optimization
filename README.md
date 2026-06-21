# Metaheuristic Optimization Algorithms

A comprehensive Python implementation of six metaheuristic optimization algorithms with low-level hybridization capabilities and GPU acceleration support.

## Features

- **Six Core Algorithms**: PSO, GSA, GA, SA, TS, ACO
- **Unified Interface**: All algorithms inherit from a common base class
- **16+ Benchmark Functions**: Standard test suite for performance evaluation
- **Hybridization Support**: Ready for relay and teamwork hybrid implementations
- **GPU Acceleration**: CUDA-based implementations for scalable performance
- **Comprehensive Testing**: Unit tests for all components
- **Visualization Tools**: Convergence plots and performance analysis

## Algorithms

### Population-Based (Swarm Intelligence)

1. **Particle Swarm Optimization (PSO)**
   - Inspired by bird flocking behavior
   - Fast convergence, good for continuous optimization
   - Parameters: `n_particles`, `w` (inertia), `c1`, `c2` (cognitive/social coefficients)

2. **Gravity Search Algorithm (GSA)**
   - Based on Newton's law of gravity
   - Physics-inspired momentum and attraction
   - Parameters: `n_agents`, `G0` (initial gravity), `alpha` (decay rate)

3. **Genetic Algorithm (GA)**
   - Evolutionary approach with selection, crossover, mutation
   - Simulated Binary Crossover (SBX) and Polynomial Mutation
   - Parameters: `pop_size`, `crossover_rate`, `mutation_rate`

4. **Ant Colony Optimization (ACO)**
   - Based on ant foraging with pheromone trails
   - ACO_R variant for continuous optimization
   - Parameters: `n_ants`, `archive_size`, `q` (locality), `xi` (evaporation)

### Single-Solution (Trajectory-Based)

5. **Simulated Annealing (SA)**
   - Inspired by metallurgical annealing process
   - Probabilistic acceptance of worse solutions
   - Parameters: `initial_temp`, `final_temp`, `alpha` (cooling rate)

6. **Tabu Search (TS)**
   - Memory-based search with tabu list
   - Aspiration criterion for flexibility
   - Parameters: `tabu_tenure`, `num_neighbors`

## Installation

```bash
# Clone repository
git clone https://github.com/yourusername/metaheuristic-optimization.git
cd metaheuristic-optimization

# Install dependencies
pip install -r requirements.txt

# Install package
pip install -e .
```

## Quick Start

```python
from algorithms.pso import PSO
from benchmarks.functions import Sphere

# Define optimization problem
objective = Sphere(dim=30)

# Initialize optimizer
optimizer = PSO(
    objective_func=objective,
    bounds=objective.bounds,
    n_particles=30,
    max_iter=100,
    verbose=True
)

# Run optimization
best_solution, best_fitness, stats = optimizer.run()

print(f"Best solution: {best_solution}")
print(f"Best fitness: {best_fitness}")
print(f"Execution time: {stats['execution_time']:.3f}s")
```

## Benchmark Functions

The package includes 16+ standard benchmark functions:

**Unimodal Functions** (F1-F7):
- Sphere, Schwefel 2.22, Schwefel 1.2, Schwefel 2.21
- Rosenbrock, Step, Quartic

**Multimodal Functions** (F8-F16):
- Rastrigin, Ackley, Griewank, Schwefel
- Levy, Michalewicz, Zakharov, Alpine, Happy Cat

```python
from benchmarks.functions import get_benchmark_suite

# Get all benchmark functions
functions = get_benchmark_suite(dim=30)

for func in functions:
    print(f"{func.name}: Optimum = {func.global_optimum}")
```

## Hybridization

The architecture supports two types of low-level hybridization:

### Relay Hybrids
Sequential execution: one algorithm explores, another exploits
```python
from hybrids.relay_hybrids import RelayHybrid

hybrid = RelayHybrid(
    explorer=PSO(...),  # Global search
    exploiter=SA(...),  # Local refinement
    switch_iteration=50
)
```

### Teamwork Hybrids
Parallel cooperation with information exchange
```python
from hybrids.teamwork_hybrids import TeamworkHybrid

hybrid = TeamworkHybrid(
    algorithms=[PSO(...), GSA(...)],
    exchange_frequency=10
)
```

## GPU Acceleration

GPU-accelerated versions using CUDA/CuPy:

```python
from gpu_acceleration.gpu_optimizers import GPU_PSO

# Requires: CUDA toolkit, CuPy
gpu_optimizer = GPU_PSO(
    objective_func=objective,
    bounds=bounds,
    n_particles=1000,  # Scale up on GPU
    max_iter=500
)
```

## Performance Comparison

```python
from experiments.compare_algorithms import compare_on_benchmarks

# Compare all algorithms
results = compare_on_benchmarks(
    algorithms=['PSO', 'GSA', 'GA', 'SA', 'TS', 'ACO'],
    functions=['Sphere', 'Rastrigin', 'Ackley'],
    dim=30,
    n_runs=30
)

# Plot results
results.plot_convergence()
results.generate_report()
```

## Project Structure

```
metaheuristic-optimization/
├── algorithms/           # Core algorithm implementations
│   ├── base_optimizer.py
│   ├── pso.py
│   ├── gsa.py
│   ├── ga.py
│   ├── sa.py
│   ├── ts.py
│   └── aco.py
├── hybrids/             # Hybrid algorithms
├── benchmarks/          # Test functions
├── gpu_acceleration/    # CUDA implementations
├── experiments/         # Experimental scripts
├── utils/              # Utilities and visualization
└── tests/              # Unit tests
```

## Running Tests

```bash
# Run all tests
pytest tests/

# Run specific test
pytest tests/test_algorithms.py

# With coverage
pytest --cov=algorithms tests/
```

## Results
-----------

## Contributing

Contributions are welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Add tests for new features
4. Submit a pull request

## License

MIT License - see LICENSE file for details

## Contact

For questions or issues, please open an issue on GitHub or contact [phy.nikhilroy@gmail.com].

## Citation

If you use this code in your research, please cite:

```bibtex
@software{metaheuristic_optimization,
  title={Metaheuristic Optimization Algorithms with Hybridization},
  author={Nikhil Roy},
  year={2024},
  url={https://github.com/phy-nikhilroy/metaheuristic-optimization}
}
```
