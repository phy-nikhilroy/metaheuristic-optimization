# Quick Start Guide

Get up and running with metaheuristic optimization in 5 minutes!

## Installation

### Step 1: Clone the Repository
```bash
git clone https://github.com/yourusername/metaheuristic-optimization.git
cd metaheuristic-optimization
```

### Step 2: Create Virtual Environment (Recommended)
```bash
# Using venv
python -m venv venv

# Activate on Linux/Mac
source venv/bin/activate

# Activate on Windows
venv\Scripts\activate
```

### Step 3: Install Dependencies
```bash
# Basic installation
pip install -r requirements.txt

# Development installation (editable mode)
pip install -e .

# With GPU support (optional, requires CUDA)
pip install -e ".[gpu]"

# With all development tools
pip install -e ".[dev,viz]"
```

## Running Your First Optimization

### Example 1: Simple PSO Optimization

Create a file `test_pso.py`:

```python
from algorithms import PSO
from benchmarks import Sphere

# Define the optimization problem
objective = Sphere(dim=30)  # 30-dimensional sphere function

# Create PSO optimizer
optimizer = PSO(
    objective_func=objective,      # Function to minimize
    bounds=objective.bounds,       # Search space bounds
    n_particles=30,                # Number of particles
    max_iter=100,                  # Maximum iterations
    w=0.7,                         # Inertia weight
    c1=1.5,                        # Cognitive coefficient
    c2=1.5,                        # Social coefficient
    verbose=True                   # Print progress
)

# Run optimization
best_solution, best_fitness, stats = optimizer.run()

# Print results
print(f"\n{'='*50}")
print(f"Optimization Complete!")
print(f"{'='*50}")
print(f"Best Solution: {best_solution[:5]}... (showing first 5 dimensions)")
print(f"Best Fitness: {best_fitness:.6e}")
print(f"Global Optimum: {objective.global_optimum}")
print(f"Error: {abs(best_fitness - objective.global_optimum):.6e}")
print(f"Time Taken: {stats['execution_time']:.3f} seconds")
print(f"Function Evaluations: {stats['function_evaluations']}")
```

Run it:
```bash
python test_pso.py
```

Expected output:
```
Iteration 0/100 | Best Fitness: 1.234567e+02 | Evaluations: 30
Iteration 10/100 | Best Fitness: 5.678901e+00 | Evaluations: 330
...
Iteration 90/100 | Best Fitness: 1.234567e-10 | Evaluations: 2730

==================================================
Optimization Complete!
==================================================
Best Solution: [0.0001, -0.0002, 0.0001, 0.0000, -0.0001]...
Best Fitness: 1.234567e-10
Global Optimum: 0.0
Error: 1.234567e-10
Time Taken: 0.452 seconds
Function Evaluations: 3000
```

### Example 2: Compare Multiple Algorithms

Create `compare_algorithms.py`:

```python
from algorithms import PSO, GSA, GA, SA, TS, ACO
from benchmarks import Rastrigin
import matplotlib.pyplot as plt

# Define problem
objective = Rastrigin(dim=30)

# Create algorithms
algorithms = {
    'PSO': PSO(objective, objective.bounds, max_iter=100),
    'GSA': GSA(objective, objective.bounds, max_iter=100),
    'GA': GA(objective, objective.bounds, max_iter=100),
    'SA': SA(objective, objective.bounds, max_iter=100),
    'TS': TS(objective, objective.bounds, max_iter=100),
    'ACO': ACO(objective, objective.bounds, max_iter=100),
}

# Run and collect results
results = {}
for name, optimizer in algorithms.items():
    print(f"Running {name}...")
    best_sol, best_fit, stats = optimizer.run()
    results[name] = {
        'fitness': best_fit,
        'time': stats['execution_time'],
        'curve': stats['convergence_curve']
    }

# Print comparison
print("\n" + "="*70)
print(f"{'Algorithm':<10} {'Best Fitness':<20} {'Time (s)':<15}")
print("="*70)
for name, res in results.items():
    print(f"{name:<10} {res['fitness']:<20.6e} {res['time']:<15.3f}")
print("="*70)

# Plot convergence curves
plt.figure(figsize=(10, 6))
for name, res in results.items():
    plt.semilogy(res['curve'], label=name, linewidth=2)
plt.xlabel('Iteration')
plt.ylabel('Best Fitness (log scale)')
plt.title('Algorithm Comparison on Rastrigin Function')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('comparison.png', dpi=300, bbox_inches='tight')
print("\nPlot saved as 'comparison.png'")
```

### Example 3: Test on Multiple Functions

Create `benchmark_test.py`:

```python
from algorithms import PSO
from benchmarks import get_benchmark_suite

# Get all benchmark functions
functions = get_benchmark_suite(dim=10)  # Use 10D for faster testing

print("Testing PSO on all benchmark functions...\n")

for func in functions:
    # Create optimizer
    optimizer = PSO(
        objective_func=func,
        bounds=func.bounds,
        n_particles=20,
        max_iter=50,
        verbose=False
    )
    
    # Run optimization
    _, best_fitness, _ = optimizer.run()
    
    # Calculate error
    error = abs(best_fitness - func.global_optimum)
    
    # Print result
    print(f"{func.name:15s} | Fitness: {best_fitness:12.6e} | "
          f"Error: {error:12.6e}")
```

## Using Specific Algorithms

### Particle Swarm Optimization (PSO)
```python
from algorithms import PSO

optimizer = PSO(
    objective_func=objective,
    bounds=bounds,
    n_particles=30,    # Population size
    w=0.7,            # Inertia weight (exploration vs exploitation)
    c1=1.5,           # Cognitive coefficient (personal best)
    c2=1.5,           # Social coefficient (global best)
    max_iter=100
)
```

### Gravity Search Algorithm (GSA)
```python
from algorithms import GSA

optimizer = GSA(
    objective_func=objective,
    bounds=bounds,
    n_agents=30,      # Population size
    G0=100.0,         # Initial gravitational constant
    alpha=20.0,       # Decay rate
    max_iter=100
)
```

### Genetic Algorithm (GA)
```python
from algorithms import GA

optimizer = GA(
    objective_func=objective,
    bounds=bounds,
    pop_size=50,              # Population size (must be even)
    crossover_rate=0.8,       # Probability of crossover
    mutation_rate=0.1,        # Probability of mutation
    tournament_size=3,        # Tournament selection size
    elitism_count=2,          # Number of elite individuals
    max_iter=100
)
```

### Simulated Annealing (SA)
```python
from algorithms import SA

optimizer = SA(
    objective_func=objective,
    bounds=bounds,
    initial_temp=100.0,   # Starting temperature
    final_temp=0.01,      # Stopping temperature
    alpha=0.95,           # Cooling rate
    max_iter=1000
)
```

### Tabu Search (TS)
```python
from algorithms import TS

optimizer = TS(
    objective_func=objective,
    bounds=bounds,
    tabu_tenure=10,           # Size of tabu list
    num_neighbors=20,         # Neighbors per iteration
    aspiration_enabled=True,  # Allow tabu moves if best
    max_iter=500
)
```

### Ant Colony Optimization (ACO)
```python
from algorithms import ACO

optimizer = ACO(
    objective_func=objective,
    bounds=bounds,
    n_ants=20,           # Number of ants
    archive_size=10,     # Solution archive size
    q=0.1,              # Locality of search
    xi=0.85,            # Pheromone evaporation rate
    max_iter=100
)
```

## Benchmark Functions

### Available Functions

```python
from benchmarks import (
    # Unimodal
    Sphere, Schwefel_2_22, Schwefel_1_2, Schwefel_2_21,
    Rosenbrock, Step, Quartic,
    
    # Multimodal
    Rastrigin, Ackley, Griewank, Schwefel, Levy,
    Michalewicz, Zakharov, Alpine, HappyCat
)

# Or get all at once
from benchmarks import get_benchmark_suite
functions = get_benchmark_suite(dim=30)
```

### Function Properties

```python
from benchmarks import Sphere

func = Sphere(dim=30)
print(f"Name: {func.name}")
print(f"Dimensions: {func.dim}")
print(f"Bounds: {func.bounds[0]}")  # First dimension bounds
print(f"Global Optimum: {func.global_optimum}")
print(f"Optimal Solution: {func.optimal_solution}")

# Evaluate
solution = func.random_solution()
fitness = func(solution)
```

## Customization

### Create Your Own Objective Function

```python
import numpy as np
from algorithms import PSO

def my_objective(x):
    """Custom objective function."""
    return np.sum(x**2) + np.sum(np.cos(x))

# Define bounds
bounds = [(-10, 10)] * 5  # 5 dimensions

# Optimize
optimizer = PSO(
    objective_func=my_objective,
    bounds=bounds,
    max_iter=100
)

best_solution, best_fitness, stats = optimizer.run()
```

### Create Custom Benchmark

```python
from benchmarks.functions import BenchmarkFunction
import numpy as np

class MyFunction(BenchmarkFunction):
    def __init__(self, dim=30):
        bounds = [(-5, 5)] * dim
        super().__init__("My Function", bounds, 0.0, np.zeros(dim))
    
    def __call__(self, x):
        return np.sum((x - 1)**2)

# Use it
func = MyFunction(dim=10)
optimizer = PSO(func, func.bounds)
```

## Visualization

```python
import matplotlib.pyplot as plt

# After running optimization
stats = optimizer.get_statistics()

plt.figure(figsize=(10, 6))
plt.semilogy(stats['convergence_curve'])
plt.xlabel('Iteration')
plt.ylabel('Best Fitness (log scale)')
plt.title('Convergence Curve')
plt.grid(True, alpha=0.3)
plt.savefig('convergence.png')
```

## Tips for Better Results

1. **Population Size**: Larger = better exploration, slower runtime
   - Small problems (dim < 10): 10-20 particles/agents
   - Medium problems (dim 10-50): 30-50
   - Large problems (dim > 50): 50-100

2. **Iterations**: More = better solution, longer runtime
   - Quick test: 50-100 iterations
   - Standard: 100-500 iterations
   - Thorough: 500-1000 iterations

3. **Parameter Tuning**:
   - PSO: Lower `w` for exploitation, higher for exploration
   - SA: Slower cooling (`alpha` closer to 1) = better solutions
   - GA: Higher mutation for exploration, lower for exploitation

4. **Multiple Runs**: Always run 10-30 times and report statistics

## Troubleshooting

### Import Errors
```bash
# Make sure you're in the project directory
cd metaheuristic-optimization

# Install in editable mode
pip install -e .
```

### Slow Convergence
```python
# Try tuning parameters
optimizer = PSO(
    ...,
    w=0.4,      # Reduce inertia for faster convergence
    c1=2.0,     # Increase coefficients
    c2=2.0
)
```

### Poor Results
```python
# Increase population or iterations
optimizer = PSO(
    ...,
    n_particles=50,  # More particles
    max_iter=200     # More iterations
)
```

Happy Optimizing!
