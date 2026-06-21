"""
Example usage of metaheuristic optimization algorithms.

This script demonstrates:
1. Basic usage of individual algorithms
2. Running on multiple benchmark functions
3. Comparing algorithm performance
4. Visualizing convergence
"""

import numpy as np
import matplotlib.pyplot as plt
from algorithms import PSO, GSA, GA, SA, TS, ACO
from benchmarks import Sphere, Rastrigin, Ackley, get_benchmark_suite


def example_1_basic_usage():
    """Example 1: Basic usage of PSO on Sphere function."""
    print("\n" + "="*60)
    print("Example 1: Basic PSO Optimization")
    print("="*60)
    
    # Define problem
    objective = Sphere(dim=30)
    
    # Create optimizer
    optimizer = PSO(
        objective_func=objective,
        bounds=objective.bounds,
        n_particles=30,
        max_iter=100,
        verbose=True
    )
    
    # Run optimization
    best_solution, best_fitness, stats = optimizer.run()
    
    # Display results
    print(f"\nResults:")
    print(f"  Best Fitness: {best_fitness:.6e}")
    print(f"  Global Optimum: {objective.global_optimum}")
    print(f"  Error: {abs(best_fitness - objective.global_optimum):.6e}")
    print(f"  Execution Time: {stats['execution_time']:.3f}s")
    print(f"  Function Evaluations: {stats['function_evaluations']}")
    
    # Plot convergence
    plt.figure(figsize=(10, 6))
    plt.semilogy(stats['convergence_curve'])
    plt.xlabel('Iteration')
    plt.ylabel('Best Fitness (log scale)')
    plt.title('PSO Convergence on Sphere Function')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('pso_convergence.png', dpi=300)
    print("\nConvergence plot saved as 'pso_convergence.png'")


def example_2_compare_algorithms():
    """Example 2: Compare multiple algorithms on same function."""
    print("\n" + "="*60)
    print("Example 2: Algorithm Comparison on Rastrigin")
    print("="*60)
    
    # Define problem
    objective = Rastrigin(dim=30)
    
    # Algorithms to compare
    algorithms = {
        'PSO': PSO(objective, objective.bounds, n_particles=30, max_iter=100),
        'GSA': GSA(objective, objective.bounds, n_agents=30, max_iter=100),
        'GA': GA(objective, objective.bounds, pop_size=30, max_iter=100),
        'SA': SA(objective, objective.bounds, max_iter=1000),
        'TS': TS(objective, objective.bounds, max_iter=500),
        'ACO': ACO(objective, objective.bounds, n_ants=30, max_iter=100),
    }
    
    # Run all algorithms
    results = {}
    convergence_curves = {}
    
    for name, optimizer in algorithms.items():
        print(f"\nRunning {name}...")
        best_sol, best_fit, stats = optimizer.run()
        results[name] = {
            'fitness': best_fit,
            'time': stats['execution_time'],
            'evaluations': stats['function_evaluations']
        }
        convergence_curves[name] = stats['convergence_curve']
    
    # Display results
    print("\n" + "-"*60)
    print(f"{'Algorithm':<10} {'Best Fitness':<15} {'Time (s)':<10} {'Evals':<10}")
    print("-"*60)
    for name, res in results.items():
        print(f"{name:<10} {res['fitness']:<15.6e} {res['time']:<10.3f} {res['evaluations']:<10}")
    print("-"*60)
    
    # Plot comparison
    plt.figure(figsize=(12, 6))
    for name, curve in convergence_curves.items():
        plt.semilogy(curve, label=name, linewidth=2)
    plt.xlabel('Iteration')
    plt.ylabel('Best Fitness (log scale)')
    plt.title('Algorithm Comparison on Rastrigin Function (30D)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('algorithm_comparison.png', dpi=300)
    print("\nComparison plot saved as 'algorithm_comparison.png'")


def example_3_multiple_functions():
    """Example 3: Test PSO on multiple benchmark functions."""
    print("\n" + "="*60)
    print("Example 3: PSO on Multiple Benchmark Functions")
    print("="*60)
    
    # Get benchmark functions
    functions = [
        Sphere(dim=30),
        Rastrigin(dim=30),
        Ackley(dim=30),
    ]
    
    results = {}
    
    for func in functions:
        print(f"\nTesting on {func.name}...")
        
        optimizer = PSO(
            objective_func=func,
            bounds=func.bounds,
            n_particles=30,
            max_iter=100,
            verbose=False
        )
        
        best_sol, best_fit, stats = optimizer.run()
        
        results[func.name] = {
            'fitness': best_fit,
            'optimum': func.global_optimum,
            'error': abs(best_fit - func.global_optimum),
            'time': stats['execution_time']
        }
        
        print(f"  Best Fitness: {best_fit:.6e}")
        print(f"  Error from optimum: {results[func.name]['error']:.6e}")
    
    # Summary
    print("\n" + "-"*60)
    print(f"{'Function':<15} {'Best Fitness':<15} {'Error':<15} {'Time (s)':<10}")
    print("-"*60)
    for name, res in results.items():
        print(f"{name:<15} {res['fitness']:<15.6e} {res['error']:<15.6e} {res['time']:<10.3f}")
    print("-"*60)


def example_4_parameter_tuning():
    """Example 4: Effect of parameter tuning on PSO."""
    print("\n" + "="*60)
    print("Example 4: PSO Parameter Tuning")
    print("="*60)
    
    objective = Ackley(dim=30)
    
    # Different inertia weights
    inertia_weights = [0.4, 0.6, 0.8, 0.9]
    results = {}
    
    for w in inertia_weights:
        print(f"\nTesting with w={w}...")
        
        optimizer = PSO(
            objective_func=objective,
            bounds=objective.bounds,
            n_particles=30,
            max_iter=100,
            w=w,
            verbose=False
        )
        
        best_sol, best_fit, stats = optimizer.run()
        results[w] = stats['convergence_curve']
        print(f"  Final fitness: {best_fit:.6e}")
    
    # Plot comparison
    plt.figure(figsize=(10, 6))
    for w, curve in results.items():
        plt.semilogy(curve, label=f'w={w}', linewidth=2)
    plt.xlabel('Iteration')
    plt.ylabel('Best Fitness (log scale)')
    plt.title('Effect of Inertia Weight on PSO Performance')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('parameter_tuning.png', dpi=300)
    print("\nParameter tuning plot saved as 'parameter_tuning.png'")


def example_5_statistical_analysis():
    """Example 5: Statistical analysis with multiple runs."""
    print("\n" + "="*60)
    print("Example 5: Statistical Analysis (30 runs)")
    print("="*60)
    
    objective = Sphere(dim=30)
    n_runs = 30
    
    print(f"\nRunning PSO {n_runs} times on {objective.name}...")
    
    fitness_values = []
    times = []
    
    for run in range(n_runs):
        optimizer = PSO(
            objective_func=objective,
            bounds=objective.bounds,
            n_particles=30,
            max_iter=100,
            verbose=False
        )
        
        best_sol, best_fit, stats = optimizer.run()
        fitness_values.append(best_fit)
        times.append(stats['execution_time'])
        
        if (run + 1) % 10 == 0:
            print(f"  Completed {run + 1}/{n_runs} runs")
    
    # Statistical analysis
    fitness_values = np.array(fitness_values)
    times = np.array(times)
    
    print("\n" + "-"*60)
    print("Statistical Results:")
    print("-"*60)
    print(f"Best Fitness:")
    print(f"  Mean:   {np.mean(fitness_values):.6e}")
    print(f"  Median: {np.median(fitness_values):.6e}")
    print(f"  Std:    {np.std(fitness_values):.6e}")
    print(f"  Min:    {np.min(fitness_values):.6e}")
    print(f"  Max:    {np.max(fitness_values):.6e}")
    print(f"\nExecution Time:")
    print(f"  Mean:   {np.mean(times):.3f}s")
    print(f"  Std:    {np.std(times):.3f}s")
    print("-"*60)
    
    # Plot distribution
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    axes[0].hist(fitness_values, bins=15, edgecolor='black', alpha=0.7)
    axes[0].axvline(np.mean(fitness_values), color='red', 
                    linestyle='--', linewidth=2, label='Mean')
    axes[0].set_xlabel('Best Fitness')
    axes[0].set_ylabel('Frequency')
    axes[0].set_title('Distribution of Best Fitness Values')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    axes[1].boxplot(fitness_values)
    axes[1].set_ylabel('Best Fitness')
    axes[1].set_title('Box Plot of Results')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('statistical_analysis.png', dpi=300)
    print("\nStatistical analysis plot saved as 'statistical_analysis.png'")


if __name__ == '__main__':
    print("\n" + "="*60)
    print("METAHEURISTIC OPTIMIZATION - EXAMPLES")
    print("="*60)
    
    # Run examples
    example_1_basic_usage()
    example_2_compare_algorithms()
    example_3_multiple_functions()
    example_4_parameter_tuning()
    example_5_statistical_analysis()
    
    print("\n" + "="*60)
    print("All examples completed successfully!")
    print("Check the generated PNG files for visualizations.")
    print("="*60 + "\n")
