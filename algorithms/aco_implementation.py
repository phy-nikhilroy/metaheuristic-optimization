"""
Ant Colony Optimization (ACO) for continuous optimization.

ACO is inspired by foraging behavior of ants using pheromone trails.
This is ACO_R (ACO for continuous domains) variant.
"""

import numpy as np
from typing import Callable, Tuple
from .base_optimizer import BaseOptimizer


class ACO(BaseOptimizer):
    """
    Ant Colony Optimization for continuous optimization (ACO_R).
    
    Parameters:
        n_ants: Number of ants
        archive_size: Size of solution archive
        q: Locality of search (smaller = more local)
        xi: Pheromone evaporation rate
    """
    
    def __init__(
        self,
        objective_func: Callable[[np.ndarray], float],
        bounds: list,
        n_ants: int = 20,
        max_iter: int = 100,
        archive_size: int = 10,
        q: float = 0.1,
        xi: float = 0.85,
        verbose: bool = False
    ):
        super().__init__(objective_func, bounds, max_iter, verbose)
        
        self.n_ants = n_ants
        self.archive_size = archive_size
        self.q = q  # Locality parameter
        self.xi = xi  # Pheromone evaporation rate
        
        # Solution archive: stores (solution, fitness) tuples
        self.archive = []
        
        # Weights for Gaussian kernel
        self.weights = None
        
    def _initialize(self):
        """Initialize solution archive with random solutions."""
        self.archive = []
        
        for _ in range(self.archive_size):
            solution = self.random_solution()
            fitness = self.evaluate(solution)
            self.archive.append((solution, fitness))
        
        # Sort archive by fitness (best first)
        self.archive.sort(key=lambda x: x[1])
        
        # Initialize best
        self.best_solution = self.archive[0][0].copy()
        self.best_fitness = self.archive[0][1]
        
        # Calculate weights for Gaussian kernel
        self._calculate_weights()
    
    def _calculate_weights(self):
        """
        Calculate weights for solution selection.
        Weight proportional to rank in archive.
        """
        self.weights = np.zeros(self.archive_size)
        
        for i in range(self.archive_size):
            self.weights[i] = (1.0 / (self.q * self.archive_size * np.sqrt(2 * np.pi))) * \
                             np.exp(-(i ** 2) / (2 * (self.q * self.archive_size) ** 2))
        
        # Normalize weights
        self.weights /= np.sum(self.weights)
    
    def _select_gaussian_kernel(self) -> int:
        """
        Select solution from archive based on weights.
        
        Returns:
            Index of selected solution
        """
        return np.random.choice(self.archive_size, p=self.weights)
    
    def _calculate_standard_deviation(self, dimension: int) -> float:
        """
        Calculate standard deviation for sampling in given dimension.
        
        Args:
            dimension: Dimension index
            
        Returns:
            Standard deviation
        """
        # Average distance of solutions from best in this dimension
        distances = []
        best_sol = self.archive[0][0]
        
        for sol, _ in self.archive:
            distances.append(abs(sol[dimension] - best_sol[dimension]))
        
        avg_distance = np.mean(distances)
        
        # Standard deviation = xi * average_distance
        return self.xi * avg_distance
    
    def _construct_solution(self) -> np.ndarray:
        """
        Construct solution using Gaussian kernels around archived solutions.
        
        Returns:
            New solution
        """
        solution = np.zeros(self.dim)
        
        for d in range(self.dim):
            # Select Gaussian kernel (archived solution)
            kernel_idx = self._select_gaussian_kernel()
            kernel_solution = self.archive[kernel_idx][0]
            
            # Sample from Gaussian around selected solution
            mean = kernel_solution[d]
            std = self._calculate_standard_deviation(d)
            
            # Sample and clip to bounds
            solution[d] = np.random.normal(mean, std)
            solution[d] = np.clip(
                solution[d], 
                self.bounds[d, 0], 
                self.bounds[d, 1]
            )
        
        return solution
    
    def _update_archive(self, new_solution: np.ndarray, new_fitness: float):
        """
        Update solution archive with new solution if it's good enough.
        
        Args:
            new_solution: New candidate solution
            new_fitness: Fitness of new solution
        """
        # Add to archive
        self.archive.append((new_solution, new_fitness))
        
        # Sort by fitness
        self.archive.sort(key=lambda x: x[1])
        
        # Keep only best archive_size solutions
        self.archive = self.archive[:self.archive_size]
        
        # Update global best
        if new_fitness < self.best_fitness:
            self.best_fitness = new_fitness
            self.best_solution = new_solution.copy()
    
    def optimize(self) -> Tuple[np.ndarray, float]:
        """
        Execute ACO optimization.
        
        Returns:
            Tuple of (best_solution, best_fitness)
        """
        self._initialize()
        
        for iteration in range(self.max_iter):
            # Each ant constructs a solution
            for _ in range(self.n_ants):
                # Construct solution using Gaussian sampling
                solution = self._construct_solution()
                
                # Evaluate fitness
                fitness = self.evaluate(solution)
                
                # Update archive
                self._update_archive(solution, fitness)
            
            # Recalculate weights after archive update
            self._calculate_weights()
            
            # Track convergence
            self.convergence_curve.append(self.best_fitness)
            self.log_iteration(iteration)
        
        return self.best_solution, self.best_fitness
