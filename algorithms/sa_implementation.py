"""
Simulated Annealing (SA) implementation.

SA is inspired by the annealing process in metallurgy.
Accepts worse solutions with probability based on temperature.
"""

import numpy as np
from typing import Callable, Tuple
from .base_optimizer import BaseOptimizer


class SA(BaseOptimizer):
    """
    Simulated Annealing algorithm.
    
    Parameters:
        initial_temp: Starting temperature
        final_temp: Ending temperature (stopping criterion)
        alpha: Temperature cooling rate (geometric cooling)
        neighbor_std: Standard deviation for neighbor generation
    """
    
    def __init__(
        self,
        objective_func: Callable[[np.ndarray], float],
        bounds: list,
        max_iter: int = 1000,
        initial_temp: float = 100.0,
        final_temp: float = 0.01,
        alpha: float = 0.95,
        neighbor_std: float = None,
        verbose: bool = False
    ):
        super().__init__(objective_func, bounds, max_iter, verbose)
        
        self.initial_temp = initial_temp
        self.final_temp = final_temp
        self.alpha = alpha  # Cooling rate
        
        # Neighbor generation parameter
        if neighbor_std is None:
            # Default: 10% of search space range
            search_range = self.bounds[:, 1] - self.bounds[:, 0]
            self.neighbor_std = 0.1 * search_range
        else:
            self.neighbor_std = neighbor_std * (self.bounds[:, 1] - self.bounds[:, 0])
        
        self.current_solution = None
        self.current_fitness = None
        self.temperature = None
        
    def _initialize(self):
        """Initialize with random solution."""
        self.current_solution = self.random_solution()
        self.current_fitness = self.evaluate(self.current_solution)
        
        self.best_solution = self.current_solution.copy()
        self.best_fitness = self.current_fitness
        
        self.temperature = self.initial_temp
    
    def _generate_neighbor(self) -> np.ndarray:
        """
        Generate neighbor solution using Gaussian perturbation.
        
        Returns:
            Neighbor solution
        """
        # Add Gaussian noise
        neighbor = self.current_solution + np.random.normal(
            0, self.neighbor_std, self.dim
        )
        
        # Clip to bounds
        return self.clip_to_bounds(neighbor)
    
    def _acceptance_probability(self, delta_energy: float) -> float:
        """
        Calculate probability of accepting worse solution.
        P = exp(-delta_E / T)
        
        Args:
            delta_energy: Change in energy (fitness)
            
        Returns:
            Acceptance probability
        """
        if delta_energy < 0:
            # Always accept better solutions
            return 1.0
        else:
            # Accept worse solution with probability
            return np.exp(-delta_energy / self.temperature)
    
    def _cool_temperature(self):
        """
        Cool temperature using geometric cooling schedule.
        T(t+1) = alpha * T(t)
        """
        self.temperature *= self.alpha
    
    def optimize(self) -> Tuple[np.ndarray, float]:
        """
        Execute SA optimization.
        
        Returns:
            Tuple of (best_solution, best_fitness)
        """
        self._initialize()
        
        iteration = 0
        while iteration < self.max_iter and self.temperature > self.final_temp:
            # Generate neighbor
            neighbor = self._generate_neighbor()
            neighbor_fitness = self.evaluate(neighbor)
            
            # Calculate energy change
            delta_energy = neighbor_fitness - self.current_fitness
            
            # Decide whether to accept neighbor
            if np.random.random() < self._acceptance_probability(delta_energy):
                self.current_solution = neighbor
                self.current_fitness = neighbor_fitness
                
                # Update best if improved
                if neighbor_fitness < self.best_fitness:
                    self.best_solution = neighbor.copy()
                    self.best_fitness = neighbor_fitness
            
            # Cool down
            self._cool_temperature()
            
            # Track convergence
            self.convergence_curve.append(self.best_fitness)
            self.log_iteration(iteration)
            
            iteration += 1
        
        return self.best_solution, self.best_fitness
