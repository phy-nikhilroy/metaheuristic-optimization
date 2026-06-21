"""
Base abstract class for all optimization algorithms.
Provides common interface and utility methods.
"""

from abc import ABC, abstractmethod
import numpy as np
from typing import Callable, Tuple, Optional, Dict, Any
import time


class BaseOptimizer(ABC):
    """
    Abstract base class for all metaheuristic optimization algorithms.
    
    Attributes:
        objective_func: Function to minimize
        bounds: Search space boundaries [(min, max), ...]
        dim: Problem dimensionality
        max_iter: Maximum iterations
        verbose: Print progress flag
    """
    
    def __init__(
        self,
        objective_func: Callable[[np.ndarray], float],
        bounds: list,
        max_iter: int = 100,
        verbose: bool = False
    ):
        """
        Initialize base optimizer.
        
        Args:
            objective_func: Objective function to minimize
            bounds: List of tuples [(min, max)] for each dimension
            max_iter: Maximum number of iterations
            verbose: Whether to print progress
        """
        self.objective_func = objective_func
        self.bounds = np.array(bounds)
        self.dim = len(bounds)
        self.max_iter = max_iter
        self.verbose = verbose
        
        # Convergence tracking
        self.best_solution = None
        self.best_fitness = np.inf
        self.convergence_curve = []
        self.execution_time = 0
        
        # Statistics
        self.function_evaluations = 0
        
    @abstractmethod
    def optimize(self) -> Tuple[np.ndarray, float]:
        """
        Main optimization method to be implemented by subclasses.
        
        Returns:
            Tuple of (best_solution, best_fitness)
        """
        pass
    
    @abstractmethod
    def _initialize(self):
        """Initialize algorithm-specific parameters and population."""
        pass
    
    def evaluate(self, solution: np.ndarray) -> float:
        """
        Evaluate objective function and track evaluations.
        
        Args:
            solution: Candidate solution
            
        Returns:
            Fitness value
        """
        self.function_evaluations += 1
        return self.objective_func(solution)
    
    def clip_to_bounds(self, solution: np.ndarray) -> np.ndarray:
        """
        Clip solution to search space boundaries.
        
        Args:
            solution: Candidate solution
            
        Returns:
            Clipped solution
        """
        return np.clip(solution, self.bounds[:, 0], self.bounds[:, 1])
    
    def random_solution(self) -> np.ndarray:
        """
        Generate random solution within bounds.
        
        Returns:
            Random solution
        """
        return np.random.uniform(self.bounds[:, 0], self.bounds[:, 1])
    
    def update_best(self, solution: np.ndarray, fitness: float):
        """
        Update best solution if improvement found.
        
        Args:
            solution: Candidate solution
            fitness: Fitness value
        """
        if fitness < self.best_fitness:
            self.best_fitness = fitness
            self.best_solution = solution.copy()
    
    def log_iteration(self, iteration: int):
        """Log iteration progress."""
        if self.verbose and iteration % 10 == 0:
            print(f"Iteration {iteration}/{self.max_iter} | "
                  f"Best Fitness: {self.best_fitness:.6e} | "
                  f"Evaluations: {self.function_evaluations}")
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        Get optimization statistics.
        
        Returns:
            Dictionary with statistics
        """
        return {
            'best_solution': self.best_solution,
            'best_fitness': self.best_fitness,
            'convergence_curve': np.array(self.convergence_curve),
            'execution_time': self.execution_time,
            'function_evaluations': self.function_evaluations,
            'iterations': len(self.convergence_curve)
        }
    
    def run(self) -> Tuple[np.ndarray, float, Dict[str, Any]]:
        """
        Execute optimization and return full results.
        
        Returns:
            Tuple of (best_solution, best_fitness, statistics)
        """
        start_time = time.time()
        best_sol, best_fit = self.optimize()
        self.execution_time = time.time() - start_time
        
        return best_sol, best_fit, self.get_statistics()
