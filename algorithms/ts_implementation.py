"""
Tabu Search (TS) implementation.

TS is a memory-based metaheuristic that maintains a tabu list
of recently visited solutions to avoid cycling.
"""

import numpy as np
from typing import Callable, Tuple, List
from collections import deque
from .base_optimizer import BaseOptimizer


class TS(BaseOptimizer):
    """
    Tabu Search algorithm for continuous optimization.
    
    Parameters:
        tabu_tenure: Number of iterations a move remains tabu
        num_neighbors: Number of neighbors to generate per iteration
        neighbor_std: Standard deviation for neighbor generation
        aspiration_enabled: Allow tabu moves if they improve best solution
    """
    
    def __init__(
        self,
        objective_func: Callable[[np.ndarray], float],
        bounds: list,
        max_iter: int = 500,
        tabu_tenure: int = 10,
        num_neighbors: int = 20,
        neighbor_std: float = None,
        aspiration_enabled: bool = True,
        verbose: bool = False
    ):
        super().__init__(objective_func, bounds, max_iter, verbose)
        
        self.tabu_tenure = tabu_tenure
        self.num_neighbors = num_neighbors
        self.aspiration_enabled = aspiration_enabled
        
        # Neighbor generation parameter
        if neighbor_std is None:
            # Default: 5% of search space range
            search_range = self.bounds[:, 1] - self.bounds[:, 0]
            self.neighbor_std = 0.05 * search_range
        else:
            self.neighbor_std = neighbor_std * (self.bounds[:, 1] - self.bounds[:, 0])
        
        # Tabu list stores recently visited solution regions
        # Each entry is (solution_hash, iteration_added)
        self.tabu_list = deque(maxlen=tabu_tenure)
        
        self.current_solution = None
        self.current_fitness = None
        
    def _initialize(self):
        """Initialize with random solution."""
        self.current_solution = self.random_solution()
        self.current_fitness = self.evaluate(self.current_solution)
        
        self.best_solution = self.current_solution.copy()
        self.best_fitness = self.current_fitness
        
        self.tabu_list.clear()
    
    def _hash_solution(self, solution: np.ndarray, precision: int = 3) -> tuple:
        """
        Create hash of solution for tabu list.
        Rounds to precision decimal places to create regions.
        
        Args:
            solution: Solution vector
            precision: Number of decimal places
            
        Returns:
            Tuple representing solution region
        """
        return tuple(np.round(solution, precision))
    
    def _is_tabu(self, solution: np.ndarray) -> bool:
        """
        Check if solution is in tabu list.
        
        Args:
            solution: Solution to check
            
        Returns:
            True if tabu, False otherwise
        """
        solution_hash = self._hash_solution(solution)
        return solution_hash in [s[0] for s in self.tabu_list]
    
    def _generate_neighbors(self) -> List[np.ndarray]:
        """
        Generate neighborhood of candidate solutions.
        
        Returns:
            List of neighbor solutions
        """
        neighbors = []
        
        for _ in range(self.num_neighbors):
            # Generate neighbor using Gaussian perturbation
            neighbor = self.current_solution + np.random.normal(
                0, self.neighbor_std, self.dim
            )
            
            # Clip to bounds
            neighbor = self.clip_to_bounds(neighbor)
            neighbors.append(neighbor)
        
        return neighbors
    
    def _select_best_neighbor(
        self, 
        neighbors: List[np.ndarray],
        iteration: int
    ) -> Tuple[np.ndarray, float]:
        """
        Select best non-tabu neighbor or apply aspiration criterion.
        
        Args:
            neighbors: List of candidate neighbors
            iteration: Current iteration
            
        Returns:
            Tuple of (selected_neighbor, fitness)
        """
        best_neighbor = None
        best_neighbor_fitness = np.inf
        
        for neighbor in neighbors:
            fitness = self.evaluate(neighbor)
            
            # Check if tabu
            is_tabu = self._is_tabu(neighbor)
            
            # Aspiration criterion: accept tabu move if it's best overall
            aspiration = self.aspiration_enabled and fitness < self.best_fitness
            
            # Accept if not tabu or aspiration satisfied
            if (not is_tabu or aspiration) and fitness < best_neighbor_fitness:
                best_neighbor = neighbor
                best_neighbor_fitness = fitness
        
        # If all neighbors are tabu and no aspiration, take least tabu
        if best_neighbor is None:
            best_neighbor = neighbors[0]
            best_neighbor_fitness = self.evaluate(best_neighbor)
        
        return best_neighbor, best_neighbor_fitness
    
    def _update_tabu_list(self, solution: np.ndarray, iteration: int):
        """
        Add solution to tabu list.
        
        Args:
            solution: Solution to add
            iteration: Current iteration
        """
        solution_hash = self._hash_solution(solution)
        self.tabu_list.append((solution_hash, iteration))
    
    def optimize(self) -> Tuple[np.ndarray, float]:
        """
        Execute Tabu Search optimization.
        
        Returns:
            Tuple of (best_solution, best_fitness)
        """
        self._initialize()
        
        for iteration in range(self.max_iter):
            # Generate neighbors
            neighbors = self._generate_neighbors()
            
            # Select best admissible neighbor
            next_solution, next_fitness = self._select_best_neighbor(
                neighbors, iteration
            )
            
            # Move to selected neighbor
            self.current_solution = next_solution
            self.current_fitness = next_fitness
            
            # Update tabu list
            self._update_tabu_list(self.current_solution, iteration)
            
            # Update best solution
            if next_fitness < self.best_fitness:
                self.best_solution = next_solution.copy()
                self.best_fitness = next_fitness
            
            # Diversification: restart if stuck
            if iteration > 0 and iteration % 100 == 0:
                # If no improvement in last 100 iterations
                if self.convergence_curve[-1] == self.convergence_curve[-100]:
                    # Restart from random solution
                    self.current_solution = self.random_solution()
                    self.current_fitness = self.evaluate(self.current_solution)
                    self.tabu_list.clear()
            
            # Track convergence
            self.convergence_curve.append(self.best_fitness)
            self.log_iteration(iteration)
        
        return self.best_solution, self.best_fitness
