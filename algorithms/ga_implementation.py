"""
Genetic Algorithm (GA) implementation.

GA is inspired by natural selection and evolution.
Uses selection, crossover, and mutation operators.
"""

import numpy as np
from typing import Callable, Tuple
from .base_optimizer import BaseOptimizer


class GA(BaseOptimizer):
    """
    Genetic Algorithm for continuous optimization.
    
    Parameters:
        pop_size: Population size (must be even)
        crossover_rate: Probability of crossover
        mutation_rate: Probability of mutation per gene
        tournament_size: Number of individuals in tournament selection
        elitism_count: Number of best individuals to preserve
    """
    
    def __init__(
        self,
        objective_func: Callable[[np.ndarray], float],
        bounds: list,
        pop_size: int = 50,
        max_iter: int = 100,
        crossover_rate: float = 0.8,
        mutation_rate: float = 0.1,
        tournament_size: int = 3,
        elitism_count: int = 2,
        verbose: bool = False
    ):
        super().__init__(objective_func, bounds, max_iter, verbose)
        
        # Ensure even population size for pairing
        self.pop_size = pop_size if pop_size % 2 == 0 else pop_size + 1
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.tournament_size = tournament_size
        self.elitism_count = min(elitism_count, pop_size // 2)
        
        # Population state
        self.population = None
        self.fitness = None
        
    def _initialize(self):
        """Initialize random population."""
        self.population = np.random.uniform(
            self.bounds[:, 0],
            self.bounds[:, 1],
            (self.pop_size, self.dim)
        )
        
        # Evaluate initial fitness
        self.fitness = np.array([
            self.evaluate(ind) for ind in self.population
        ])
        
        # Initialize best
        best_idx = np.argmin(self.fitness)
        self.best_solution = self.population[best_idx].copy()
        self.best_fitness = self.fitness[best_idx]
    
    def _tournament_selection(self) -> np.ndarray:
        """
        Tournament selection: pick best from random subset.
        
        Returns:
            Selected individual
        """
        # Randomly select tournament_size individuals
        tournament_indices = np.random.choice(
            self.pop_size, 
            self.tournament_size, 
            replace=False
        )
        
        # Get their fitness values
        tournament_fitness = self.fitness[tournament_indices]
        
        # Return best individual from tournament
        winner_idx = tournament_indices[np.argmin(tournament_fitness)]
        return self.population[winner_idx].copy()
    
    def _simulated_binary_crossover(
        self, 
        parent1: np.ndarray, 
        parent2: np.ndarray,
        eta: float = 20.0
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Simulated Binary Crossover (SBX) for real-valued GA.
        
        Args:
            parent1, parent2: Parent chromosomes
            eta: Distribution index (larger = more similar to parents)
            
        Returns:
            Two offspring
        """
        offspring1 = parent1.copy()
        offspring2 = parent2.copy()
        
        if np.random.random() < self.crossover_rate:
            for i in range(self.dim):
                if np.random.random() < 0.5:
                    if abs(parent1[i] - parent2[i]) > 1e-10:
                        # Calculate beta
                        u = np.random.random()
                        if u <= 0.5:
                            beta = (2 * u) ** (1.0 / (eta + 1))
                        else:
                            beta = (1.0 / (2 * (1 - u))) ** (1.0 / (eta + 1))
                        
                        # Create offspring
                        offspring1[i] = 0.5 * ((1 + beta) * parent1[i] + 
                                               (1 - beta) * parent2[i])
                        offspring2[i] = 0.5 * ((1 - beta) * parent1[i] + 
                                               (1 + beta) * parent2[i])
        
        return offspring1, offspring2
    
    def _polynomial_mutation(
        self, 
        individual: np.ndarray,
        eta: float = 20.0
    ) -> np.ndarray:
        """
        Polynomial mutation for real-valued GA.
        
        Args:
            individual: Individual to mutate
            eta: Distribution index
            
        Returns:
            Mutated individual
        """
        mutated = individual.copy()
        
        for i in range(self.dim):
            if np.random.random() < self.mutation_rate:
                u = np.random.random()
                delta_l = (mutated[i] - self.bounds[i, 0]) / \
                         (self.bounds[i, 1] - self.bounds[i, 0])
                delta_r = (self.bounds[i, 1] - mutated[i]) / \
                         (self.bounds[i, 1] - self.bounds[i, 0])
                
                if u < 0.5:
                    xy = 1.0 - delta_l
                    val = 2.0 * u + (1.0 - 2.0 * u) * xy ** (eta + 1)
                    delta_q = val ** (1.0 / (eta + 1)) - 1.0
                else:
                    xy = 1.0 - delta_r
                    val = 2.0 * (1.0 - u) + 2.0 * (u - 0.5) * xy ** (eta + 1)
                    delta_q = 1.0 - val ** (1.0 / (eta + 1))
                
                mutated[i] = mutated[i] + delta_q * \
                            (self.bounds[i, 1] - self.bounds[i, 0])
        
        return self.clip_to_bounds(mutated)
    
    def _create_offspring(self) -> np.ndarray:
        """
        Create new offspring population through selection, crossover, mutation.
        
        Returns:
            New population
        """
        # Keep elite individuals
        elite_indices = np.argsort(self.fitness)[:self.elitism_count]
        offspring_pop = [self.population[i].copy() for i in elite_indices]
        
        # Generate rest of offspring
        while len(offspring_pop) < self.pop_size:
            # Selection
            parent1 = self._tournament_selection()
            parent2 = self._tournament_selection()
            
            # Crossover
            child1, child2 = self._simulated_binary_crossover(parent1, parent2)
            
            # Mutation
            child1 = self._polynomial_mutation(child1)
            child2 = self._polynomial_mutation(child2)
            
            offspring_pop.append(child1)
            if len(offspring_pop) < self.pop_size:
                offspring_pop.append(child2)
        
        return np.array(offspring_pop)
    
    def optimize(self) -> Tuple[np.ndarray, float]:
        """
        Execute GA optimization.
        
        Returns:
            Tuple of (best_solution, best_fitness)
        """
        self._initialize()
        
        for iteration in range(self.max_iter):
            # Create new generation
            self.population = self._create_offspring()
            
            # Evaluate fitness
            self.fitness = np.array([
                self.evaluate(ind) for ind in self.population
            ])
            
            # Update best
            best_idx = np.argmin(self.fitness)
            if self.fitness[best_idx] < self.best_fitness:
                self.best_fitness = self.fitness[best_idx]
                self.best_solution = self.population[best_idx].copy()
            
            # Track convergence
            self.convergence_curve.append(self.best_fitness)
            self.log_iteration(iteration)
        
        return self.best_solution, self.best_fitness
