"""
Gravity Search Algorithm (GSA) implementation.

GSA is inspired by Newton's law of gravity and mass interactions.
Heavier masses (better solutions) attract lighter masses.
"""

import numpy as np
from typing import Callable, Tuple
from .base_optimizer import BaseOptimizer


class GSA(BaseOptimizer):
    """
    Gravity Search Algorithm.
    
    Parameters:
        n_agents: Number of agents (masses)
        G0: Initial gravitational constant
        alpha: Gravitational constant reduction rate
        epsilon: Small constant to avoid division by zero
    """
    
    def __init__(
        self,
        objective_func: Callable[[np.ndarray], float],
        bounds: list,
        n_agents: int = 30,
        max_iter: int = 100,
        G0: float = 100.0,
        alpha: float = 20.0,
        epsilon: float = 1e-10,
        verbose: bool = False
    ):
        super().__init__(objective_func, bounds, max_iter, verbose)
        
        self.n_agents = n_agents
        self.G0 = G0  # Initial gravitational constant
        self.alpha = alpha  # Decay rate for G
        self.epsilon = epsilon
        
        # Agent state
        self.positions = None
        self.velocities = None
        self.fitness = None
        self.masses = None
        self.accelerations = None
        
    def _initialize(self):
        """Initialize agent positions and velocities."""
        # Random positions within bounds
        self.positions = np.random.uniform(
            self.bounds[:, 0],
            self.bounds[:, 1],
            (self.n_agents, self.dim)
        )
        
        # Zero initial velocities
        self.velocities = np.zeros((self.n_agents, self.dim))
        
        # Evaluate initial fitness
        self.fitness = np.array([
            self.evaluate(pos) for pos in self.positions
        ])
        
        # Initialize best
        best_idx = np.argmin(self.fitness)
        self.best_solution = self.positions[best_idx].copy()
        self.best_fitness = self.fitness[best_idx]
        
    def _calculate_masses(self):
        """
        Calculate gravitational and inertial masses.
        Better fitness = heavier mass
        """
        # Normalize fitness to [0, 1]
        best = np.min(self.fitness)
        worst = np.max(self.fitness)
        
        if worst - best < self.epsilon:
            # All fitness values are similar
            self.masses = np.ones(self.n_agents) / self.n_agents
        else:
            # Calculate mass based on fitness (better = heavier)
            normalized_fitness = (self.fitness - worst) / (best - worst + self.epsilon)
            mass_sum = np.sum(normalized_fitness)
            self.masses = normalized_fitness / (mass_sum + self.epsilon)
    
    def _calculate_gravitational_constant(self, iteration: int) -> float:
        """
        Calculate time-dependent gravitational constant.
        G(t) = G0 * exp(-alpha * t / max_iter)
        """
        return self.G0 * np.exp(-self.alpha * iteration / self.max_iter)
    
    def _calculate_forces(self, G: float):
        """
        Calculate gravitational forces acting on each agent.
        F_i = sum_j(rand * G * (M_i * M_j / (R_ij + epsilon)) * (x_j - x_i))
        """
        self.accelerations = np.zeros((self.n_agents, self.dim))
        
        # Use only Kbest agents (best 50% for later iterations)
        kbest = max(1, int(self.n_agents * 0.5))
        
        for i in range(self.n_agents):
            force = np.zeros(self.dim)
            
            # Get indices of kbest agents
            best_indices = np.argsort(self.fitness)[:kbest]
            
            for j in best_indices:
                if i != j:
                    # Euclidean distance
                    diff = self.positions[j] - self.positions[i]
                    r = np.linalg.norm(diff) + self.epsilon
                    
                    # Gravitational force
                    # Random component for stochasticity
                    rand = np.random.random(self.dim)
                    force += rand * G * (
                        (self.masses[j] * diff) / r
                    )
            
            # Acceleration = Force / Mass (F = ma)
            self.accelerations[i] = force / (self.masses[i] + self.epsilon)
    
    def _update_positions(self):
        """Update velocities and positions of agents."""
        # Update velocities: v(t+1) = rand * v(t) + a(t)
        rand = np.random.random((self.n_agents, self.dim))
        self.velocities = rand * self.velocities + self.accelerations
        
        # Update positions: x(t+1) = x(t) + v(t+1)
        self.positions += self.velocities
        
        # Clip to bounds
        for i in range(self.n_agents):
            self.positions[i] = self.clip_to_bounds(self.positions[i])
        
        # Evaluate new fitness
        for i in range(self.n_agents):
            self.fitness[i] = self.evaluate(self.positions[i])
            
            # Update global best
            if self.fitness[i] < self.best_fitness:
                self.best_fitness = self.fitness[i]
                self.best_solution = self.positions[i].copy()
    
    def optimize(self) -> Tuple[np.ndarray, float]:
        """
        Execute GSA optimization.
        
        Returns:
            Tuple of (best_solution, best_fitness)
        """
        self._initialize()
        
        for iteration in range(self.max_iter):
            # Calculate masses
            self._calculate_masses()
            
            # Calculate gravitational constant
            G = self._calculate_gravitational_constant(iteration)
            
            # Calculate forces and accelerations
            self._calculate_forces(G)
            
            # Update positions
            self._update_positions()
            
            # Track convergence
            self.convergence_curve.append(self.best_fitness)
            self.log_iteration(iteration)
        
        return self.best_solution, self.best_fitness
