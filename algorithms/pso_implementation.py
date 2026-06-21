"""
Particle Swarm Optimization (PSO) implementation.

PSO is a swarm intelligence algorithm inspired by social behavior of birds.
Particles move through search space influenced by:
- Personal best position (cognitive component)
- Global best position (social component)
"""

import numpy as np
from typing import Callable, Tuple
from .base_optimizer import BaseOptimizer


class PSO(BaseOptimizer):
    """
    Particle Swarm Optimization algorithm.
    
    Parameters:
        n_particles: Number of particles in swarm
        w: Inertia weight (momentum)
        c1: Cognitive coefficient (personal best influence)
        c2: Social coefficient (global best influence)
        v_max: Maximum velocity (optional, as fraction of search space)
    """
    
    def __init__(
        self,
        objective_func: Callable[[np.ndarray], float],
        bounds: list,
        n_particles: int = 30,
        max_iter: int = 100,
        w: float = 0.7,
        c1: float = 1.5,
        c2: float = 1.5,
        v_max: float = None,
        verbose: bool = False
    ):
        super().__init__(objective_func, bounds, max_iter, verbose)
        
        self.n_particles = n_particles
        self.w = w  # Inertia weight
        self.c1 = c1  # Cognitive coefficient
        self.c2 = c2  # Social coefficient
        
        # Maximum velocity (default: 20% of search space range)
        if v_max is None:
            search_range = self.bounds[:, 1] - self.bounds[:, 0]
            self.v_max = 0.2 * search_range
        else:
            self.v_max = v_max * (self.bounds[:, 1] - self.bounds[:, 0])
        
        # Swarm state
        self.positions = None
        self.velocities = None
        self.personal_best_positions = None
        self.personal_best_fitness = None
        
    def _initialize(self):
        """Initialize particle positions and velocities."""
        # Random positions within bounds
        self.positions = np.random.uniform(
            self.bounds[:, 0],
            self.bounds[:, 1],
            (self.n_particles, self.dim)
        )
        
        # Random velocities (small initial values)
        velocity_range = (self.bounds[:, 1] - self.bounds[:, 0]) * 0.1
        self.velocities = np.random.uniform(
            -velocity_range,
            velocity_range,
            (self.n_particles, self.dim)
        )
        
        # Initialize personal bests
        self.personal_best_positions = self.positions.copy()
        self.personal_best_fitness = np.array([
            self.evaluate(pos) for pos in self.positions
        ])
        
        # Initialize global best
        best_idx = np.argmin(self.personal_best_fitness)
        self.best_solution = self.personal_best_positions[best_idx].copy()
        self.best_fitness = self.personal_best_fitness[best_idx]
        
    def _update_velocity(self, particle_idx: int) -> np.ndarray:
        """
        Update particle velocity using PSO equation.
        
        v = w*v + c1*r1*(pbest - x) + c2*r2*(gbest - x)
        """
        r1 = np.random.random(self.dim)
        r2 = np.random.random(self.dim)
        
        cognitive = self.c1 * r1 * (
            self.personal_best_positions[particle_idx] - 
            self.positions[particle_idx]
        )
        
        social = self.c2 * r2 * (
            self.best_solution - 
            self.positions[particle_idx]
        )
        
        new_velocity = (
            self.w * self.velocities[particle_idx] + 
            cognitive + 
            social
        )
        
        # Clip velocity to maximum
        return np.clip(new_velocity, -self.v_max, self.v_max)
    
    def _update_position(self, particle_idx: int):
        """Update particle position and evaluate fitness."""
        # Update velocity
        self.velocities[particle_idx] = self._update_velocity(particle_idx)
        
        # Update position
        self.positions[particle_idx] += self.velocities[particle_idx]
        
        # Clip to bounds
        self.positions[particle_idx] = self.clip_to_bounds(
            self.positions[particle_idx]
        )
        
        # Evaluate fitness
        fitness = self.evaluate(self.positions[particle_idx])
        
        # Update personal best
        if fitness < self.personal_best_fitness[particle_idx]:
            self.personal_best_fitness[particle_idx] = fitness
            self.personal_best_positions[particle_idx] = \
                self.positions[particle_idx].copy()
            
            # Update global best
            if fitness < self.best_fitness:
                self.best_fitness = fitness
                self.best_solution = self.positions[particle_idx].copy()
    
    def optimize(self) -> Tuple[np.ndarray, float]:
        """
        Execute PSO optimization.
        
        Returns:
            Tuple of (best_solution, best_fitness)
        """
        self._initialize()
        
        for iteration in range(self.max_iter):
            # Update all particles
            for i in range(self.n_particles):
                self._update_position(i)
            
            # Track convergence
            self.convergence_curve.append(self.best_fitness)
            self.log_iteration(iteration)
        
        return self.best_solution, self.best_fitness
