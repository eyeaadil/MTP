"""
Monte Carlo Engine
==================
Generates perturbations around the Informer's predicted future state
to simulate network uncertainty using Multivariate Gaussian Sampling
to preserve physical correlations between features.
"""

import numpy as np
import scipy.stats as stats
from typing import Dict, List, Optional


class MonteCarloEngine:
    """Generates correlated random samples around predicted multi-step values."""
    
    def __init__(self, cov_matrix: Optional[Dict] = None, cov_features: Optional[List[str]] = None, seed: int = 42, temperature: float = 1.5, df: int = 4):
        self.rng = np.random.default_rng(seed)
        
        self.cov_matrix = cov_matrix or {}
        self.cov_features = cov_features or []
        self.temperature = temperature
        self.df = df
        
        # Determine fallback variance if matrix is not available
        self.fallback_std = 0.15 * self.temperature
        
        # Try to build a numpy covariance matrix
        self.has_valid_cov = False
        if self.cov_matrix and len(self.cov_features) > 1:
            try:
                self.cov_np = np.zeros((len(self.cov_features), len(self.cov_features)))
                for i, f1 in enumerate(self.cov_features):
                    for j, f2 in enumerate(self.cov_features):
                        self.cov_np[i, j] = self.cov_matrix[f1][f2]
                
                # Ensure positive semi-definite (add small ridge)
                self.cov_np += np.eye(len(self.cov_features)) * 1e-5
                self.has_valid_cov = True
                
                # Extract Correlation Matrix for Copula
                std_dev = np.sqrt(np.diag(self.cov_np))
                self.corr_np = self.cov_np / np.outer(std_dev, std_dev)
                # Ensure numerical stability
                np.fill_diagonal(self.corr_np, 1.0)
                self.corr_np = (self.corr_np + self.corr_np.T) / 2.0
            except KeyError:
                self.has_valid_cov = False

    def sample(self, predicted_state: Dict, num_samples: int = 100) -> List[Dict]:
        """
        Generate `num_samples` correlated Monte Carlo perturbations across the 12-step horizon.
        predicted_state maps feature -> list of values [step1, step2, ... step12]
        """
        samples = []
        
        # Determine horizon length
        h_len = 1
        for k, v in predicted_state.items():
            if isinstance(v, list) and len(v) > 0:
                h_len = len(v)
                break
                
        # Generate samples
        for _ in range(num_samples):
            sample = {}
            # Copy non-numeric or non-list values directly
            for key, value in predicted_state.items():
                if not isinstance(value, list):
                    sample[key] = value
                else:
                    sample[key] = []
                    
            # For each time step in the horizon, do a multivariate sample
            for step in range(h_len):
                if self.has_valid_cov:
                    # Construct mean vector for this step
                    mean_vec = np.zeros(len(self.cov_features))
                    for i, f in enumerate(self.cov_features):
                        if f in predicted_state and len(predicted_state[f]) > step:
                            mean_vec[i] = predicted_state[f][step]
                            
                    # Student-t Copula Sampling
                    # Uncertainty increases further into the future
                    horizon_scale = 1.0 + (0.05 * step)
                    total_scale = self.temperature * horizon_scale
                    
                    # 1. Generate Multivariate Normal Z ~ N(0, Corr)
                    Z = self.rng.multivariate_normal(np.zeros(len(self.cov_features)), self.corr_np)
                    
                    # 2. Generate Chi-Square S
                    S = self.rng.chisquare(self.df)
                    
                    # 3. Transform to Student-t T
                    T = Z * np.sqrt(self.df / S)
                    
                    # 4. Transform to Uniform U using t CDF
                    U = stats.t.cdf(T, df=self.df)
                    
                    # 5. Transform to Marginals using Inverse CDF (PPF)
                    # We use standard deviation from the original covariance scaled by total_scale
                    marginal_std = np.sqrt(np.diag(self.cov_np)) * total_scale
                    sampled_vec = stats.t.ppf(U, df=self.df, loc=mean_vec, scale=marginal_std)
                    
                    # Store back in sample
                    for i, f in enumerate(self.cov_features):
                        val = sampled_vec[i]
                        # Physical constraints
                        if "cpu" in f or "bandwidth" in f or "success" in f:
                            val = np.clip(val, 0.0, 1.0)
                        else:
                            val = max(0.0, val)
                        sample[f].append(val)
                
                # For features not in the covariance matrix (or if cov fails)
                for key, value in predicted_state.items():
                    if isinstance(value, list) and (not self.has_valid_cov or key not in self.cov_features):
                        if step < len(value):
                            mean_val = value[step]
                            horizon_scale = 1.0 + (0.05 * step)
                            std = self.fallback_std * horizon_scale * max(mean_val, 0.1)
                            
                            # Fallback Student-t marginal
                            U_ind = self.rng.uniform()
                            val = stats.t.ppf(U_ind, df=self.df, loc=mean_val, scale=std)
                            
                            if "cpu" in key or "bandwidth" in key or "success" in key:
                                val = np.clip(val, 0.0, 1.0)
                            else:
                                val = max(0.0, val)
                            sample[key].append(val)
                            
            samples.append(sample)
            
        return samples
