import numpy as np
from typing import List, Tuple
from sklearn.cluster import KMeans

class KMeansClusterer:
    """
    Implements K-Means clustering to find initial UAV deployments based on user positions.
    Formula from paper: C_k = (1/N_k) * sum(x_i)
    """
    
    @staticmethod
    def find_clusters(user_positions: List[Tuple[float, float]], num_clusters: int, max_x: float, max_y: float) -> List[Tuple[float, float]]:
        """
        Clusters user positions and returns the centroids.
        Args:
            user_positions: List of (x, y) coordinates of users
            num_clusters: Number of UAVs available
        Returns:
            List of (x, y) coordinates for centroids
        """
        if not user_positions:
            return []
            
        if len(user_positions) <= num_clusters:
            # If fewer users than UAVs, just place UAVs at user locations, pad rest randomly
            centroids = user_positions.copy()
            while len(centroids) < num_clusters:
                centroids.append((np.random.uniform(0, max_x), np.random.uniform(0, max_y)))
            return centroids
            
        X = np.array(user_positions)
        kmeans = KMeans(n_clusters=num_clusters, n_init=10, random_state=42)
        kmeans.fit(X)
        
        # Extract centroids
        centroids = []
        for center in kmeans.cluster_centers_:
            centroids.append((float(center[0]), float(center[1])))
            
        return centroids
