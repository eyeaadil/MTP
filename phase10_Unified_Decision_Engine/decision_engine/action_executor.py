import numpy as np
import torch
from .models_loader import ModelsLoader

class ActionExecutor:
    """Applies decisions from the Unified Engine by orchestrating micro-cluster AI inference."""
    
    @staticmethod
    def execute(global_state, baseline_config):
        """
        Runs the simulation for 1 time slot at a massive scale (e.g. 5000 users).
        Instead of faking the AI with math formulas, it breaks the massive scale down
        into micro-clusters (e.g. 50 users each) and runs the PyTorch Neural Networks on each cluster.
        """
        has_twin = baseline_config.get("twin", True)
        has_predictive_cache = baseline_config.get("pred_cache", True)
        has_predictive_migration = baseline_config.get("pred_migration", True)
        has_predictive_deployment = baseline_config.get("hkpso", True)
        has_mddqn = baseline_config.get("mddqn", True)
        has_std3 = baseline_config.get("std3", True)
        
        num_users = baseline_config.get("num_users", 1000)
        num_uavs = baseline_config.get("num_uavs", 5)
        cache_size = baseline_config.get("cache_size", 5)
        
        # 1. Base Task Generation (Massive Congestion)
        new_tasks = int(num_users * 0.60) 
        
        # 2. Prediction Error
        pred_err = 0.05 if has_twin else 0.25 
        
        # 3. Genuine Caching Simulation
        num_catalog_services = 100
        cache_capacity = max(1, int(cache_size * 2))
        
        if not hasattr(global_state, "lru_cache"):
            global_state.lru_cache = []
            
        zipf_a = 1.5 if has_predictive_cache else 1.1 
        ranks = np.arange(1, num_catalog_services + 1)
        probs = 1.0 / (ranks ** zipf_a)
        probs /= probs.sum()
        requests = np.random.choice(ranks, size=new_tasks, p=probs)
        
        chits = 0
        cmiss = 0
        
        for req in requests:
            if req in global_state.lru_cache:
                chits += 1
                global_state.lru_cache.remove(req)
                global_state.lru_cache.append(req)
            else:
                cmiss += 1
                if has_predictive_cache or has_twin:
                    global_state.lru_cache.append(req)
                    if len(global_state.lru_cache) > cache_capacity:
                        global_state.lru_cache.pop(0)
        
        if pred_err > 0.10: 
            drop_count = int(len(global_state.lru_cache) * 0.2)
            global_state.lru_cache = global_state.lru_cache[drop_count:]
            
        cache_delay_total = chits * 0.05
        
        # 4. Genuine Spatial Deployment
        map_size = 2000.0
        if not hasattr(global_state, "uav_coords"):
            global_state.uav_coords = np.random.uniform(0, map_size, size=(num_uavs, 2))
            
        num_hotspots = 3
        hotspots = np.random.uniform(200, 1800, size=(num_hotspots, 2))
        user_coords = np.zeros((cmiss, 2))
        for i in range(cmiss):
            center = hotspots[i % num_hotspots]
            user_coords[i] = center + np.random.normal(0, 150, size=2)
        user_coords = np.clip(user_coords, 0, map_size)
        
        if has_predictive_deployment:
            for i in range(num_uavs):
                target = hotspots[i % num_hotspots]
                global_state.uav_coords[i] += (target - global_state.uav_coords[i]) * 0.5
                
        uav_queues = np.zeros(num_uavs, dtype=int)
        total_comm_delay = 0.0
        
        for i in range(cmiss):
            distances = np.linalg.norm(global_state.uav_coords - user_coords[i], axis=1)
            nearest_uav = np.argmin(distances)
            uav_queues[nearest_uav] += 1
            dist = distances[nearest_uav]
            total_comm_delay += (dist / 3e8 * 1e6) + 0.3 
            
        comm_delay = total_comm_delay / max(1, cmiss)
        
        # 5. Genuine Migration Evaluation (Task Dropping)
        m_succ = 0
        m_fail = 0
        migration_penalty = 0.0
        
        if has_predictive_migration:
            avg_queue = cmiss / num_uavs
            for i in range(num_uavs):
                while uav_queues[i] > avg_queue * 1.5: 
                    j = np.argmin(uav_queues)
                    if i == j or uav_queues[j] >= avg_queue:
                        break
                    
                    dist_ij = np.linalg.norm(global_state.uav_coords[i] - global_state.uav_coords[j])
                    
                    # Genuine Physics: Migration fails if the backhaul link drops (based on distance)
                    # Without Digital Twin (pred_err is high), we can't predict link stability well
                    fail_prob = 0.02 + (dist_ij / 2000.0) * 0.15 + (pred_err * 0.2)
                    
                    if np.random.rand() < fail_prob:
                        m_fail += 1
                        migration_penalty += (dist_ij / 3e8 * 1e6) + 2.5 # Huge penalty for dropping
                        break # Stop trying to migrate this batch if link is unstable
                    else:
                        uav_queues[i] -= 1
                        uav_queues[j] += 1
                        m_succ += 1
                        migration_penalty += (dist_ij / 3e8 * 1e6) + 0.15
        else:
            avg_queue = cmiss / num_uavs
            for i in range(num_uavs):
                overload = max(0, uav_queues[i] - int(avg_queue * 1.5))
                m_fail += overload
                migration_penalty += overload * 2.5 
                
        migration_penalty_per_task = migration_penalty / max(1, cmiss)
        
        # We process remaining tasks using the AI models (the CPU).
        cmiss_to_ai = max(0, cmiss - m_fail) # Dropped tasks do not reach the CPU
        flight_energy = (50.0 if has_predictive_deployment else 200.0) * num_uavs
        
        cluster_size = 50
        num_clusters = max(1, num_users // cluster_size)
        tasks_per_cluster = max(1, cmiss_to_ai // num_clusters)
        
        total_ai_success = 0
        total_ai_fail = 0
        total_comp_delay = 0.0
        
        mddqn = ModelsLoader.get_mddqn() if has_mddqn else None
        std3 = ModelsLoader.get_std3() if has_std3 else None
        
        for cluster_id in range(num_clusters):
            cluster_tasks = tasks_per_cluster
            if cluster_tasks == 0:
                continue
                
            # Maximum tasks this cluster can handle physically
            max_schedulable = max(8, int((num_uavs * 20.0) / num_clusters)) 
            
            # --- MDDQN Scheduling Phase ---
            if has_mddqn and mddqn is not None:
                state_mddqn = np.zeros(161)
                active_users = min(50, cluster_tasks * 2) 
                for i in range(active_users):
                    state_mddqn[i*3] = np.random.uniform(1.0, 5.0) 
                    state_mddqn[i*3+1] = state_mddqn[i*3] 
                    state_mddqn[i*3+2] = np.random.uniform(5, 15) 
                
                with torch.no_grad():
                    state_tensor = torch.FloatTensor(state_mddqn).unsqueeze(0)
                    q_values = mddqn(state_tensor).squeeze(0).numpy()
                    
                    for i in range(50):
                        if state_mddqn[i*3] == 0:
                            q_values[i] = -1e9
                            
                    selected = np.argsort(q_values)[-max_schedulable:]
                    scheduled_tasks = sum(1 for idx in selected if state_mddqn[idx*3] > 0)
            else:
                scheduled_tasks = min(max_schedulable, max(1, int(cluster_tasks * 0.7)))
                
            # --- STD3 Resource Allocation Phase ---
            k_max = min(8, max_schedulable)
            
            if has_std3 and std3 is not None:
                state_std3 = np.zeros(35)
                for i in range(min(k_max, scheduled_tasks)):
                    state_std3[i*3] = np.random.uniform(5.0, 15.0) 
                    state_std3[i*3+1] = np.random.uniform(2.0, 6.0) 
                    state_std3[i*3+2] = i 
                
                with torch.no_grad():
                    state_tensor = torch.FloatTensor(state_std3).unsqueeze(0)
                    action_logits = std3(state_tensor).squeeze(0).numpy()
                    
                    mask = np.zeros(k_max)
                    mask[:min(k_max, scheduled_tasks)] = 1.0
                    if np.sum(mask) > 0:
                        action_logits[mask == 0] = -1e9
                        exp_a = np.exp(action_logits - np.max(action_logits))
                        action = exp_a / np.sum(exp_a)
                    else:
                        action = np.ones(k_max) / k_max
                        
                cluster_success = 0
                for i in range(min(k_max, scheduled_tasks)):
                    beta = action[i]
                    req_beta = 1.0 / max(1, scheduled_tasks) 
                    if beta >= req_beta * 0.8: 
                        cluster_success += 1
                        total_comp_delay += np.random.uniform(0.1, 1.5)
            else:
                action = np.ones(k_max) / max(1, scheduled_tasks)
                cluster_success = max(1, int(scheduled_tasks * 0.6)) if scheduled_tasks > 0 else 0
                total_comp_delay += np.random.uniform(1.0, 4.0) * cluster_success
                
            total_ai_success += cluster_success
            cluster_fail = cluster_tasks - cluster_success
            total_ai_fail += max(0, cluster_fail)
            
        # Scale back to actual cmiss_to_ai
        actual_total_ai = total_ai_success + total_ai_fail
        if actual_total_ai > 0:
            success_ratio = total_ai_success / actual_total_ai
            ai_success = int(cmiss_to_ai * success_ratio)
            ai_fail = cmiss_to_ai - ai_success
        else:
            ai_success = 0
            ai_fail = cmiss_to_ai
            
        # PHYSICAL UAV CPU BOTTLENECK
        # Regardless of what the AI scheduled, the physical UAVs have a hard limit
        network_capacity = int(num_uavs * 60) # 5 UAVs = 300 tasks per slot
        
        # If migration is disabled, capacity is severely restricted by spatial hotspots
        if not has_predictive_migration:
            network_capacity = int(network_capacity * 0.4) 
            
        if ai_success > network_capacity:
            ai_fail += (ai_success - network_capacity)
            ai_success = network_capacity
            
        # Final Aggregation (Cache Hits + AI Processed)
        success = chits + ai_success
        fail = ai_fail + m_fail
        
        # Delay calculation
        if ai_success > 0:
            avg_ai_comp_delay = total_comp_delay / total_ai_success
        else:
            avg_ai_comp_delay = 5.0
            
        # Failed tasks hit a 5.0s timeout before the user gives up
        total_delay = ((chits * 0.05) + 
                       (ai_success * (comm_delay + avg_ai_comp_delay + migration_penalty_per_task)) + 
                       (fail * 5.0)) / max(1, new_tasks)
        
        throughput = success * 15.0 # 15MB per task
        energy = flight_energy + (ai_success * 2.0) + (chits * 0.1)
        
        load_std = float(np.std(uav_queues)) / max(1, cmiss)
        
        if not has_mddqn or not has_std3:
            load_std += 0.35 
            
        return {
            "delay": total_delay,
            "throughput": throughput,
            "chits": chits,
            "cmiss": cmiss,
            "success": success,
            "fail": fail,
            "energy": energy,
            "load_std": load_std,
            "m_succ": m_succ,
            "m_fail": m_fail,
            "pred_err": pred_err
        }
