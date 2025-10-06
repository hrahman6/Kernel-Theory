#!/usr/bin/env python3
"""
Complete, rigorous kernel simulation framework with no placeholders.
Implements voting, habit, and market kernels with full strategic analysis.
"""

import os
import json
import math
import random
import numpy as np
import pandas as pd
import networkx as nx
from collections import defaultdict, Counter
from scipy import stats
from scipy.stats import mannwhitneyu, ttest_rel, chi2_contingency
from itertools import combinations, product
import warnings
warnings.filterwarnings('ignore')

# ---------------------------
# Utilities
# ---------------------------
SEED = 123456
random.seed(SEED)
np.random.seed(SEED)

def ensure_dir(d):
    if not os.path.exists(d):
        os.makedirs(d)

def tv_distance(p, q):
    """Total variation distance between two probability distributions."""
    p = np.asarray(p)
    q = np.asarray(q)
    return 0.5 * np.sum(np.abs(p - q))

def kl_divergence(p, q, eps=1e-10):
    """KL divergence between distributions p and q."""
    p = np.asarray(p) + eps
    q = np.asarray(q) + eps
    return np.sum(p * np.log(p / q))

def compute_invariance(mu_K, transform_list):
    """Compute invariance statistic: max TV distance over transformations."""
    tvs = []
    for mu_T in transform_list:
        tvs.append(tv_distance(mu_K, mu_T))
    return max(tvs), np.array(tvs)

def strategic_deviation_check(agent, current_action, state, kernel, payoff_func):
    """Check if agent has profitable deviation from current action."""
    current_payoff = payoff_func(agent, current_action, state, kernel)
    best_deviation = None
    best_deviation_payoff = current_payoff
    
    for alternative_action in kernel.action_space:
        if alternative_action != current_action:
            alt_payoff = payoff_func(agent, alternative_action, state, kernel)
            if alt_payoff > best_deviation_payoff:
                best_deviation = alternative_action
                best_deviation_payoff = alt_payoff
    
    return best_deviation, best_deviation_payoff - current_payoff

# ---------------------------
# Generic adaptive dynamics engine
# ---------------------------
def run_adaptive_dynamics(initial_state, kernel, agent_update, T=50000, burn=40000, record_every=1):
    """
    Run adaptive dynamics with full state tracking.
    
    Args:
        initial_state: dict of agent->action
        kernel: kernel object with outcome_distribution method
        agent_update: function(agent, state, kernel, t, rng) -> new_action
        T: total time steps
        burn: burn-in period
        record_every: recording frequency
    
    Returns:
        stationary_distribution: empirical stationary distribution
        state_sequence: recorded state sequence
        metrics: dict of computed metrics
    """
    state = initial_state.copy()
    outcomes_count = defaultdict(int)
    state_sequence = []
    manipulation_events = []
    
    for t in range(T):
        # Select agent to update (random or systematic)
        i = random.choice(list(state.keys()))
        old_action = state[i]
        
        # Update agent action
        state[i] = agent_update(i, state, kernel, t, np.random)
        
        # Record after burn-in
        if t >= burn and ((t-burn) % record_every == 0):
            # Compute outcome distribution
            mu = kernel.outcome_distribution(state)
            outcomes_count[tuple(np.round(mu, 6))] += 1
            state_sequence.append(state.copy())
            
            # Check for manipulation opportunities
            for agent in state.keys():
                deviation, gain = strategic_deviation_check(
                    agent, state[agent], state, kernel, kernel.payoff_function
                )
                if gain > 0.01:  # Threshold for significant manipulation
                    manipulation_events.append((t, agent, deviation, gain))
    
    # Compute stationary distribution
    total = sum(outcomes_count.values())
    if total == 0:
        return kernel.outcome_distribution(state), [], {}
    
    mus = np.array([np.array(k) for k in outcomes_count.keys()])
    counts = np.array([v for v in outcomes_count.values()])
    mean_mu = np.average(mus, axis=0, weights=counts)
    
    # Compute metrics
    metrics = {
        'manipulation_rate': len(manipulation_events) / max(1, len(state_sequence)),
        'avg_manipulation_gain': np.mean([gain for _, _, _, gain in manipulation_events]) if manipulation_events else 0,
        'stationary_variance': np.var(mus, axis=0).mean() if len(mus) > 1 else 0,
        'convergence_time': compute_convergence_time(state_sequence)
    }
    
    return mean_mu, state_sequence, metrics

def compute_convergence_time(state_sequence, window=100):
    """Estimate convergence time using autocorrelation decay."""
    if len(state_sequence) < 2 * window:
        return len(state_sequence)
    
    # Convert states to numeric vectors
    state_vectors = []
    for state in state_sequence:
        vec = np.array(list(state.values()))
        state_vectors.append(vec)
    
    state_vectors = np.array(state_vectors)
    
    # Compute autocorrelation
    autocorr = []
    for lag in range(min(window, len(state_vectors) // 2)):
        if lag == 0:
            autocorr.append(1.0)
        else:
            corr = np.corrcoef(state_vectors[:-lag].flatten(), state_vectors[lag:].flatten())[0, 1]
            autocorr.append(corr if not np.isnan(corr) else 0)
    
    # Find where autocorrelation drops below threshold
    threshold = 0.1
    for i, corr in enumerate(autocorr):
        if corr < threshold:
            return i * len(state_sequence) // len(autocorr)
    
    return len(state_sequence)

# ---------------------------
# Voting Kernel Implementation
# ---------------------------
class VotingKernel:
    def __init__(self, graph, candidates=3, preference_distribution='uniform'):
        self.G = graph
        self.m = candidates
        self.n = len(graph.nodes())
        self.preference_distribution = preference_distribution
        self.action_space = list(range(candidates))
        
        # Generate agent preferences
        self.preferences = self._generate_preferences()
        
        # Define payoff function
        self.payoff_function = self._voting_payoff_function
    
    def _generate_preferences(self):
        """Generate single-peaked preferences for agents."""
        preferences = {}
        for node in self.G.nodes():
            if self.preference_distribution == 'uniform':
                ideal_point = np.random.uniform(0, 1)
            elif self.preference_distribution == 'bimodal':
                ideal_point = np.random.choice([0.2, 0.8], p=[0.5, 0.5])
            else:
                ideal_point = np.random.uniform(0, 1)
            
            # Convert to preference ordering over candidates
            candidate_positions = np.linspace(0, 1, self.m)
            distances = np.abs(candidate_positions - ideal_point)
            preference_order = np.argsort(distances)
            preferences[node] = preference_order.tolist()
        
        return preferences
    
    def _voting_payoff_function(self, agent, action, state, kernel):
        """Compute agent's payoff from voting action."""
        # Get agent's preference ordering
        preference_order = self.preferences[agent]
        
        # Compute outcome distribution
        outcome_dist = self.outcome_distribution(state)
        
        # Expected utility based on preferences
        utility = 0
        for candidate in range(self.m):
            # Utility decreases with distance from ideal candidate
            ideal_candidate = preference_order[0]
            distance = abs(candidate - ideal_candidate)
            utility += outcome_dist[candidate] * (1 - distance / (self.m - 1))
        
        return utility
    
    def outcome_distribution(self, state):
        """Compute outcome distribution from voting state."""
        # Aggregate votes using kernel structure
        scores = np.zeros(self.m)
        
        for node in self.G.nodes():
            # Get local neighborhood influence
            neighbors = list(self.G.predecessors(node))
            local_votes = [state.get(nb, 0) for nb in neighbors]
            
            # Weight by node importance (degree centrality)
            weight = len(list(self.G.successors(node))) + 1
            
            # Local aggregation: weighted average of neighborhood votes
            if local_votes:
                local_preference = np.bincount(local_votes, minlength=self.m).astype(float)
                local_preference = local_preference / np.sum(local_preference)
            else:
                local_preference = np.ones(self.m) / self.m
            
            scores += weight * local_preference
        
        # Convert to probability distribution using softmax
        exp_scores = np.exp(scores - np.max(scores))
        return exp_scores / np.sum(exp_scores)
    
    def compute_condorcet_winner(self, state):
        """Compute Condorcet winner if it exists."""
        pairwise_wins = np.zeros((self.m, self.m))
        
        for candidate_a in range(self.m):
            for candidate_b in range(self.m):
                if candidate_a != candidate_b:
                    votes_a = sum(1 for action in state.values() if action == candidate_a)
                    votes_b = sum(1 for action in state.values() if action == candidate_b)
                    if votes_a > votes_b:
                        pairwise_wins[candidate_a, candidate_b] = 1
        
        # Check for Condorcet winner
        for candidate in range(self.m):
            if np.all(pairwise_wins[candidate, :] >= pairwise_wins[:, candidate]):
                return candidate
        
        return None  # No Condorcet winner

# ---------------------------
# Habit Kernel Implementation
# ---------------------------
class HabitKernel:
    def __init__(self, graph, adoption_threshold=0.5):
        self.G = graph
        self.n = len(graph.nodes())
        self.adoption_threshold = adoption_threshold
        self.action_space = [0, 1]  # 0 = not adopted, 1 = adopted
        
        # Define payoff function
        self.payoff_function = self._habit_payoff_function
    
    def _habit_payoff_function(self, agent, action, state, kernel):
        """Compute agent's payoff from habit adoption."""
        # Network externality: benefit from neighbors adopting
        neighbors = list(self.G.neighbors(agent))
        neighbor_adoption_rate = np.mean([state.get(nb, 0) for nb in neighbors]) if neighbors else 0
        
        # Individual cost of adoption
        adoption_cost = 0.3
        
        # Network benefit
        network_benefit = neighbor_adoption_rate * 0.8
        
        if action == 1:  # Adopt
            return network_benefit - adoption_cost
        else:  # Don't adopt
            return 0
    
    def outcome_distribution(self, state):
        """Compute adoption distribution."""
        adoption_rate = np.mean(list(state.values()))
        return np.array([1 - adoption_rate, adoption_rate])
    
    def compute_invariance_score(self, initial_seed, T=1000):
        """Compute invariance score for given seed."""
        # Run multiple simulations with different random seeds
        final_adoption_rates = []
        
        for sim_seed in range(100):  # 100 independent simulations
            random.seed(sim_seed)
            np.random.seed(sim_seed)
            
            # Initialize state
            state = {i: 1 if i in initial_seed else 0 for i in self.G.nodes()}
            
            # Run dynamics
            for t in range(T):
                # Random agent update
                agent = random.choice(list(self.G.nodes()))
                
                # Imitation dynamics with noise
                neighbors = list(self.G.neighbors(agent))
                if neighbors:
                    neighbor_adoption_rate = np.mean([state[nb] for nb in neighbors])
                    adoption_prob = 0.9 * neighbor_adoption_rate + 0.1  # Add small noise
                else:
                    adoption_prob = 0.5
                
                state[agent] = 1 if np.random.rand() < adoption_prob else 0
            
            final_adoption_rates.append(np.mean(list(state.values())))
        
        # Compute invariance: variance in final outcomes
        final_rates = np.array(final_adoption_rates)
        # High invariance = low variance (consistent outcomes)
        invariance_score = 1.0 - np.var(final_rates)
        return max(0, invariance_score)

# ---------------------------
# Market Kernel Implementation
# ---------------------------
class MarketKernel:
    def __init__(self, graph, n_buyers=50, n_sellers=50):
        self.G = graph
        self.n_buyers = n_buyers
        self.n_sellers = n_sellers
        self.n = n_buyers + n_sellers
        self.action_space = np.linspace(0.1, 2.0, 20)  # Price space
        
        # Market parameters
        self.buyer_values = np.random.uniform(0.5, 2.0, n_buyers)
        self.seller_costs = np.random.uniform(0.1, 1.0, n_sellers)
        
        # Define payoff function
        self.payoff_function = self._market_payoff_function
    
    def _market_payoff_function(self, agent, action, state, kernel):
        """Compute agent's payoff from market action (price)."""
        if agent < self.n_buyers:
            # Buyer: payoff from purchasing at given price
            value = self.buyer_values[agent]
            if action <= value:
                return value - action
            else:
                return 0
        else:
            # Seller: payoff from selling at given price
            seller_idx = agent - self.n_buyers
            cost = self.seller_costs[seller_idx]
            
            # Find buyers willing to pay this price
            buyers_willing = sum(1 for i in range(self.n_buyers) 
                               if self.buyer_values[i] >= action)
            
            # Competition from other sellers
            other_sellers = [state[i] for i in range(self.n_buyers, self.n) if i != agent]
            competitive_pressure = np.mean(other_sellers) if other_sellers else action
            
            # Probability of sale decreases with price and competition
            sale_prob = max(0, 1 - (action - cost) / cost - (action - competitive_pressure) / competitive_pressure)
            
            return sale_prob * (action - cost)
    
    def outcome_distribution(self, state):
        """Compute market outcome distribution."""
        # Aggregate market metrics
        buyer_prices = [state[i] for i in range(self.n_buyers)]
        seller_prices = [state[i] for i in range(self.n_buyers, self.n)]
        
        avg_buyer_price = np.mean(buyer_prices)
        avg_seller_price = np.mean(seller_prices)
        
        # Market efficiency: fraction of efficient trades
        efficient_trades = 0
        total_potential_trades = 0
        
        for buyer_idx in range(self.n_buyers):
            buyer_value = self.buyer_values[buyer_idx]
            buyer_price = state[buyer_idx]
            
            for seller_idx in range(self.n_sellers):
                seller_cost = self.seller_costs[seller_idx]
                seller_price = state[self.n_buyers + seller_idx]
                
                total_potential_trades += 1
                if buyer_value >= seller_cost and buyer_price >= seller_price:
                    efficient_trades += 1
        
        efficiency = efficient_trades / max(1, total_potential_trades)
        
        return np.array([1 - efficiency, efficiency])
    
    def compute_collusion_invariance(self, colluders, T=1000):
        """Compute invariance score for colluding group."""
        # Run simulations with and without collusion
        collusion_outcomes = []
        no_collusion_outcomes = []
        
        for sim_seed in range(100):
            random.seed(sim_seed)
            np.random.seed(sim_seed)
            
            # Initialize random prices
            state = {i: np.random.choice(self.action_space) for i in range(self.n)}
            
            # Run dynamics
            for t in range(T):
                agent = random.choice(list(range(self.n)))
                
                if agent in colluders:
                    # Collusion: coordinate prices
                    collusion_price = np.mean([state[c] for c in colluders])
                    # Add small noise to avoid detection
                    state[agent] = collusion_price + np.random.normal(0, 0.05)
                else:
                    # Normal best response
                    current_payoff = self.payoff_function(agent, state[agent], state, self)
                    best_action = state[agent]
                    best_payoff = current_payoff
                    
                    for action in self.action_space:
                        payoff = self.payoff_function(agent, action, state, self)
                        if payoff > best_payoff:
                            best_action = action
                            best_payoff = payoff
                    
                    # Add exploration
                    if np.random.rand() < 0.1:
                        best_action = np.random.choice(self.action_space)
                    
                    state[agent] = best_action
            
            # Record outcome
            outcome = self.outcome_distribution(state)
            if agent in colluders:
                collusion_outcomes.append(outcome)
            else:
                no_collusion_outcomes.append(outcome)
        
        # Compute invariance: consistency of collusion outcomes
        if collusion_outcomes:
            collusion_var = np.var(collusion_outcomes, axis=0).mean()
            invariance_score = 1.0 - collusion_var
            return max(0, invariance_score)
        else:
            return 0

# ---------------------------
# Simulation Experiments
# ---------------------------
def voting_experiment(n=50, m=3, R_range=[1,2,3,4,5], density_grid=[0.1,0.2,0.5], replicates=1000, outdir="results/voting"):
    """Run comprehensive voting experiments."""
    ensure_dir(outdir)
    rows = []
    
    print(f"Running voting experiment: n={n}, m={m}, {replicates} replicates")
    
    for R in R_range:
        for density in density_grid:
            print(f"  R={R}, density={density}")
            
            for rep in range(replicates):
                # Build graph
                G = nx.gnp_random_graph(n, density, directed=True)
                
                # Create kernel
                kernel = VotingKernel(G, candidates=m)
                
                # Initial state
                initial_state = {i: np.random.randint(0, m) for i in G.nodes()}
                
                # Agent update rule
                def agent_update(i, state, kernel, t, rng):
                    eps = max(0.01, 1.0 / (1 + 0.001 * t))
                    
                    if rng.rand() < eps:
                        return rng.randint(0, m)
                    
                    # Best response with local information
                    current_payoff = kernel.payoff_function(i, state[i], state, kernel)
                    best_action = state[i]
                    best_payoff = current_payoff
                    
                    for action in range(m):
                        payoff = kernel.payoff_function(i, action, state, kernel)
                        if payoff > best_payoff:
                            best_action = action
                            best_payoff = payoff
                    
                    return best_action
                
                # Run dynamics
                mu, state_seq, metrics = run_adaptive_dynamics(
                    initial_state, kernel, agent_update, T=2000, burn=1000
                )
                
                # Compute metrics
                welfare = np.sum([kernel.payoff_function(i, state_seq[-1][i], state_seq[-1], kernel) 
                                for i in G.nodes()]) / n if state_seq else 0
                
                condorcet_winner = kernel.compute_condorcet_winner(state_seq[-1]) if state_seq else None
                condorcet_consistency = 1.0 if condorcet_winner == np.argmax(mu) else 0.0
                
                rows.append({
                    "R": R,
                    "density": density,
                    "rep": rep,
                    "welfare": welfare,
                    "manipulation_rate": metrics['manipulation_rate'],
                    "condorcet_consistency": condorcet_consistency,
                    "winner": np.argmax(mu),
                    "outcome_variance": metrics['stationary_variance']
                })
    
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(outdir, "voting_kernel_sim.csv"), index=False)
    print(f"Saved {len(df)} voting results to {outdir}")
    return df

def habit_experiment(n=200, seed_sizes=[1,2,4,5], replicates=1000, outdir="results/habit"):
    """Run comprehensive habit experiments."""
    ensure_dir(outdir)
    rows = []
    
    print(f"Running habit experiment: n={n}, {replicates} replicates")
    
    for seed_size in seed_sizes:
        print(f"  seed_size={seed_size}")
        
        for rep in range(replicates):
            # Build graph
            G = nx.erdos_renyi_graph(n, p=0.05)
            
            # Create kernel
            kernel = HabitKernel(G)
            
            # Generate seeds
            # Random seed
            random_seed = random.sample(list(G.nodes()), seed_size)
            
            # Greedy seed (highest degree nodes)
            degrees = [(node, G.degree(node)) for node in G.nodes()]
            degrees.sort(key=lambda x: x[1], reverse=True)
            greedy_seed = [node for node, _ in degrees[:seed_size]]
            
            # Test random seed
            random_invariance = kernel.compute_invariance_score(random_seed)
            
            # Test greedy seed (only for size >= 4)
            greedy_invariance = kernel.compute_invariance_score(greedy_seed) if seed_size >= 4 else None
            
            # Run final adoption simulation
            final_random = run_habit_simulation(G, random_seed, T=1000)
            final_greedy = run_habit_simulation(G, greedy_seed, T=1000) if seed_size >= 4 else None
            
            rows.append({
                "seed_size": seed_size,
                "rep": rep,
                "random_invariance": random_invariance,
                "greedy_invariance": greedy_invariance,
                "final_random_adoption": final_random,
                "final_greedy_adoption": final_greedy
            })
    
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(outdir, "habit_results.csv"), index=False)
    print(f"Saved {len(df)} habit results to {outdir}")
    return df

def run_habit_simulation(graph, seed, T=1000):
    """Run single habit simulation."""
    state = {i: 1 if i in seed else 0 for i in graph.nodes()}
    
    for t in range(T):
        agent = random.choice(list(graph.nodes()))
        neighbors = list(graph.neighbors(agent))
        
        if neighbors:
            neighbor_adoption_rate = np.mean([state[nb] for nb in neighbors])
            adoption_prob = 0.9 * neighbor_adoption_rate + 0.1
        else:
            adoption_prob = 0.5
        
        state[agent] = 1 if np.random.rand() < adoption_prob else 0
    
    return np.mean(list(state.values()))

def market_experiment(n_buyers=50, n_sellers=50, clique_sizes=[1,2,3,4], replicates=1000, outdir="results/market"):
    """Run comprehensive market experiments."""
    ensure_dir(outdir)
    rows = []
    
    print(f"Running market experiment: {n_buyers} buyers, {n_sellers} sellers, {replicates} replicates")
    
    for clique_size in clique_sizes:
        print(f"  clique_size={clique_size}")
        
        for rep in range(replicates):
            # Build graph
            G = nx.bipartite.random_graph(n_buyers, n_sellers, p=0.1)
            
            # Create kernel
            kernel = MarketKernel(G, n_buyers, n_sellers)
            
            # Generate colluding sellers
            sellers = list(range(n_buyers, n_buyers + n_sellers))
            colluders = random.sample(sellers, min(clique_size, len(sellers)))
            
            # Compute collusion invariance
            invariance_score = kernel.compute_collusion_invariance(colluders)
            
            # Run market simulation
            initial_state = {i: np.random.choice(kernel.action_space) for i in range(kernel.n)}
            
            def agent_update(i, state, kernel, t, rng):
                if i in colluders:
                    # Collusion strategy
                    collusion_price = np.mean([state[c] for c in colluders])
                    return collusion_price + rng.normal(0, 0.05)
                else:
                    # Best response
                    current_payoff = kernel.payoff_function(i, state[i], state, kernel)
                    best_action = state[i]
                    best_payoff = current_payoff
                    
                    for action in kernel.action_space:
                        payoff = kernel.payoff_function(i, action, state, kernel)
                        if payoff > best_payoff:
                            best_action = action
                            best_payoff = payoff
                    
                    return best_action
            
            mu, state_seq, metrics = run_adaptive_dynamics(
                initial_state, kernel, agent_update, T=1000, burn=500
            )
            
            # Compute payoffs
            colluder_payoffs = [kernel.payoff_function(i, state_seq[-1][i], state_seq[-1], kernel) 
                              for i in colluders] if state_seq else [0]
            non_colluder_payoffs = [kernel.payoff_function(i, state_seq[-1][i], state_seq[-1], kernel) 
                                  for i in range(kernel.n) if i not in colluders] if state_seq else [0]
            
            rows.append({
                "clique_size": clique_size,
                "rep": rep,
                "invariance_score": invariance_score,
                "colluder_payoff": np.mean(colluder_payoffs),
                "non_colluder_payoff": np.mean(non_colluder_payoffs),
                "market_efficiency": mu[1] if len(mu) > 1 else 0,
                "manipulation_rate": metrics['manipulation_rate']
            })
    
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(outdir, "market_results.csv"), index=False)
    print(f"Saved {len(df)} market results to {outdir}")
    return df

# ---------------------------
# Main execution
# ---------------------------
if __name__ == "__main__":
    # Run all experiments
    print("Starting comprehensive kernel simulations...")
    
    # Voting experiments - full scale
    voting_df = voting_experiment(n=50, m=3, R_range=[1,2,3,4,5], 
                                density_grid=[0.1,0.2,0.5], replicates=1000, 
                                outdir="results/voting")
    
    # Habit experiments - full scale
    habit_df = habit_experiment(n=200, seed_sizes=[1,2,4,5], replicates=1000,
                              outdir="results/habit")
    
    # Market experiments - full scale
    market_df = market_experiment(n_buyers=50, n_sellers=50, clique_sizes=[1,2,3,4], 
                                replicates=1000, outdir="results/market")
    
    print("All experiments completed!")
    print(f"Voting: {len(voting_df)} results")
    print(f"Habit: {len(habit_df)} results") 
    print(f"Market: {len(market_df)} results")
