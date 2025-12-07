import numpy as np
from itertools import combinations

class Recommender:
    def __init__(self, n_weeks: int, n_users: int, prices: np.array, budget: int):
        self.n_rounds = n_weeks
        self.n_users = n_users
        self.item_prices = prices
        self.budget = budget
        self.n_items = len(prices)

        # Thompson Sampling parameters
        self.alpha = np.ones((n_users, self.n_items))  # successes + 1
        self.beta = np.ones((n_users, self.n_items))   # failures + 1
        self.t = 0
        self.t_exploit = 150
        self.user_exploit_round = np.full(self.n_users, self.t_exploit)

    @staticmethod
    def get_best_subset(theta: np.ndarray, prices: np.ndarray, budget: int):
      
      # Exhaustively search all item subsets under the budget and select the one
      # with the highest total user gain (max theta[n, a] for produced a).
      
      n_items = len(prices)
      n_users = theta.shape[0]
      best_subset = set()
      best_score = -1

      for r in range(1, n_items + 1):
          for subset in combinations(range(n_items), r):
              cost = sum(prices[a] for a in subset)
              if cost <= budget:
                  # for each user, choose the best from this subset
                  score = sum(np.max(theta[n, list(subset)]) for n in range(n_users))
                  if score > best_score:
                      best_score = score
                      best_subset = set(subset)

      return best_subset

    def recommend(self) -> np.array:
        self.t += 1

        #Choose strategy: explore or exploit
        theta = np.zeros((self.n_users, self.n_items))
        for n in range(self.n_users):
            if self.t < self.user_exploit_round[n]:
                theta[n] = np.random.beta(self.alpha[n], self.beta[n])
            else:
                theta[n] = self.alpha[n] / (self.alpha[n] + self.beta[n])

        produced_set = self.get_best_subset(theta, self.item_prices, self.budget)
        self.last_produced = produced_set

        # --- Recommend best produced item to each user ---
        recommendations = np.array([
            max(self.last_produced, key=lambda a: theta[n, a])
            for n in range(self.n_users)
        ])

        self.last_recommended = recommendations
        return recommendations


    def update(self, results: np.array):
        for n in range(self.n_users):
            a = self.last_recommended[n]
            if results[n] == 1:
                self.alpha[n, a] += 1
            else:
                self.beta[n, a] += 1
            if self.t < self.user_exploit_round[n]:
                posterior_means = self.alpha[n] / (self.alpha[n] + self.beta[n])
                top_two = np.sort(posterior_means)[-2:]  # top-2 values
                gap = top_two[1] - top_two[0] #difference between best 2 arms
                best_idx = np.argmax(posterior_means)
                a, b = self.alpha[n][best_idx], self.beta[n][best_idx]
                variance = (a * b) / (((a + b) ** 2) * (a + b + 1)) #var of the best arm (how confident are we in it)
                if gap*self.t >= 15 and variance < 0.05: #gap*round for having more trust as time advances
                    self.user_exploit_round[n] = self.t
