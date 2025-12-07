# 🎧 Podcast Recommender with Multi-Armed Bandits

A recommendation engine for a podcast platform, developed as part of a competitive assignment in the *E-Commerce Models* course at the Technion.  
Implements a **Bayesian bandits algorithm (Thompson Sampling)** to balance exploration and exploitation under strict budget constraints.

🏆 **Achieved full score** in a competitive simulation environment.

## 🧠 Problem Overview

The platform must decide which podcast to recommend to each user, maximizing engagement while respecting a recommendation budget.  
Only partial feedback is available (i.e., whether a user listened), requiring dynamic learning of preferences.

## 🧮 Solution Highlights

- Thompson Sampling with Beta distributions  
- Budget-aware subset selection using greedy approximation  
- Real-time updates of posterior distributions per user-podcast  
- Designed for performance – meets strict runtime requirements

## 📁 Project Structure

- `src/Recommender.py` – our implementation of the recommender  
- `src/simulation.py` – simulation framework for testing  
- `src/test.py` – sample test cases  
- `report/algorithm_explanation.pdf` – PDF explanation of the logic and algorithm

## 🚀 Run Locally

```bash
git clone https://github.com/<your_username>/podcast-recommender-bandits.git
cd podcast-recommender-bandits
pip install -r requirements.txt
python src/bandit_recommender.py
```

### 🧪 Run Full Simulation

```bash
python src/simulation.py
```
