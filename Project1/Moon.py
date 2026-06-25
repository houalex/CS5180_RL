# Chenhao (Alex) Hou
# CS5180 Project 1
# 2026/6/24

import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict

plt.rcParams['figure.figsize'] = (10, 4.5)
plt.rcParams['axes.spines.top'] = False
plt.rcParams['axes.spines.right'] = False

ITEMS = [
    "pencil", "pen", "paper", "phone", "pillow", "plate", "puzzle",
    "apple", "ant", "axe", "arrow",
    "book", "ball", "boot", "brick",
    "cup", "card", "candle", "chair", "comb",
    "drum", "dish", "doll",
    "egg", "envelope",
    "fork", "flag", "fan",
    "glove", "guitar",
    "hat", "hammer", "horn",
    "ice", "ink",
    "jar", "jacket",
    "key", "kite",
    "lamp", "lemon", "lock",
    "map", "match", "mirror", "moon",
    "nail", "net", "note",
    "orange", "owl",
    "rope", "ring", "rock",
    "spoon", "shoe", "stamp",
    "torch", "tape",
    "umbrella",
    "watch", "whistle",
]
N_ACTIONS = len(ITEMS)
print(f"|A| = {N_ACTIONS}")

class MoonBandit:
    def __init__(self, target_letter='p', noise=0.2):
        self.target_letter = target_letter
        self.noise = noise

    def step(self, item):
        good = item.startswith(self.target_letter)
        # Flip the outcome with probability `noise`
        if np.random.random() < self.noise:
            good = not good
        return +1 if good else -1

    def is_optimal(self, item):
        return item.startswith(self.target_letter)

    @property
    def optimal_expected_reward(self):
        return 1.0 - 2.0 * self.noise   # = 0.6 for noise=0.2

env = MoonBandit()
print(f"Optimal expected reward per step: {env.optimal_expected_reward}")

class BanditAgent:
    """Abstract base. Subclasses must implement act() and may override update()."""
    def __init__(self, items):
        self.items = items
        self.n = len(items)
        self.Q = np.zeros(self.n)          # value estimates, initalized to 0
        self.N = np.zeros(self.n, dtype=int)  # visit counts, initialized to 0
        self.t = 0                          # total steps, initialized to 0

    def _idx(self, item):
        return self.items.index(item)

    def act(self):
        raise NotImplementedError

    def update(self, item, reward):
        """Incremental mean update. Used by epsilon-greedy and UCB."""
        a = self._idx(item)
        self.N[a] += 1
        self.t += 1
        self.Q[a] += (reward - self.Q[a]) / self.N[a]

class EpsilonGreedyAgent(BanditAgent):
    def __init__(self, items, epsilon=0.1):
        super().__init__(items)
        self.epsilon = epsilon

    def act(self):
        if np.random.random() < self.epsilon:
            # Explore
            return self.items[np.random.randint(self.n)]
        else:
            # Exploit: tie-break randomly among argmax actions
            best = np.flatnonzero(self.Q == self.Q.max())
            return self.items[np.random.choice(best)]

    # update() is inherited from BanditAgent
'''
# Test 1: with epsilon=0, agent should exploit after seeing a positive reward
np.random.seed(0)
agent = EpsilonGreedyAgent(['a', 'b', 'c'], epsilon=0.0)
agent.update('a', +1)
picks = [agent.act() for _ in range(20)]
assert all(p == 'a' for p in picks), f"epsilon=0 should always exploit; got {picks}"
print("✓ epsilon=0 always exploits the best-known action")

# Test 2: with epsilon=1, action selection should be roughly uniform
np.random.seed(0)
agent = EpsilonGreedyAgent(['a', 'b', 'c'], epsilon=1.0)
counts = defaultdict(int)
for _ in range(3000):
    counts[agent.act()] += 1
for k, v in counts.items():
    assert 850 < v < 1150, f"epsilon=1 should be uniform; got {dict(counts)}"
print("✓ epsilon=1 selects uniformly at random")

# Test 3: Q-values track the running average correctly
agent = EpsilonGreedyAgent(['a', 'b'], epsilon=0.0)
for r in [1.0, -1.0, 1.0]:
    agent.update('a', r)
expected = (1 - 1 + 1) / 3
assert abs(agent.Q[0] - expected) < 1e-9, f"Q tracking failed; expected {expected}, got {agent.Q[0]}"
print("✓ incremental mean update is correct")
'''

class UCBAgent(BanditAgent):
    def __init__(self, items, c=2.0):
        super().__init__(items)
        self.c = c

    def act(self):
        if self.N.min() == 0:
            least_tried = np.argmin(self.N)
            return self.items[least_tried]
        ucb = self.Q + self.c * np.sqrt(np.log(self.t) / self.N)
        best = np.flatnonzero(ucb == ucb.max())
        return self.items[np.random.choice(best)]

'''
# Test 1: UCB tries every action at least once in the first |A| steps
np.random.seed(0)
agent = UCBAgent(['a', 'b', 'c'], c=2.0)
chosen = []
for _ in range(3):
    a = agent.act()
    chosen.append(a)
    agent.update(a, 0.0)
assert set(chosen) == {'a', 'b', 'c'}, f"UCB should explore all actions first; got {chosen}"
print("Correct UCB forces every action to be tried at least once")

# Test 2: with c=0, UCB reduces to greedy after the forced-exploration phase
np.random.seed(0)
agent = UCBAgent(['a', 'b'], c=0.0)
# Manually drive forced exploration
for item, r in [('a', +1), ('b', -1)]:
    agent.update(item, r)
# Q['a'] = 1, Q['b'] = -1, so c=0 UCB should always pick 'a'
picks = [agent.act() for _ in range(10)]
assert all(p == 'a' for p in picks), f"c=0 UCB should always pick the best Q; got {picks}"
print("Correct: UCB with c=0 reduces to greedy")

# Test 3: the exploration bonus shrinks with more visits
np.random.seed(0)
agent = UCBAgent(['a', 'b'], c=2.0)
# Try 'a' many times, 'b' just once. Reward is the same (0).
agent.update('a', 0.0); agent.update('b', 0.0)
for _ in range(50):
    agent.update('a', 0.0)
# Now Q is equal but N differs hugely. UCB should pick 'b' to reduce its uncertainty.
picks = [agent.act() for _ in range(10)]
assert picks.count('b') > picks.count('a'), \
    f"UCB should favor under-explored 'b'; got {picks.count('b')} b's vs {picks.count('a')} a's"
print("Correct: UCB favors under-explored actions")
'''
 
class GradientBanditAgent(BanditAgent):
    def __init__(self, items, alpha=0.1):
        super().__init__(items)
        self.alpha = alpha
        self.H = np.zeros(self.n)    # preferences
        self.baseline = 0.0           # running mean of rewards

    def _probs(self):
        """Softmax over preferences, with numerical stabilization."""
        z = self.H - self.H.max()
        e = np.exp(z)
        return e / e.sum()

    def act(self):
        probs = self._probs()
        idx = np.random.choice(self.n, p=probs)
        return self.items[idx]

    def update(self, item, reward):
        self.t += 1
        a = self._idx(item)
        mask = np.zeros(self.n)
        mask[a] = 1.0
        self.H += self.alpha * (reward - self.baseline) * (mask - self._probs())
        self.baseline += (reward - self.baseline) / self.t

'''
# Test 1: a single positive-advantage update raises chosen H and lowers others.
# We first establish a baseline of 0 with mixed rewards, then test the third update.
np.random.seed(0)
agent = GradientBanditAgent(['a', 'b'], alpha=0.5)
agent.update('a', +1.0)   # baseline becomes 1.0; no H change since (r-b)=0
agent.update('b', -1.0)   # baseline becomes 0.0; H differentiates
H_before = agent.H.copy()
agent.update('a', +1.0)   # advantage > 0, so H[a] should rise, H[b] should fall
assert agent.H[0] > H_before[0], f"H[a] should rise; was {H_before[0]:.3f}, now {agent.H[0]:.3f}"
assert agent.H[1] < H_before[1], f"H[b] should fall; was {H_before[1]:.3f}, now {agent.H[1]:.3f}"
print("Correct: Chosen and unchosen preferences move in opposite directions")

# Test 2: under sustained reward asymmetry, the softmax dominates toward the rewarded action.
# Note: with a baseline that tracks the mean reward, constant-reward updates produce no
# gradient. We need varied rewards across actions to see preferences diverge.
np.random.seed(0)
agent = GradientBanditAgent(['a', 'b', 'c'], alpha=0.1)
for _ in range(200):
    agent.update('a', +1.0)
    agent.update('b', -1.0)
probs = agent._probs()
a_idx, b_idx = agent.items.index('a'), agent.items.index('b')
assert probs[a_idx] > probs[b_idx], f"P(a) should exceed P(b); got {probs}"
print(f"Correct: Preferences shift toward higher-reward action (P(a)={probs[a_idx]:.3f}, P(b)={probs[b_idx]:.3f})")

# Test 3: baseline tracks the running mean of rewards
np.random.seed(0)
agent = GradientBanditAgent(['a', 'b'], alpha=0.1)
for r in [+1.0, -1.0, +1.0, -1.0, +1.0]:
    agent.update('a', r)
assert abs(agent.baseline - 0.2) < 1e-9, f"Baseline should be mean = 0.2; got {agent.baseline}"
print("Correct: Baseline tracks the running mean of rewards")
'''

def run_seeds(AgentClass, agent_kwargs, n_turns=2000, n_seeds=30):
    """Run an agent for n_seeds independent trials. Returns (rewards, optimal) arrays
    of shape (n_seeds, n_turns)."""
    all_rewards = np.zeros((n_seeds, n_turns))
    all_optimal = np.zeros((n_seeds, n_turns))
    for seed in range(n_seeds):
        np.random.seed(seed)
        env = MoonBandit()
        agent = AgentClass(ITEMS, **agent_kwargs)
        for t in range(n_turns):
            item = agent.act()
            r = env.step(item)
            agent.update(item, r)
            all_rewards[seed, t] = r
            all_optimal[seed, t] = 1 if env.is_optimal(item) else 0
    return all_rewards, all_optimal

# Run all three. (~30 seconds total)
print("Running epsilon-greedy...")
eg_r,  eg_o  = run_seeds(EpsilonGreedyAgent,  {'epsilon': 0.1})
eg_r1, eg_o1 = run_seeds(EpsilonGreedyAgent,  {'epsilon': 0.01})
eg_r2, eg_o2 = run_seeds(EpsilonGreedyAgent,  {'epsilon': 0.5})
print("Running UCB...")
ucb_r, ucb_o = run_seeds(UCBAgent,            {'c': 2.0})
ucb_r1, ucb_o1 = run_seeds(UCBAgent,          {'c': 0.5})
ucb_r2, ucb_o2 = run_seeds(UCBAgent,          {'c': 1.0})
ucb_r3, ucb_o3 = run_seeds(UCBAgent,          {'c': 1.5})
ucb_r4, ucb_o4 = run_seeds(UCBAgent,          {'c': 5.0})
print("Running gradient bandit...")
gb_r,  gb_o  = run_seeds(GradientBanditAgent, {'alpha': 0.1})
gb_r1,  gb_o1  = run_seeds(GradientBanditAgent,{'alpha': 0.01})
gb_r2,  gb_o2  = run_seeds(GradientBanditAgent,{'alpha': 1.0})
print("Done.")

def plot_band(ax, data, label, color):
    cum = np.cumsum(data, axis=1)
    mean = cum.mean(axis=0)
    std  = cum.std(axis=0)
    x = np.arange(data.shape[1])
    ax.plot(x, mean, label=label, color=color, lw=2)
    ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.15)
'''
fig, ax = plt.subplots(figsize=(10, 4.5))
plot_band(ax, eg_r,  'ε-greedy (ε=0.1)',     '#003262')
plot_band(ax, ucb_r, 'UCB (c=2.0)',           '#C4820E')
plot_band(ax, gb_r,  'Gradient bandit (α=0.1)','#B85C00')
ax.axhline(0, color='black', lw=0.5)
ax.set_xlabel('Turn')
ax.set_ylabel('Cumulative reward')
ax.set_title('Bandit comparison on the Moon game (30 seeds, ±1σ band)')
ax.legend()
plt.tight_layout()
plt.show()
'''

fig, ax = plt.subplots(figsize=(10, 4.5))
plot_band(ax, eg_r,  'ε-greedy (ε=0.1)',     '#003262')
plot_band(ax, eg_r1, 'ε-greedy (ε=0.01)',    '#C4820E')
plot_band(ax, eg_r2, 'ε-greedy (ε=1.0)',     '#B85C00')
ax.axhline(0, color='black', lw=0.5)
ax.set_xlabel('Turn')
ax.set_ylabel('Cumulative reward')
ax.set_title('Bandit comparison on the Moon game (30 seeds, ±1σ band)')
ax.legend()
plt.tight_layout()
plt.show()

fig, ax = plt.subplots(figsize=(10, 4.5))
plot_band(ax, ucb_r,  'UCB (c=2.0)',         '#003262')
plot_band(ax, ucb_r1, 'UCB (c=0.5)',         '#C4820E')
plot_band(ax, ucb_r2, 'UCB (c=1.0)',         '#B85C00')
plot_band(ax, ucb_r3, 'UCB (c=1.5)',         "#035A31")
plot_band(ax, ucb_r4, 'UCB (c=5.0)',         "#540250")
ax.axhline(0, color='black', lw=0.5)
ax.set_xlabel('Turn')
ax.set_ylabel('Cumulative reward')
ax.set_title('Bandit comparison on the Moon game (30 seeds, ±1σ band)')
ax.legend()
plt.tight_layout()
plt.show()

fig, ax = plt.subplots(figsize=(10, 4.5))
plot_band(ax, gb_r,  'Gradient bandit (α=0.1)', '#003262')
plot_band(ax, gb_r1, 'Gradient bandit (α=0.01)','#C4820E')
plot_band(ax, gb_r2, 'Gradient bandit (α=1.0)', '#B85C00')
ax.axhline(0, color='black', lw=0.5)
ax.set_xlabel('Turn')
ax.set_ylabel('Cumulative reward')
ax.set_title('Bandit comparison on the Moon game (30 seeds, ±1σ band)')
ax.legend()
plt.tight_layout()
plt.show()


def plot_optimal(ax, data, label, color):
    frac = data.mean(axis=0)  # mean across seeds at each time step
    # Smooth with a 50-step rolling window for readability
    window = 50
    smooth = np.convolve(frac, np.ones(window)/window, mode='valid')
    x = np.arange(len(smooth)) + window // 2
    ax.plot(x, smooth, label=label, color=color, lw=2)
'''
plot_optimal(ax, eg_o,  'ε-greedy (ε=0.1)',     '#003262')
plot_optimal(ax, ucb_o, 'UCB (c=2.0)',           '#C4820E')
plot_optimal(ax, gb_o,  'Gradient bandit (α=0.1)','#B85C00')
ax.axhline(1.0, color='black', lw=0.5, linestyle='--')
ax.set_xlabel('Turn')
ax.set_ylabel('Fraction of optimal actions (rolling avg)')
ax.set_title('How often does each algorithm pick a p-word?')
ax.set_ylim(0, 1.05)
ax.legend(loc='lower right')
plt.tight_layout()
plt.show()
'''

fig, ax = plt.subplots(figsize=(10, 4.5))
plot_optimal(ax, eg_o,  'ε-greedy (ε=0.1)',      '#003262')
plot_optimal(ax, eg_o1,  'ε-greedy (ε=0.01)',    '#C4820E')
plot_optimal(ax, eg_o2,  'ε-greedy (ε=1.0)',     '#B85C00')
ax.axhline(1.0, color='black', lw=0.5, linestyle='--')
ax.set_xlabel('Turn')
ax.set_ylabel('Fraction of optimal actions (rolling avg)')
ax.set_title('How often does each algorithm pick a p-word?')
ax.set_ylim(0, 1.05)
ax.legend(loc='lower right')
plt.tight_layout()
plt.show()

fig, ax = plt.subplots(figsize=(10, 4.5))
plot_optimal(ax, ucb_r,  'UCB (c=2.0)',         '#003262')
plot_optimal(ax, ucb_r1, 'UCB (c=0.5)',         '#C4820E')
plot_optimal(ax, ucb_r2, 'UCB (c=1.0)',         '#B85C00')
plot_optimal(ax, ucb_r3, 'UCB (c=1.5)',         "#035A31")
plot_optimal(ax, ucb_r4, 'UCB (c=5.0)',         "#540250")
ax.axhline(1.0, color='black', lw=0.5, linestyle='--')
ax.set_xlabel('Turn')
ax.set_ylabel('Fraction of optimal actions (rolling avg)')
ax.set_title('How often does each algorithm pick a p-word?')
ax.set_ylim(0, 1.05)
ax.legend(loc='lower right')
plt.tight_layout()
plt.show()

fig, ax = plt.subplots(figsize=(10, 4.5))
plot_optimal(ax, gb_r,  'Gradient bandit (α=0.1)', '#003262')
plot_optimal(ax, gb_r1, 'Gradient bandit (α=0.01)','#C4820E')
plot_optimal(ax, gb_r2, 'Gradient bandit (α=1.0)', '#B85C00')
ax.axhline(1.0, color='black', lw=0.5, linestyle='--')
ax.set_xlabel('Turn')
ax.set_ylabel('Fraction of optimal actions (rolling avg)')
ax.set_title('How often does each algorithm pick a p-word?')
ax.set_ylim(0, 1.05)
ax.legend(loc='lower right')
plt.tight_layout()
plt.show()
