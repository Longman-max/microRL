import math
import random

random.seed(42)

# --- 1. Autograd Engine ---
class Value:
    __slots__ = ('data', 'grad', '_children', '_local_grads')

    def __init__(self, data, children=(), local_grads=()):
        self.data = data
        self.grad = 0.0
        self._children = children
        self._local_grads = local_grads

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        return Value(self.data + other.data, (self, other), (1, 1))

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        return Value(self.data * other.data, (self, other), (other.data, self.data))

    def log(self): return Value(math.log(self.data), (self,), (1/self.data,))
    def exp(self): return Value(math.exp(self.data), (self,), (math.exp(self.data),))
    def relu(self): return Value(max(0, self.data), (self,), (float(self.data > 0),))
    def __neg__(self): return self * -1
    def __radd__(self, other): return self + other
    def __sub__(self, other): return self + (-other)
    def __rsub__(self, other): return other + (-self)
    def __rmul__(self, other): return self * other

    def backward(self):
        topo = []
        visited = set()
        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._children:
                    build_topo(child)
                topo.append(v)
        build_topo(self)
        self.grad = 1.0
        for v in reversed(topo):
            for child, local_grad in zip(v._children, v._local_grads):
                child.grad += local_grad * v.grad

# --- 2. Minimal Environment ---
class SimpleEnv:
    def reset(self):
        self.state = 0
        return [Value(self.state)]
        
    def step(self, action):
        # action is 0 (left) or 1 (right)
        self.state += 1 if action == 1 else -1
        reward = 1.0 if self.state == 5 else -0.1
        done = self.state == 5 or self.state < -5 
        return [Value(self.state)], reward, done

# --- 3. Policy Network (MLP) ---
def init_weights(nin, nout):
    return [[Value(random.uniform(-1, 1)) for _ in range(nin)] for _ in range(nout)]

w1 = init_weights(1, 4) 
w2 = init_weights(4, 2) 
params = [p for row in w1 for p in row] + [p for row in w2 for p in row]

def policy_forward(state):
    h = [sum(wi * xi for wi, xi in zip(row, state)).relu() for row in w1]
    logits = [sum(wi * hi for wi, hi in zip(row, h)) for row in w2]
    max_val = max(v.data for v in logits)
    exps = [(v - max_val).exp() for v in logits]
    total = sum(exps, start=Value(0.0)) # Ensure total is treated as a Value
    probs = [e * (1/total.data) for e in exps] # Manual division to keep graph intact
    return probs

# --- 4. REINFORCE Training Loop ---
env = SimpleEnv()
learning_rate = 0.05 # Increased slightly for faster convergence in this simple env
gamma = 0.99 

for episode in range(500):
    state = env.reset()
    log_probs = []
    rewards = []
    
    step_count = 0
    max_steps = 50 # Prevents infinite loops/recursion crashes
    
    while True:
        probs = policy_forward(state)
        action = 1 if random.random() < probs[1].data else 0
        
        # Add epsilon to prevent log(0) crashes
        log_probs.append((probs[action] + 1e-8).log())
        
        state, reward, done = env.step(action)
        rewards.append(reward)
        
        step_count += 1
        if done or step_count >= max_steps:
            break
            
    # Calculate discounted returns
    returns = []
    G = 0
    for r in reversed(rewards):
        G = r + gamma * G
        returns.insert(0, G)
        
    # Compute Policy Gradient Loss
    losses = [-log_prob * G for log_prob, G in zip(log_probs, returns)]
    total_loss = sum(losses, start=Value(0.0))
    
    # Backpropagation & Weight Update
    total_loss.backward()
    
    for p in params:
        p.data -= learning_rate * p.grad
        p.grad = 0.0 
        
    if (episode + 1) % 50 == 0 or episode == 0:
        print(f"Episode {episode+1:3d} | Steps: {step_count:2d} | Total Reward: {sum(rewards):5.2f} | Loss: {total_loss.data:7.4f}")