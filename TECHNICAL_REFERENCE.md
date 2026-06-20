# Technical Reference: Physics & Reward Calculations

## Contents
1. Physics Simulation Details
2. Reward Function Specification
3. Neural Network Architecture
4. GAE & Advantage Estimation
5. Action Execution Pipeline

---

## 1. Physics Simulation Details

### 1.1 Coordinate System

```
Canvas: 10×10 units (ARENA=10)
    y
    |     +10
    |------+------
    |      |
    |      |  Canvas
    |      |
---+------0------+--- x
    |      |   (0,0)
    |      |
    |      |
    |------+------
    |    -10
   -10           +10

Boundary: ±9.85 units (ARENA - BEAD_R)
Bead radius: 0.15 units
```

### 1.2 Physics Parameters

```python
# Acceleration & Speed
ACCEL = 8.0              # Force magnitude per action
MAX_SPEED = 6.0          # Speed cap (units/timestep)

# Damping & Friction
FRICTION = 12.0          # Velocity decay coefficient
TURN_DAMP = 0.3         # Direction change smoothing
BOUNCE = 0.2            # Wall elasticity (speed multiplier)

# Timestep
DT = 0.016              # Physics update interval (~60 FPS)
```

### 1.3 Physics Update Loop

#### Input: Action (0-4)

```
Action  → Acceleration (ax, ay)
0 (UP)     → (0, 1)
1 (DOWN)   → (0, -1)
2 (RIGHT)  → (1, 0)
3 (LEFT)   → (-1, 0)
4 (NONE)   → (0, 0)
```

#### Step 1: Direction Change Detection

```python
if prev_velocity_magnitude > 0:
    prev_dir = atan2(vel_y, vel_x)
    action_dir = atan2(ay, ax)
    angle_diff = abs(prev_dir - action_dir)
    
    if angle_diff > 0.1:  # Direction change detected
        vel_x *= TURN_DAMP        # Multiply by 0.3
        vel_y *= TURN_DAMP
```

**Why?** Prevents unrealistic instant direction changes. Smooth transitions.

#### Step 2: Update Velocity

```python
vel_x += ax * ACCEL * DT    # vel_x += ax * 8.0 * 0.016
vel_y += ay * ACCEL * DT
```

**Physics:** v(t+dt) = v(t) + a*dt

#### Step 3: Apply Friction

```python
if ax == 0:  # No input in X direction
    vel_x -= vel_x * FRICTION * DT
    # vel_x *= (1 - FRICTION * DT)
    # vel_x *= (1 - 12.0 * 0.016) ≈ vel_x * 0.808

if ay == 0:  # No input in Y direction
    vel_y -= vel_y * FRICTION * DT
```

**Effect:** Velocity decays to 0.808× per timestep when no input
- Half-life: ~5 timesteps (80ms) to reach ~50% speed

#### Step 4: Velocity Capping

```python
speed = sqrt(vel_x² + vel_y²)
if speed > MAX_SPEED:
    scale = MAX_SPEED / speed
    vel_x *= scale
    vel_y *= scale
```

**Why?** Prevents unlimited velocity accumulation

#### Step 5: Position Update

```python
pos_x += vel_x * DT
pos_y += vel_y * DT
```

#### Step 6: Boundary Collision Handling

```python
# X-axis boundaries
if pos_x > BOUNDARY:          # pos_x > 9.85
    pos_x = BOUNDARY
    vel_x = -abs(vel_x) * BOUNCE  # Bounce back, reduced speed
elif pos_x < -BOUNDARY:
    pos_x = -BOUNDARY
    vel_x = abs(vel_x) * BOUNCE

# Y-axis boundaries (similar)
if pos_y > BOUNDARY:
    pos_y = BOUNDARY
    vel_y = -abs(vel_y) * BOUNCE
elif pos_y < -BOUNDARY:
    pos_y = -BOUNDARY
    vel_y = abs(vel_y) * BOUNCE
```

### 1.4 Physics Example

```
Initial state:
  pos = (0, 0), vel = (0, 0)

Action 2 (RIGHT) for 5 timesteps:
  
  t=0: ax=1, ay=0
       vel_x = 0 + 1*8*0.016 = 0.128
       pos_x = 0 + 0.128*0.016 ≈ 0.002
  
  t=1: No friction (still accelerating)
       vel_x = 0.128 + 1*8*0.016 = 0.256
       pos_x ≈ 0.008
  
  t=2: vel_x = 0.384, pos_x ≈ 0.018
  t=3: vel_x = 0.512, pos_x ≈ 0.032
  t=4: vel_x = 0.640, pos_x ≈ 0.051

Action 4 (NONE) for 3 timesteps (friction applies):

  t=5: ax=0, ay=0
       Friction: vel_x *= (1 - 12*0.016) = vel_x * 0.808
       vel_x = 0.640 * 0.808 = 0.517
       pos_x ≈ 0.060
  
  t=6: vel_x = 0.517 * 0.808 = 0.418
       pos_x ≈ 0.067
  
  t=7: vel_x = 0.418 * 0.808 = 0.338
       pos_x ≈ 0.072

Result: Bead glides smoothly, decelerating when input stops
```

---

## 2. Reward Function Specification

### 2.1 Reward Components

#### Component 1: Distance Reduction Reward

```python
def distance_reduction_reward(prev_distance, curr_distance):
    delta_dist = max(0, prev_distance - curr_distance)
    return 1.5 * delta_dist

# Example:
#   prev_dist = 3.0
#   curr_dist = 2.7
#   reward = 1.5 * (3.0 - 2.7) = 1.5 * 0.3 = 0.45
```

**Purpose:** Primary learning signal. Encourages moving toward target path.
**Magnitude:** Can vary from 0 to ~1.5 × max_distance

#### Component 2: On-Curve Bonus

```python
if curr_distance < 0.5:
    reward += 2.5
else:
    reward -= 8.0  # Component 3: Off-curve penalty
```

**On-curve (distance < 0.5):**
- Bonus: +2.5
- Encourages precise path following
- Distance threshold: 0.5 units

**Off-curve (distance ≥ 0.5):**
- Penalty: -8.0
- Strongly discourages deviation
- Magnitude: 3.2× on-curve bonus (asymmetric)

#### Component 4: No-Change Penalty

```python
if action == 4:  # NO_CHANGE action
    reward -= 0.2
```

**Purpose:** Avoid stalling/idle behavior
**Magnitude:** Small (-0.2) to allow occasional idle steps

#### Component 5: New Path Discovery Bonus

```python
closest_point_index = find_closest_path_point()
if closest_point_index not in covered_points:
    covered_points.add(closest_point_index)
    reward += 1.2
```

**Purpose:** Encourage exploration of full path
**Trigger:** First time reaching within 0.5 units of a point
**Bonus:** +1.2 per new point (one-time only)

#### Component 6: Boundary Penalty

```python
if not on_canvas:  # Leaves ±9.85 range
    reward -= 100.0
```

**Purpose:** Critical constraint - prevent leaving canvas
**Magnitude:** Severe (-100.0) to outweigh all other rewards
**Trigger:** Position leaves [-9.85, 9.85] range (x or y)

#### Component 7: Backtrack Penalty

```python
# Implicit in on-curve penalty
# Revisiting covered points triggers -8.0 penalty
# (but already covered, so no new +1.2)
```

**Purpose:** Discourage inefficient revisiting
**Implementation:** Covered points don't give bonus again,
                    but still trigger off-curve penalty if strays

#### Component 8: Completion Bonus

```python
if episode_truncated:  # Step limit reached
    coverage = len(covered_points) / total_points
    if coverage >= 0.80:
        reward += 200.0
```

**Purpose:** Episode-level success reward
**Trigger:** End of episode with ≥80% path coverage
**Magnitude:** Very high (+200.0) to incentivize full coverage

#### Component 9: Incomplete Penalty

```python
if episode_truncated:  # Step limit reached
    coverage = len(covered_points) / total_points
    if coverage < 0.80:
        reward -= 50.0
```

**Purpose:** Penalize incomplete episodes
**Trigger:** End of episode with <80% path coverage
**Magnitude:** High (-50.0) but less than completion bonus

### 2.2 Total Reward Calculation

```python
def calculate_total_reward():
    reward = 0.0
    
    # 1. Distance reduction (main signal)
    reward += 1.5 * max(0, prev_dist - curr_dist)
    
    # 2-3. On-curve bonus or off-curve penalty
    if curr_dist < 0.5:
        reward += 2.5      # On-curve bonus
    else:
        reward -= 8.0      # Off-curve penalty
    
    # 4. No-change penalty
    if action == 4:
        reward -= 0.2
    
    # 5. New path discovery
    if is_new_point(current_pos):
        reward += 1.2
    
    # 6. Boundary penalty
    if not on_canvas:
        reward -= 100.0
    
    # 8-9. Episode completion
    if episode_end:
        coverage = len(covered_points) / total_points
        if coverage >= 0.80:
            reward += 200.0   # Completion bonus
        else:
            reward -= 50.0    # Incomplete penalty
    
    return reward
```

### 2.3 Reward Statistics

```
Optimal episode example:
  - Episodes starts at distance 4.0
  - Distance reduction rewards: ~1.5 × cumulative_distance_reduced
  - On-curve bonus: 2.5 × steps_on_curve
  - New points: 1.2 × (num_points_to_visit - 1)
  - Completion bonus: +200.0
  - Total: ~250-300 for successful episode

Random episode example:
  - Gets stuck off-curve: -8.0/step × many steps
  - Boundaries hit: -100.0
  - Incomplete penalty: -50.0
  - Total: -200 to -500 (negative)

Expected with training:
  - Well-trained agent: 80-100+ per episode
  - Partially trained: 0-30 per episode
  - Random/untrained: -100 to 0 per episode
```

---

## 3. Neural Network Architecture

### 3.1 Policy Network (Actor)

```
Layers:
  Input(6) ──[W1(6×256), b1(256)]──→ ReLU ──[W2(256×256), b2(256)]──→ ReLU
    ──[W3(256×5), b3(5)]──→ Softmax ──→ Action Probabilities(5)

Forward Pass (PyPseudocode):
  z1 = x @ W1 + b1              # [batch, 256]
  h1 = max(0, z1)               # ReLU activation
  z2 = h1 @ W2 + b2             # [batch, 256]
  h2 = max(0, z2)               # ReLU activation
  z3 = h2 @ W3 + b3             # [batch, 5]
  probs = softmax(z3)           # Sum to 1.0
```

### 3.2 Value Network (Critic)

```
Layers:
  Input(6) ──[W1(6×256), b1(256)]──→ ReLU ──[W2(256×256), b2(256)]──→ ReLU
    ──[W3(256×1), b3(1)]──→ Linear ──→ Value Estimate(scalar)

Forward Pass:
  z1 = x @ W1 + b1              # [batch, 256]
  h1 = max(0, z1)               # ReLU activation
  z2 = h1 @ W2 + b2             # [batch, 256]
  h2 = max(0, z2)               # ReLU activation
  value = h2 @ W3 + b3          # [batch, 1] → scalar
```

### 3.3 Weight Initialization

```python
# Both networks initialized identically:
W1: N(0, 0.01) shape (6, 256)      # Small random normal
W2: N(0, 0.01) shape (256, 256)
W3: N(0, 0.01) shape (256/1, 5/1)

b1: zeros() shape (256,)            # Zero bias
b2: zeros() shape (256,)
b3: zeros() shape (5/1,)
```

### 3.4 Activation Functions

```python
def relu(x):
    return max(0, x)

def softmax(x):
    exp_x = exp(x - max(x))          # Numerical stability
    return exp_x / sum(exp_x)

# Derivatives for backprop:
def relu_derivative(x):
    return 1.0 if x > 0 else 0.0
```

---

## 4. GAE & Advantage Estimation

### 4.1 Temporal Difference Error

```python
# At each timestep t:
delta_t = r_t + γ * V(s_{t+1}) - V(s_t)

# Example:
# r_t = 10.0           (reward at step t)
# V(s_{t+1}) = 45.0   (predicted value of next state)
# V(s_t) = 40.0       (predicted value of current state)
# γ = 0.99

# delta_t = 10.0 + 0.99 * 45.0 - 40.0
#         = 10.0 + 44.55 - 40.0
#         = 14.55
```

### 4.2 GAE Computation

```python
def compute_gae(rewards, values, dones, gamma=0.99, lambda=0.95):
    n = len(rewards)
    advantages = [0] * n
    gae = 0
    
    # Backward pass through trajectory
    for t in reversed(range(n)):
        if t == n - 1:
            next_non_terminal = 1.0 - dones[t]  # 0 if done, 1 if not
            next_value = 0.0                     # Terminal state value
        else:
            next_non_terminal = 1.0 - dones[t]
            next_value = values[t + 1]
        
        # TD error
        delta = rewards[t] + gamma * next_value * next_non_terminal - values[t]
        
        # Exponential moving average
        gae = delta + gamma * lambda * next_non_terminal * gae
        
        advantages[t] = gae
    
    return advantages
```

### 4.3 Example GAE Calculation

```
Trajectory (length 5):
  rewards = [1.0,  2.0,  1.5,  0.5, -1.0]
  values  = [10.0, 15.0, 12.0, 8.0,  5.0]
  dones   = [False, False, False, False, True]

Backward pass (t = 4 to 0):

t=4: next_non_terminal = 0 (done=True)
     next_value = 0
     delta = -1.0 + 0.99*0*0 - 5.0 = -6.0
     gae = -6.0 + 0.99*0.95*0*(-6.0) = -6.0
     advantages[4] = -6.0

t=3: next_non_terminal = 1 (done=False)
     next_value = 5.0
     delta = 0.5 + 0.99*5.0*1 - 8.0 = -1.55
     gae = -1.55 + 0.99*0.95*1*(-6.0)
       = -1.55 - 5.67 = -7.22
     advantages[3] = -7.22

t=2: next_non_terminal = 1
     next_value = 8.0
     delta = 1.5 + 0.99*8.0 - 12.0 = -1.08
     gae = -1.08 + 0.99*0.95*1*(-7.22)
       = -1.08 - 6.82 = -7.90
     advantages[2] = -7.90

t=1: next_non_terminal = 1
     next_value = 12.0
     delta = 2.0 + 0.99*12.0 - 15.0 = 1.88
     gae = 1.88 + 0.99*0.95*1*(-7.90)
       = 1.88 - 7.48 = -5.60
     advantages[1] = -5.60

t=0: next_non_terminal = 1
     next_value = 15.0
     delta = 1.0 + 0.99*15.0 - 10.0 = 4.85
     gae = 4.85 + 0.99*0.95*1*(-5.60)
       = 4.85 - 5.30 = -0.45
     advantages[0] = -0.45

advantages = [-0.45, -5.60, -7.90, -7.22, -6.0]

Normalization:
  mean = (-0.45 - 5.60 - 7.90 - 7.22 - 6.0) / 5 = -5.43
  std = sqrt(variance) ≈ 2.78
  
  advantages_normalized = (advantages - mean) / (std + 1e-8)
  ≈ [1.95, 0.30, -0.90, -0.65, -0.26]

returns = advantages_normalized + values
        ≈ [11.95, 15.30, 11.10, 7.35, 4.74]
```

### 4.4 Parameter Impact

**γ (gamma) = discount factor:**
- Higher γ: Long-term rewards weighted more
- Lower γ: Short-term rewards weighted more
- Typical: 0.99 (strong long-term credit)

**λ (lambda) = GAE weighting:**
- λ = 0: Minimal variance, high bias (pure bootstrap)
- λ = 1: High variance, no bias (pure MC return)
- λ = 0.95: Good balance (recommended)

---

## 5. Action Execution Pipeline

### Complete Step Sequence

```
1. Get Observation (6D)
   ├─ target_x, target_y
   ├─ pos_x, pos_y
   ├─ distance_to_path
   └─ on_curve_flag

2. Policy Inference
   ├─ Forward pass through policy network
   ├─ Get action probabilities [p0, p1, p2, p3, p4]
   └─ Sample or argmax to get action (0-4)

3. Execute Action
   ├─ Convert action to acceleration (ax, ay)
   ├─ Apply physics simulation (DT=0.016)
   │  ├─ Direction change detection
   │  ├─ Velocity update
   │  ├─ Friction application
   │  ├─ Speed capping
   │  ├─ Position update
   │  └─ Boundary collision
   └─ Get new position

4. Calculate Reward (9 components)
   ├─ Distance reduction: +1.5 × Δdist
   ├─ On-curve bonus/penalty: ±2.5/-8.0
   ├─ No-change penalty: -0.2
   ├─ New path discovery: +1.2
   ├─ Boundary penalty: -100.0
   ├─ Backtrack penalty: -9.0 (implicit)
   ├─ Completion bonus: +200.0 (end-of-episode)
   └─ Incomplete penalty: -50.0 (end-of-episode)

5. Get Next Observation

6. Check Episode Termination
   ├─ Terminated if: Left canvas
   ├─ Truncated if: Reached MAX_STEPS (1500)
   └─ Continue if: Neither condition met

7. Update State
   ├─ Store in trajectory
   └─ Track for GAE computation
```

### Training Step Sequence

```
For each episode:
  1. Reset environment
  2. Collect trajectory (states, actions, rewards, values, dones)
  3. Compute GAE advantages and returns
  4. For each sample in trajectory:
     a. Forward pass through networks
     b. Compute policy gradient: ∇log π(a|s) × A
     c. Compute value loss: (V(s) - G)²
     d. Update weights with SGD + Momentum
  5. Store metrics (reward, coverage)

Training metrics:
  - Average reward per epoch
  - Average coverage per epoch
  - Best reward achieved
  - Best coverage achieved
```

---

## Summary Table

### Key Parameters

| Parameter | Value | Range | Impact |
|-----------|-------|-------|--------|
| ACCEL | 8.0 | 1-15 | Higher = faster response |
| MAX_SPEED | 6.0 | 2-10 | Higher = more range |
| FRICTION | 12.0 | 5-20 | Higher = faster decel |
| Learning Rate | 1e-3 | 5e-5 to 5e-3 | Lower = more stable |
| Gamma | 0.99 | 0.95-0.99 | Lower = myopic |
| Lambda | 0.95 | 0.9-0.99 | Higher = higher bias |

### Reward Magnitudes

| Component | Min | Typical | Max | Weight |
|-----------|-----|---------|-----|--------|
| Distance | 0 | 0-0.5 | 1.5 | PRIMARY |
| On-curve | - | 2.5 | 2.5 | HIGH |
| Off-curve | - | -8.0 | -8.0 | HIGH |
| New point | - | 1.2 | 1.2 | MEDIUM |
| Completion | - | 200.0 | 200.0 | CRITICAL |
| Boundary | - | -100.0 | -100.0 | CRITICAL |

---

**Document Version:** 1.0  
**Last Updated:** 2026-04-30  
**Status:** Complete Reference
