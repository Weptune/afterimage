# afterimage architecture

The simulator exposes a raycast RGB camera and five discrete actions. Only the rendered RGB frame and the integer action enter the network. Offline episode files store uint8 observations and actions. The data loader samples contiguous clips by index and moves only the selected batch to the selected device.

```mermaid
flowchart LR
    O[Current RGB frame] --> E[CNN encoder]
    E --> P[Observation update]
    H[Recurrent memory h] --> P
    P --> Z[Current latent z]
    A[One-hot action a] --> G[GRUCell]
    Z --> G
    H --> G
    G --> N[Next memory]
    N --> L[Prior latent head]
    N --> D[Decoder]
    L --> D
    D --> Y[Predicted next RGB frame]
    L -. frozen Dream feedback .-> Z
    N -. frozen Dream feedback .-> H
```

The encoder, GRU and transposed-convolution decoder follow the general Mini Dreamer pattern. afterimage adds a deterministic observation-conditioned update and a separate learned action-conditioned prior. With memory $h_t$, RGB $o_t$, and action $a_t$, the update is

$$
z_t = q_	heta(o_t,h_t),quad
h_{t+1} = operatorname{GRU}_	heta(h_t,[z_t,operatorname{onehot}(a_t)]),quad
hat z_{t+1} = p_	heta(h_{t+1}),quad
hat o_{t+1} = d_	heta(h_{t+1},hat z_{t+1}).
$$

The state is deterministic. There is no sampled latent, KL term, policy or reward model. The observation and prior heads both produce a bounded vector through `tanh`. The decoder uses a sigmoid and the images are normalized to [0, 1]. The training objective over sampled clips is next-frame L1 plus 0.5 times the current-frame reconstruction L1. In contiguous training, gradients traverse the recurrent state throughout each five-action smoke clip. The first clip state starts at zero. Prediction at step $t+1$ is computed before the observation at $t+1$ becomes eligible for conditioning.

Dream initializes $z_0$ from the chosen observation, with zero memory. Every later action consumes only $h_t$ and the prior latent $hat z_t$. It does not re-encode decoded frames. The runtime keeps an evaluation-mode deep copy of the network with gradients disabled. The simulator, renderer, recording stack and metric code are outside the predictor. Counterfactual forks share the starting tensors and use fresh output state tensors on every transition.

The live interface shows signed prior and memory components directly, without projection. Height is scaled on [-1, 1]. A component can be inspected across time, but the representation has no assigned spatial coordinates or semantic labels.
