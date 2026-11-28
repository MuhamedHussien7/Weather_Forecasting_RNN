# Deep Learning Hyperparameter Documentation & Justification

**Project:** Weather Forecasting Using Recurrent Neural Networks (Simple RNN, LSTM, and GRU)  
**Task:** 1-hour ahead temperature forecasting using 24-hour historical multivariate observations  
**Framework:** PyTorch  

---

## Overview

In deep learning for multivariate time-series forecasting, hyperparameters dictate model capacity, training dynamics, convergence speed, and generalization capability. To ensure a scientifically rigorous and fair comparison, **all three recurrent architectures (Simple RNN, LSTM, and GRU) are trained under strictly identical hyperparameter configurations**.

Below is a detailed breakdown of each hyperparameter, its technical role in the learning process, and the domain-specific rationale for its chosen value.

---

## 1. Architectural Hyperparameters

### 1.1 Sequence Length (`sequence_length = 24`)
- **What it does:** Defines the temporal lookback window—how many consecutive past hourly time steps ($t-23, t-22, \dots, t$) are fed into the network to forecast the weather at $t+1$.
- **Why chosen:** 
  - Meteorological phenomena follow pronounced **diurnal (24-hour) cycles** driven by solar radiation (e.g., day/night temperature swings, morning dew formation, afternoon convective heating).
  - A 24-step sequence provides the recurrent hidden state with a complete 24-hour diurnal context, enabling the model to learn the daily rate of change without exceeding the effective memory horizon of vanilla RNNs.

### 1.2 Input Features (`input_size = 14`)
- **What it does:** Specifies the dimensionality of the feature vector at each time step.
- **Why chosen:** 
  - Weather is inherently multivariate and governed by physical thermodynamic relationships. Atmospheric pressure ($p$), humidity ($rh$), vapor pressure deficit ($VPdef$), and air density ($\rho$) directly correlate with temperature fluctuations.
  - Using all 14 validated physical variables allows the network to learn cross-feature meteorological dynamics (e.g., radiative cooling during low humidity vs. temperature buffering under high vapor pressure).

### 1.3 Hidden State Size (`hidden_size = 64`)
- **What it does:** Determines the number of neurons in the recurrent hidden layer and the dimensionality of the temporal memory vector ($h_t$).
- **Why chosen:** 
  - For an input dimension of 14, a hidden size of 64 provides an optimal balance between expressive capacity and parameter efficiency.
  - A smaller hidden size ($\le 16$) underfits complex meteorological transitions, while an excessively large hidden size ($\ge 256$) increases computational burden on CPU and risks overfitting the training set.

### 1.4 Number of Recurrent Layers (`num_layers = 2`)
- **What it does:** Specifies the depth of the stacked recurrent network, where the output sequences of layer 1 serve as input sequences to layer 2.
- **Why chosen:** 
  - A single-layer RNN can only capture shallow linear-temporal features. Stacking two layers allows the first layer to extract short-term localized transitions (e.g., hourly wind shifts or sudden pressure drops) while the second layer learns higher-level diurnal trajectories and macro-scale trends.
  - Keeping depth at 2 avoids severe vanishing gradient degradation, especially in the Simple RNN baseline.

### 1.5 Dropout Rate (`dropout = 0.2`)
- **What it does:** Randomly zeroes out 20% of neuron activations during training between recurrent layers and before the final dense output layer.
- **Why chosen:** 
  - Recurrent neural networks are susceptible to co-adaptation of weights on smooth time-series curves.
  - A dropout rate of 0.2 provides effective regularization without hindering the flow of sequential information through the network.

### 1.6 Output Dimension (`output_size = 1`)
- **What it does:** The dimensionality of the model prediction at the forecast horizon.
- **Why chosen:** 
  - The project objective is univariate temperature prediction ($T\text{ in }^\circ\text{C}$ at $t+1$), producing a single continuous real-valued scalar.

---

## 2. Optimization & Training Hyperparameters

### 2.1 Optimization Algorithm (`optimizer = "Adam"`)
- **What it does:** An adaptive learning rate optimization algorithm combining AdaGrad (adaptive gradient scaling) and RMSProp (exponentially decaying moving average of squared gradients).
- **Why chosen:** 
  - Standard Stochastic Gradient Descent (SGD) struggles with recurrent networks due to complex, non-convex loss surfaces and disparate gradient scales across features.
  - Adam automatically adjusts individual parameter learning rates based on first and second moment estimates, providing stable and rapid convergence across all three architectures.

### 2.2 Learning Rate (`learning_rate = 1e-3`)
- **What it does:** The initial step size taken by the optimizer along the negative gradient direction during weight updates.
- **Why chosen:** 
  - $0.001$ ($1\times 10^{-3}$) is the empirically established default for Adam on sequential neural networks.
  - Higher rates ($\ge 1\times 10^{-2}$) cause catastrophic oscillation and divergence in Simple RNNs, while lower rates ($\le 1\times 10^{-4}$) lead to unnecessarily slow convergence.

### 2.3 Weight Decay (`weight_decay = 1e-5`)
- **What it does:** Implements $L_2$ weight regularization by adding a penalty proportional to the sum of squared weights to the loss function ($\mathcal{L}_{\text{total}} = \mathcal{L} + \lambda \sum w^2$).
- **Why chosen:** 
  - Mitigates exploding weight magnitudes in unconstrained recurrent transitions.
  - A mild penalty of $1\times 10^{-5}$ suppresses extreme weights without preventing the models from fitting sharp weather changes (e.g., rapid cold fronts).

### 2.4 Loss Function (`loss = "MSELoss"`)
- **What it does:** Computes the Mean Squared Error $\frac{1}{N}\sum (y_i - \hat{y}_i)^2$ between predicted and ground-truth normalized temperatures.
- **Why chosen:** 
  - Continuous physical variables are standardly trained with quadratic penalties.
  - MSE heavily penalizes large forecasting errors, which is desirable in weather forecasting where severe temperature prediction misses carry higher practical cost.

### 2.5 Batch Size (`batch_size = 64`)
- **What it does:** Number of 24-hour sequence samples processed before calculating gradients and updating model weights.
- **Why chosen:** 
  - Strikes an ideal trade-off between the noisy gradient exploration of small batches (e.g., 16) and the stable estimation of large batches (e.g., 256).
  - On CPU hardware, a batch size of 64 fits comfortably in vector cache while processing the 49,066 training sequences in ~767 mini-batches per epoch.

### 2.6 Maximum Epochs (`max_epochs = 50`)
- **What it does:** The upper bound on complete passes over the training dataset.
- **Why chosen:** 
  - 50 epochs is sufficiently generous for recurrent models with 49,000 samples to converge to their global or local minima.
  - Combined with early stopping, the training halts naturally as soon as generalization peaks.

---

## 3. Regularization & Convergence Controls

### 3.1 Learning Rate Scheduler (`ReduceLROnPlateau`, factor = 0.5, patience = 3)
- **What it does:** Dynamically monitors validation loss; if validation loss fails to improve for 3 consecutive epochs, the learning rate is halved ($\text{LR} \leftarrow \text{LR} \times 0.5$).
- **Why chosen:** 
  - As the model approaches the minimum of the loss valley, fixed large steps cause the optimizer to bounce across steep walls.
  - Halving the step size allows fine-grained parameter refinement in the late stages of training.

### 3.2 Early Stopping (`early_stopping_patience = 8`)
- **What it does:** Tracks validation loss after every epoch. If no validation improvement is achieved for 8 consecutive epochs, training terminates and the **best historical weights are restored**.
- **Why chosen:** 
  - Guarantees that the saved model exhibits optimal generalization on unseen data rather than overfitted training performance.
  - Restoring the exact checkpoint of the lowest validation loss prevents saving a degraded model from late-stage overtraining.

### 3.3 Gradient Clipping (`gradient_clip_norm = 1.0`)
- **What it does:** Rescales gradients if their global $L_2$ norm exceeds $1.0$:
  $$\mathbf{g} \leftarrow \mathbf{g} \times \frac{\text{max\_norm}}{\max(\|\mathbf{g}\|_2, \text{max\_norm})}$$
- **Why chosen:** 
  - **Crucial for recurrent networks:** Backpropagation Through Time (BPTT) involves repeated matrix multiplications across 24 time steps. Vanilla RNNs frequently suffer from exploding gradients when eigenvalues of the recurrent weight matrix exceed 1.
  - Clipping to a norm of $1.0$ guarantees numerical stability and prevents `NaN` gradient crashes.

### 3.4 Random Seed (`seed = 42`)
- **What it does:** Explicitly seeds Python's `random`, `numpy.random`, `torch.manual_seed`, and GPU/CuDNN backends.
- **Why chosen:** 
  - Ensures identical parameter initializations and reproducible batch orderings across comparative experiments.

---

## 4. Summary Table of Selected Hyperparameters

| Hyperparameter | Symbol / Key | Value | Function |
|---|---|---|---|
| **Input Features** | `input_size` | `14` | Multivariate meteorological inputs per step |
| **Lookback Sequence** | `sequence_length` | `24` | 24 hours (1 diurnal cycle) |
| **Forecast Horizon** | `horizon` | `1` | 1 hour ahead into the future |
| **Recurrent Hidden Size** | `hidden_size` | `64` | Dimensionality of recurrent state vector |
| **Recurrent Depth** | `num_layers` | `2` | Stacked layers for hierarchical feature extraction |
| **Dropout** | `dropout` | `0.2` | Regularization against co-adaptation |
| **Output Dimension** | `output_size` | `1` | Continuous scalar temperature prediction |
| **Optimizer** | `optimizer` | `Adam` | Adaptive moment estimation |
| **Initial Learning Rate** | `learning_rate` | `1e-3` | Standard initial step size |
| **Weight Decay ($L_2$)** | `weight_decay` | `1e-5` | Weight penalty preventing weight explosion |
| **Loss Criterion** | `loss` | `MSELoss` | Mean squared error penalty |
| **Mini-batch Size** | `batch_size` | `64` | Samples processed per gradient update |
| **Max Training Epochs** | `max_epochs` | `50` | Maximum training passes |
| **LR Scheduler** | `ReduceLROnPlateau` | `factor=0.5, patience=3` | Step decay on validation plateau |
| **Early Stopping** | `early_stopping_patience` | `8` | Stops training and restores best weights |
| **Gradient Clipping** | `gradient_clip_norm` | `1.0` | Bounds gradient norm to prevent divergence |
| **Random Seed** | `seed` | `42` | Complete experimental reproducibility |
