"""
Neural Networks From Scratch: Forward and Backward

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - numerical_gradient
def numerical_gradient(f, x, eps=1e-5):
    # TODO: Estimate the gradient of scalar f w.r.t. array x via central finite differences
    grad = np.zeros_like(x, dtype=float)
    for idx in np.ndindex(x.shape):
        x[idx] += eps
        f_plus = f(x)
        x[idx] -= 2 * eps
        f_minus = f(x)
        x[idx] += eps
        grad[idx] = (f_plus - f_minus) / (2 * eps)
    return grad

# Step 2 - gradient_check
def gradient_check(analytic_grad, numeric_grad, tol=1e-5):
    # TODO: Return max relative error between analytic and numeric gradients.
    a = np.array(analytic_grad)
    n = np.array(numeric_grad)
    rel_error = np.abs(a - n) / np.maximum(np.maximum(np.abs(a), np.abs(n)), tol)
    return np.max(rel_error)

# Step 3 - make_dense
def make_dense(in_dim, out_dim, weight_init_fn):
    """Create a fully connected layer.

    Inputs:
      in_dim: int, input feature size
      out_dim: int, output feature size
      weight_init_fn: callable(in_dim, out_dim) -> (W, b)

    Returns layer dict with keys:
      params: {'W': (in_dim, out_dim), 'b': (out_dim,)}
      forward(x) -> (y, cache) with y shape (batch, out_dim)
      backward(dout, cache) -> (dx, grads) with grads {'W', 'b'}
        Analytic dx/dW/db must match numerical_gradient via gradient_check.
    """
    # TODO: your approach here
    W, b = weight_init_fn(in_dim, out_dim)
    def forward(x):
        y = x @ W + b
        cache = x
        return (y, cache)
    def backward(dout, cache):
        dx = dout @ W.T
        dW = cache.T @ dout
        db = dout.sum(0)
        return (dx, {'W': dW, 'b': db})
    return {
        'params': {'W': W, 'b': b},
        'forward': forward,
        'backward': backward,
    }

# Step 4 - make_activation
def make_activation(kind='relu'):
    """Create a genuinely nonlinear elementwise activation layer.

    Args:
        kind: str nonlinearity name. Default 'relu' must implement ReLU
              (zero negatives, pass non-negatives). Other kinds optional.

    Returns:
        Layer dict with:
          forward(x) -> (y, cache)
            x, y: np.ndarray shape (batch, dim)
          backward(dout, cache) -> (dx, {})
            dout, dx: np.ndarray shape (batch, dim)
            param grad dict is always empty (no learnable params)

    Must be elementwise and non-affine; analytic dx must match
    numerical_gradient / gradient_check.
    """
    # TODO: your approach here
    def forward(x):
        return (np.where(x > 0, x, 0), x)
    def backward(dout, cache):
        return (np.where(cache > 0, dout, 0), {})
    return {
        'params': {},
        'forward': forward,
        'backward': backward,
    }

# Step 5 - initialize_weights
def initialize_weights(in_dim, out_dim, scheme='he'):
    """Return (W, b) for a dense layer.

    Inputs:
      in_dim: int fan-in
      out_dim: int fan-out
      scheme: str initialization family (default 'he')

    Returns:
      W: np.ndarray shape (in_dim, out_dim), finite, symmetry-breaking,
         scale stable with depth (fan-in dependent)
      b: np.ndarray shape (out_dim,), near zero
    """
    # TODO: your approach here
    W = np.random.randn(in_dim, out_dim) * np.sqrt(2.0 / in_dim)
    b = np.zeros((out_dim,), dtype=float)
    return (W, b)

# Step 6 - make_loss
def make_loss(kind='cross_entropy'):
    """Return a classification loss_fn(logits, labels) -> (loss, d_logits).

    Inputs to loss_fn:
      logits: (batch, C) float array of raw class scores
      labels: (batch,) int array of class indices in [0, C)
    Outputs:
      loss: Python float, mean scalar loss over the batch (finite)
      d_logits: (batch, C) gradient of loss w.r.t. logits (finite)
    Must pass gradient_check, be minimized by confident correct predictions,
    and stay finite under saturated logits.
    """
    # TODO: your approach here
    def loss_fn(logits, labels):
        e = np.exp(logits - np.max(logits, axis=1, keepdims=True))
        p = e / np.sum(e, axis=1, keepdims=True)
        p = np.clip(p, 1e-9, None)
        b, C = logits.shape
        y = np.eye(C)[labels]
        loss = np.mean(np.sum(-np.log(p) * y, axis=1))
        d_logits = (p - y) / b
        return (loss, d_logits)
    return loss_fn

# Step 7 - make_sequential
def make_sequential(layers):
    """Compose protocol-honoring layers into one sequential model.

    Inputs:
      layers: list of layer dicts, each with
        forward(x) -> (y, cache),
        backward(dout, cache) -> (dx, grads_dict),
        params: dict of ndarrays (possibly empty).

    Returns a dict with:
      forward(x) -> (y, caches)
        y: final activation after applying every layer in order
        caches: opaque structure needed by backward
      backward(dout, caches) -> (dx, grads_list)
        dx: gradient w.r.t. the original input x
        grads_list: list of length len(layers); grads_list[i] is the
          grads_dict from layers[i] ({} for param-free layers)
      params: aggregated live view of all layer params, length len(layers),
        same order as layers (so in-place updates affect the model)
    """
    # TODO: your approach here
    def forward(x):
        caches = []
        for layer in layers:
            x, cache = layer['forward'](x)
            caches.append(cache)
        return (x, caches)
    def backward(dout, caches):
        grads_list = []
        dx = dout
        for layer, cache in zip(layers[::-1], caches[::-1]):
            dx, grads_dict = layer['backward'](dx, cache)
            grads_list.append(grads_dict)
        return (dx, grads_list[::-1])
    params = []
    for layer in layers:
        params.append(layer['params'])
    return {
        'forward': forward,
        'backward': backward,
        'params': params,
    }

# Step 8 - forward_backward
def forward_backward(model, loss_fn, x, y):
    """Run one full forward-backward sweep on a batch.

    Inputs:
      model: sequential dict with 'forward', 'backward', 'params'
             model['forward'](x) -> (logits, caches)
             model['backward'](d_logits, caches) -> (dx, param_grads)
      loss_fn: callable (logits, y) -> (loss, d_logits)
      x: np.ndarray (batch, in_dim)
      y: np.ndarray (batch,) integer labels

    Returns:
      loss: float, scalar batch loss
      param_grads: nested np.ndarrays matching model['params'] layout
                   (gradients of loss w.r.t. every parameter)
    """
    # TODO: your approach here
    logits, caches = model['forward'](x)
    loss, d_logits = loss_fn(logits, y)
    dx, param_grads = model['backward'](d_logits, caches)
    return (loss, param_grads)

# Step 9 - make_optimizer
def make_optimizer(params, lr=1e-2, kind='sgd', weight_decay=0):
    """Build an optimizer that updates params in place.

    Inputs:
      params: arrays, possibly nested in lists/dicts (or dict of arrays) to optimize
      lr: float learning rate
      kind: str algorithm name (e.g. 'sgd')

    Returns:
      dict with key 'step'. step(grads) applies one in-place update
      using grads structured like params. Parameter shapes must stay
      unchanged. Repeated steps must reduce a simple convex objective
      within a modest fixed budget and keep values finite.
    """
    # TODO: your approach here
    def step(grads):
        for grad, param in zip(grads, params):
            if isinstance(param, dict):
                for key in param.keys():
                    param[key] *= (1 - lr * weight_decay)
                    param[key] -= lr * grad[key]
            elif isinstance(param, list):
                for i in range(len(param)):
                    param[i] *= (1 - lr * weight_decay)
                    param[i] -= lr * grad[i]
            else:
                param *= (1 - lr * weight_decay)
                param -= lr * grad
    return {
        'step': step,
    }

# Step 10 - train_step
def train_step(model, loss_fn, optimizer, x_batch, y_batch):
    """Perform one complete optimization step over a minibatch.

    Inputs:
      model: sequential model dict with 'forward', 'backward', and 'params'
      loss_fn: callable (logits, y) -> (loss, d_logits)
      optimizer: dict with 'step'(grads) applying in-place parameter updates
      x_batch: np.ndarray of shape (B, D)
      y_batch: np.ndarray of shape (B,) integer class labels

    Returns:
      loss: float, scalar batch loss evaluated BEFORE the parameter update.
      Model parameters are updated in place; shapes unchanged and values finite.
    """
    # TODO: your approach here
    loss, param_grads = forward_backward(model, loss_fn, x_batch, y_batch)
    optimizer['step'](param_grads)
    return loss

# Step 11 - train
def train(model, loss_fn, optimizer, x, y, epochs, batch_size, seed=0, early_stop_dict=None):
    """Run a deterministic minibatch training loop.

    Inputs:
      model: sequential model dict with 'forward', 'backward', 'params'
      loss_fn: callable (logits, y) -> (loss, d_logits)
      optimizer: dict with 'step'(grads) applying in-place parameter updates
      x: np.ndarray of shape (N, D) training features
      y: np.ndarray of shape (N,) integer class labels
      epochs: int, number of full passes over the data
      batch_size: int, minibatch size
      seed: int, RNG seed for deterministic shuffling / batching

    Returns:
      history: list[float] of length `epochs`; history[t] is the mean
      train_step loss over minibatches in epoch t.
      Model parameters are updated in place; shapes unchanged.
    """
    # TODO: your approach here
    from copy import deepcopy
    N, _ = x.shape
    batch_num = max((N + batch_size - 1) // batch_size, 1)
    rng = np.random.default_rng(seed=seed)
    history = []
    max_accuracy = 0.0
    for e in range(epochs):
        perm = rng.permutation(N)
        x_shuffle, y_shuffle = x[perm], y[perm]
        loss = 0
        for b in range(batch_num):
            start, end = b * batch_size, min((b+1) * batch_size, N)
            x_batch, y_batch = x_shuffle[start:end], y_shuffle[start:end]
            loss += train_step(model, loss_fn, optimizer, x_batch, y_batch)
        history.append(loss / batch_num)
        
        if early_stop_dict is not None:
            x_val, y_val = early_stop_dict['x_val'], early_stop_dict['y_val']
            pred, _ = model['forward'](x_val)
            accuracy = (np.argmax(pred, axis=-1) == y_val).mean()
            if accuracy > max_accuracy:
                max_accuracy = accuracy
                early_stop_dict['optim_params'] = deepcopy(model['params'])
    return history

# Step 12 - design_network
def design_network(input_dim, num_classes, seed=0):
    """Design and train a net that solves a nonlinear classification task.

    Inputs:
      input_dim: int, feature dimension
      num_classes: int, number of classes
      seed: int, RNG seed for reproducibility

    Returns:
      model: trained sequential model (forward/backward/params)
      metrics: dict with
        'accuracy': float >= 0.90 on an evaluation set,
        'x': np.ndarray (N, input_dim) eval features (N >= 50),
        'y': np.ndarray (N,) integer eval labels.
      The eval set (x, y) must not be linearly separable to high accuracy
      (< 0.82 for a linear classifier), and the model's true accuracy on
      it must match metrics['accuracy'] and be >= 0.90.
    """
    # TODO: your approach here
    def generate_nonlinear_dataset(
        n_samples: int = 1000,
        num_classes: int = 3,
        input_dim: int = 2,
        noise: float = 0.1,
        random_state: int = 42
    ):
        """
        Generates a synthetic nonlinear classification dataset using concentric
        hyperspheres with radial noise and sinusoidal warping.
        """
        rng = np.random.default_rng(random_state)
        
        # Assign balanced class labels
        y = rng.integers(0, num_classes, size=n_samples)
        
        # Generate random directions on the unit hypersphere
        directions = rng.standard_normal((n_samples, input_dim))
        norms = np.linalg.norm(directions, axis=1, keepdims=True)
        unit_vectors = directions / np.maximum(norms, 1e-12)
        
        # Assign each class a distinct base radius, plus noise
        base_radii = (y + 1) * 1.5
        radial_noise = rng.normal(0, noise, size=n_samples)
        radii = base_radii + radial_noise
        
        X = unit_vectors * radii[:, None]
        
        # Apply nonlinear sinusoidal warping across dimensions for added complexity
        if input_dim > 1:
            X += 0.3 * np.sin(2.0 * np.roll(X, shift=1, axis=1))
            
        return X, y

    X, y = generate_nonlinear_dataset(n_samples=800, num_classes=num_classes, input_dim=input_dim, noise=0.15)
    np.random.RandomState(seed)
    init = lambda i, o: initialize_weights(i, o, scheme='he')
    hidden_dim = 64
    model = make_sequential([
        make_dense(input_dim, hidden_dim, init),
        make_activation(),
        make_dense(hidden_dim, hidden_dim, init),
        make_activation(),
        make_dense(hidden_dim, num_classes, init),
    ])
    loss_fn = make_loss()
    optimizer = make_optimizer(model['params'])
    history = train(model, loss_fn, optimizer, X, y, 200, 4, seed)

    X, y = generate_nonlinear_dataset(n_samples=200, num_classes=num_classes, input_dim=input_dim, noise=0.15)
    pred, _ = model['forward'](X)
    accuracy = (np.argmax(pred, axis=-1) == y).mean()
    metrics = {
        'accuracy': accuracy,
        'x': X,
        'y': y,
    }
    return model, metrics

# Step 13 - improve_generalization
def improve_generalization(baseline_model_fn, x_train, y_train, x_val, y_val, seed=0):
    """Improve held-out accuracy over an unregularized baseline.

    Inputs:
      baseline_model_fn: zero-arg callable -> fresh untrained sequential model
        (dict with 'forward', 'backward', 'params') matching the data dims.
      x_train, y_train: training features (N, D) and int labels (N,).
      x_val, y_val: validation features (N_val, D) and int labels (N_val,).
      seed: int for deterministic training.

    Returns:
      dict with keys:
        'val_accuracy': float accuracy of the improved model on x_val/y_val
        'baseline_val_accuracy': float val accuracy of plain unregularized SGD
        'predictions': np.ndarray shape (N_val,) int preds from improved model
        'model': the trained improved model

    Required behavior:
      val_accuracy > baseline_val_accuracy
      predictions == argmax(model.forward(x_val), axis=1)
      val_accuracy == mean(predictions == y_val)
      predictions are non-constant (not a trivial single-class predictor)
    """
    # TODO: your approach here
    epochs = 1000
    batch_size = 8
    loss_fn = make_loss()
    np.random.RandomState(seed)
    
    baseline_model = baseline_model_fn()
    baseline_optimizer = make_optimizer(baseline_model['params'])
    baseline_history = train(baseline_model, loss_fn, baseline_optimizer, x_train, y_train, epochs, batch_size, seed)
    
    improved_model = baseline_model_fn()
    improved_optimizer = make_optimizer(improved_model['params'], weight_decay=1e-2)
    early_stop_dict = {
        'x_val': x_val,
        'y_val': y_val,
    }
    improved_history = train(improved_model, loss_fn, improved_optimizer, x_train, y_train, epochs, batch_size, seed, early_stop_dict)
    improved_model['params'] = early_stop_dict['optim_params']
    
    baseline_preds, _ = baseline_model['forward'](x_val)
    baseline_val_accuracy = (np.argmax(baseline_preds, axis=-1) == y_val).mean()
    improved_preds, _ = improved_model['forward'](x_val)
    improved_val_accuracy = (np.argmax(improved_preds, axis=-1) == y_val).mean()
    
    return {
        'val_accuracy': improved_val_accuracy,
        'baseline_val_accuracy': baseline_val_accuracy,
        'predictions': np.argmax(improved_preds, axis=-1),
        'model': improved_model,
    }

