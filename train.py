# Project: Neural Network With Attention
# Author: Lucia Šírová (xsirov01)
# File: train.py

import numpy as np
from typing import Dict, Tuple, Any, Sequence

class Adam:
    def __init__(self, lr: float = 1e-3, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8) -> None:
        """Adam optimizer."""
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.m: Dict[str, np.ndarray] = {}
        self.v: Dict[str, np.ndarray] = {}
        self.t = 0  # timestep

    def update(self, params: Dict[str, np.ndarray], grads: Dict[str, np.ndarray]) -> None:
        """Update parameters in `params` using gradients in `grads`."""
        self.t += 1

        # Compute bias-corrected learning rate
        lr_t = self.lr * np.sqrt(1 - self.beta2 ** self.t) / (1 - self.beta1 ** self.t)

        for key, p in params.items():
            g = grads[key]

            if key not in self.m:
                self.m[key] = np.zeros_like(p)
                self.v[key] = np.zeros_like(p)

            # Update moment estimates
            self.m[key] = self.beta1 * self.m[key] + (1 - self.beta1) * g
            self.v[key] = self.beta2 * self.v[key] + (1 - self.beta2) * (g * g)

            # Bias corrected
            m_hat = self.m[key]
            v_hat = self.v[key]

            # Update parameter
            params[key] -= lr_t * m_hat / (np.sqrt(v_hat) + self.eps)

class Trainer:
    def __init__(self, model: Any, lr: float, num_epochs: int, batch_size: int) -> None:
        """Trainer for the model."""
        self.model = model
        self.lr = lr
        self.num_epochs = num_epochs
        self.batch_size = batch_size
        self.optimizer = Adam(lr)

    @staticmethod
    def cross_entropy(probs: np.ndarray, target: int) -> float:
        """Cross entropy for 1 example."""
        # Adding 1e-12 to prevent log(0)
        return -np.log(probs[target] + 1e-12)
    
    def validate(self, val_X: Sequence[np.ndarray], val_y: Sequence[int], top_k: int) -> Tuple[float, float]:
        """Evaluate on validation data."""
        # val_x - sequence of movie indices
        # val_y - single target next movie index

        val_loss = 0.0
        hits = 0
        for seq, target in zip(val_X, val_y):
            # Probability distribution over num_movies 
            probs, _ = self.model.forward(np.array(seq), training=False)
            val_loss += self.cross_entropy(probs, target)

            pred_ids, _ = self.model.predict_next(np.array(seq), top_k)
            if target in pred_ids:
                hits += 1

        val_loss /= len(val_X)
        acc = hits / len(val_X)
        print(f"Validation: loss={val_loss:.4f}, top-5 acc={acc*100:.2f}%")
        return val_loss, acc

    def train(self, X: Sequence[np.ndarray], y: Sequence[int], progress_callback=None, stop_flag=None) -> None:
        """Tran model using Batch SGD + Adam."""
        num_samples = len(X)
        #X[i] sequence
        #y[i] single value
    
        # One empty forward and backward pass to obtain shapes
        seq0 = np.array(X[0])
        probs0, cache0 = self.model.forward(seq0, training=False)
        template_dlogits = np.zeros_like(probs0)
        template_grads = self.model.backward(template_dlogits, cache0, seq0)

        # Allocate accumulators
        accum = {k: np.zeros_like(v) for k, v in template_grads.items()}

        # Training loop
        for epoch in range(self.num_epochs):
            total_loss = 0.0

            indices = np.arange(num_samples)
            np.random.shuffle(indices)

            for start in range(0, num_samples, self.batch_size):
                batch_idx = indices[start:start + self.batch_size]

                # Reset accumulators to zero for this batch
                for k in accum:
                    accum[k].fill(0.0)

                # Accumulate gradients over batch
                for i in batch_idx:
                    # If training is stopped via UI
                    if stop_flag and stop_flag():
                        if progress_callback:
                            progress_callback("Training stopped during batch.")
                        return
                     
                    seq = np.array(X[i], dtype=int)
                    target = y[i]

                    probs, cache = self.model.forward(seq, training=True)
                    total_loss += self.cross_entropy(probs, target)

                    # dlogits = probs - onehot(target)
                    dlogits = probs.copy()
                    dlogits[target] -= 1.0

                    grads = self.model.backward(dlogits, cache, seq)

                    for k in accum:
                        accum[k] += grads[k]

                # Mean gradients
                batch_size_actual = len(batch_idx)
                for k in accum:
                    accum[k] /= batch_size_actual

                # Parameter dictionary used by Adam
                params = {
                    # Output layer
                    "dW_out": self.model.W_out,
                    "db_out": self.model.b_out,

                    # Attention projections
                    "dW_Q": self.model.W_Q,
                    "dW_K": self.model.W_K,
                    "dW_V": self.model.W_V,
                    "dW_O": self.model.W_O,

                    # Feed-forward
                    "dW1": self.model.W1,
                    "db1": self.model.b1,
                    "dW2": self.model.W2,
                    "db2": self.model.b2,

                    # LayerNorm parameters
                    "dln1_gamma": self.model.ln1.gamma,
                    "dln1_beta": self.model.ln1.beta,
                    "dln2_gamma": self.model.ln2.gamma,
                    "dln2_beta": self.model.ln2.beta,

                    # Embeddings
                    "dItem_emb": self.model.item_emb,
                }

                # Update using Adam
                self.optimizer.update(params, accum)

            avg_loss = total_loss / num_samples

            if progress_callback:
                progress_callback(f"Epoch {epoch+1}/{self.num_epochs} | Train avg loss: {avg_loss:.4f}")

            print(f"Epoch {epoch+1}/{self.num_epochs} | Train avg loss: {avg_loss:.4f}")

        print("Training finished.")