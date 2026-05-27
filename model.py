# Project: Neural Network With Attention
# Author: Lucia Šírová (xsirov01)
# File: model.py

from typing import Tuple, Dict, Any
import numpy as np

NDArray = np.ndarray

def softmax(x: NDArray) -> NDArray:
    """Apply softmax over last axis."""
    x = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=-1, keepdims=True)

class LayerNorm:
    def __init__(self, d_model: int, eps: float = 1e-6):
        self.eps = eps
        self.gamma: NDArray = np.ones(d_model) # Learnable scale parameter (init 1)
        self.beta: NDArray = np.zeros(d_model) # Learnable shift parameter (init 0)

    def forward(self, x: NDArray) -> Tuple[NDArray, Tuple]:
        """Perform forward for layer norm."""

        # (L,1)
        # Compute mean, variance and std for each token across its feature dimension
        mu = np.mean(x, axis=-1, keepdims=True)
        var = np.var(x, axis=-1, keepdims=True)
        std = np.sqrt(var + self.eps) 

        # Normalize input
        # (L, d_model)
        norm = (x - mu) / std 
        # Apply the learnable affine transform
        out = norm * self.gamma + self.beta

        # Return for bacward
        cache = (x, norm, mu, std)

        return out, cache

    def backward(self, dY: NDArray, cache: Tuple) -> Tuple[NDArray, NDArray, NDArray]:
        """Perform backward for layer norm."""
        x, norm, mu, std = cache
        _, d = x.shape # number of features per token

        # (d_model,)
        # Gradient wrt scale parameter
        dgamma = np.sum(dY * norm, axis=0)  
        # Gradient wrt shift parameter
        dbeta = np.sum(dY, axis=0)

        # Gradient wrt normalized
        dx_norm = dY * self.gamma # (L, d_model)

        # Gradient wrt variance and mean term
        # (L,1)
        # Derivative of (x - mean) / sqrt(var + eps)
        dvar = np.sum(dx_norm * (x - mu) * -0.5 * (std ** -3), axis=-1, keepdims=True)
        # Includes contributions from both normalization and variance branch
        dmu = np.sum(dx_norm * -1 / std, axis=-1, keepdims=True) + dvar * np.mean(-2 * (x - mu), axis=-1, keepdims=True)

        # Gradient wrt input x by combining three derivative branches
        dx = dx_norm / std + dvar * 2 * (x - mu) / d + dmu / d  # (L, d_model)

        return dx, dgamma, dbeta

class AddNorm:
    def __init__(self, d_model: int):
        # AddNorm contains a LayerNorm applied after the residual connection
        self.ln = LayerNorm(d_model)

    def forward(self, x: NDArray, sublayer_out: NDArray) -> Tuple[NDArray, Tuple]:
        """Perform forward through Add norm (residual + layer norm)."""
        # Residual connection
        # Add the input of the sublayer to its output
        res = x + sublayer_out
        # Apply layer normalization to the result
        out, ln_cache = self.ln.forward(res)

         # Return both inputs and the layernorm cache for backward
        cache = (x, sublayer_out, ln_cache)

        return out, cache

    def backward(self, dY: NDArray, cache: Tuple) -> Tuple[NDArray, NDArray, NDArray, NDArray]:
        """Perform backward through Add norm."""
        x, sublayer_out, ln_cache = cache
         # Backward through the LayerNorm first
        dres, dgamma, dbeta = self.ln.backward(dY, ln_cache)

        # Because res = x + sublayer_out, the gradient splits equally into both branches
        dx = dres
        dsublayer = dres

        return dx, dsublayer, dgamma, dbeta

class FeedForward:
    def __init__(self, d_model: int, d_ff: int):
        self.W1 = np.random.normal(0, 0.1, (d_model, d_ff))
        self.b1 = np.zeros(d_ff)
        self.W2 = np.random.normal(0, 0.1, (d_ff, d_model))
        self.b2 = np.zeros(d_model)

    def forward(self, x: NDArray) -> Tuple[NDArray, Tuple]:
        """Perform forward through FFN."""
        # FFN = max(0,xW1+b1)W2+b2

        # (L, d_ff)
        # First linear transformation
        z1 = x @ self.W1 + self.b1    
        # Apply ReLU 
        relu = np.maximum(0, z1) 

        # (L, d_model)
        # Second linear transformation
        out = relu @ self.W2 + self.b2

        # Return for backward
        cache = (x, z1, relu)

        return out, cache

    def backward(self, dOut: NDArray, cache: Tuple) -> Tuple[NDArray, NDArray, NDArray, NDArray, NDArray]:
        """Perform backward through FFN."""
        x, z1, relu = cache

        dW2 = relu.T @ dOut # (d_ff, d_model)
        # Sum over batch dimension
        db2 = np.sum(dOut, axis=0) # (d_model,)

        # (L, d_ff)
        # Gradient wrt relu input
        dRelu = dOut @ self.W2.T
        # Backprop through ReLU activation
        dz1 = dRelu * (z1 > 0)

        dW1 = x.T @ dz1 # (d_model, d_ff)
        # Sum over batch dimension
        db1 = np.sum(dz1, axis=0) # (d_ff,)

        # Gradient wrt input x
        dX = dz1 @ self.W1.T # (L, d_model)

        return dX, dW1, db1, dW2, db2

class MultiHeadAttention:
    def __init__(self, d_model: int, num_heads: int, use_causal_mask: bool = True):
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_head = d_model // num_heads
        self.use_causal_mask = use_causal_mask

        self.W_Q = np.random.normal(0, 0.1, (d_model, d_model))
        self.W_K = np.random.normal(0, 0.1, (d_model, d_model))
        self.W_V = np.random.normal(0, 0.1, (d_model, d_model))
        self.W_O = np.random.normal(0, 0.1, (d_model, d_model))

    def _make_causal_mask(self, L: int) -> np.ndarray:
        """Create a causal attention mask."""
        mask = np.triu(np.ones((L, L), dtype=np.float32), k=1) # (L, L)

        # The matrix consists of triangle shaped -1e9 (almost zero) so that the positions dont attend to attention calculation
        return np.where(mask == 1, -1e9, 0).astype(np.float32) # (L, L)

    def forward(self, X: NDArray) -> Tuple[NDArray, Dict[str, Any]]:
        """Perform forward through multi-head attention block."""
        L = X.shape[0]
        # Linear projections (L, d_model)
        Q = X @ self.W_Q
        K = X @ self.W_K
        V = X @ self.W_V

        # Create mask if true to use in scaled dot-product attention
        mask = self._make_causal_mask(L) if self.use_causal_mask else None

        # Split into heads (H, L, d_head)
        # Linear projections
        Qh = Q.reshape(L, self.num_heads, self.d_head).transpose(1, 0, 2)
        Kh = K.reshape(L, self.num_heads, self.d_head).transpose(1, 0, 2)
        Vh = V.reshape(L, self.num_heads, self.d_head).transpose(1, 0, 2)


        # Multi-head attentiom
        head_outs = []
        attn_weights = []
        for h in range(self.num_heads):
            # (L, d_head)
            q = Qh[h]
            k = Kh[h]
            v = Vh[h]

            # Scaled dot-product attention
            scores = q @ k.T / np.sqrt(self.d_head) # (L, L) matmul and scale

            # Apply mask
            if mask is not None:
                scores = scores + mask

            w = softmax(scores) # (L, L)
            out_h = w @ v # (L, d_head) matmul

            head_outs.append(out_h)
            attn_weights.append(w)

        # Combine heads
        # (L, d_model)
        H = np.transpose(np.array(head_outs), (1, 0, 2)).reshape(L, self.d_model)
        # Final linear projection
        out = H @ self.W_O

        cache = {
            "X": X,
            "Q": Q, "K": K, "V": V,
            "Qh": Qh, "Kh": Kh, "Vh": Vh,
            "H": H,
            "attn_weights": attn_weights,
        }

        return out, cache

    def backward(self, dOut: NDArray, cache: Dict[str, Any]) -> Tuple[NDArray, NDArray, NDArray, NDArray, NDArray]:
        """Perform backward through multi-head attention block"""

        # Load from forward
        # Before splitting
        X = cache["X"]
        Q = cache["Q"]
        K = cache["K"]
        V = cache["V"]
        H = cache["H"]

        # For each head
        Qh = cache["Qh"]
        Kh = cache["Kh"]
        Vh = cache["Vh"]
        
        attn_weights = cache["attn_weights"] # attention matrices

        # Shapes
        L, _ = X.shape
        d_head = self.d_head
        Hn = self.num_heads

        # Derivate H with respect to dOut
        dW_O = H.T @ dOut # (d_model, d_model)
        # Gradient flowing back to concatenated heads
        dH = dOut @ self.W_O.T # (L, d_model)
        
        # Reshape dH back into (Hn, L, d_head), one chunk per head
        dhead = dH.reshape(L, Hn, d_head).transpose(1, 0, 2)

        # Prepare buffers for gradients of Q, K, V 
        dQ_full = np.zeros_like(Q)
        dK_full = np.zeros_like(K)
        dV_full = np.zeros_like(V)

        # Backward per head
        for h in range(Hn):
            # Gradient for this head
            dOut_h = dhead[h]
            # Attention matrix for this head
            W = attn_weights[h]
            # Projections for each head
            q = Qh[h]
            k = Kh[h]
            v = Vh[h]

            # Backward for scaled dot-product
            # Backward through V
            dVh = W.T @ dOut_h

            # Softmax Jacobian
            # Backward through softmax + score matrix
            dW_scores = dOut_h @ v.T
            # dS = (dW_scores - sum(dW_scores * W)) * W
            row_dot = np.sum(dW_scores * W, axis=1, keepdims=True)
            dS = (dW_scores - row_dot) * W

            # Backward through S = (QK)/sqrt(d_head)
            dQh = dS @ k / np.sqrt(d_head)
            dKh = dS.T @ q / np.sqrt(d_head)

            # Put gradients back into the full Q K V matrices
            dQ_full[:, h * d_head:(h + 1) * d_head] += dQh
            dK_full[:, h * d_head:(h + 1) * d_head] += dKh
            dV_full[:, h * d_head:(h + 1) * d_head] += dVh

        # Backward through linear projections
        dW_Q = X.T @ dQ_full
        dW_K = X.T @ dK_full
        dW_V = X.T @ dV_full

        # Gradient wrt input: sum of all projection branches
        dX_proj = dQ_full @ self.W_Q.T + dK_full @ self.W_K.T + dV_full @ self.W_V.T
        # This is the full gradient wrt X
        dX = dX_proj

        return dX, dW_Q, dW_K, dW_V, dW_O

class TransformerBlock:
    def __init__(self, d_model: int, num_heads: int, d_ff: int, use_causal_mask: bool = True, dropout_rate: float = 0.1):
        # Get all components of the transformer block
        self.multiHeadAttention = MultiHeadAttention(d_model, num_heads, use_causal_mask)
        self.addNorm = AddNorm(d_model)
        self.feedForward = FeedForward(d_model, d_ff)
        self.addNorm2 = AddNorm(d_model)
        self.dropout_rate = dropout_rate

    def dropout(self, x: np.ndarray, training: bool = True) -> np.ndarray:
        """Apply inverted dropout."""
        # Disable dropout during validation
        if not training or self.dropout_rate == 0:
            return x
        # Generate mask with prob 1 - dropout_rate of keeping each value
        keep_prob = 1.0 - self.dropout_rate
        mask = (np.random.rand(*x.shape) < keep_prob).astype(x.dtype)

        # Inverted dropout keeps expectation value fixed even after we apply the mask
        return x * mask / keep_prob

    def forward(self, X: NDArray, training: bool = True) -> Tuple[NDArray, Dict[str, Any]]:
        """Perform forward through Transformer  block."""

        # Foward throufh multi-head attention part
        att_out, att_cache = self.multiHeadAttention.forward(X)

        # Apply dropout after attention
        att_out = self.dropout(att_out, training)

        # Residual + LN1
        X1, an1_cache = self.addNorm.forward(X, att_out)

        # Feedforward layer
        ff_out, ff_cache = self.feedForward.forward(X1)

        # Apply dropout after ff layer
        ff_out = self.dropout(ff_out, training)

        # Residual + LN2
        X2, an2_cache = self.addNorm2.forward(X1, ff_out)

        cache = {
            "att_cache": att_cache,
            "an1_cache": an1_cache,
            "ff_cache": ff_cache,
            "an2_cache": an2_cache
        }
        return X2, cache

    def backward(self, dX2: NDArray, cache: Dict[str, Any]) -> Tuple[NDArray, Dict[str, NDArray]]:
        """Perform backward through Transformer block."""
        # Load gradiends of each layer in transformer
        att_cache = cache["att_cache"]
        an1_cache = cache["an1_cache"]
        ff_cache = cache["ff_cache"]
        an2_cache = cache["an2_cache"]

        # Gradients for addNorm2
        dX1_from_res2, dFF_out, dln2_gamma, dln2_beta = self.addNorm2.backward(dX2, an2_cache)

        # Gradients for FF 
        dX1_from_ff, dW1, db1, dW2, db2 = self.feedForward.backward(dFF_out, ff_cache)

         # Gradient from residual + gradient from FFN
        dX1 = dX1_from_res2 + dX1_from_ff

        # Gradients for addNorm1
        dX_from_res1, dAtt_out, dln1_gamma, dln1_beta = self.addNorm.backward(dX1, an1_cache)

        # Gradients for muli-head attention
        dX_att, dW_Q, dW_K, dW_V, dW_O = self.multiHeadAttention.backward(dAtt_out, att_cache)

        # Gradient from residual + gradient from attention
        dX = dX_from_res1 + dX_att

        # return all gradiends from transformer block for training
        grads = {
            "dW_Q": dW_Q, "dW_K": dW_K, "dW_V": dW_V, "dW_O": dW_O,
            "dW1": dW1, "db1": db1, "dW2": dW2, "db2": db2,
            "dln1_gamma": dln1_gamma, "dln1_beta": dln1_beta,
            "dln2_gamma": dln2_gamma, "dln2_beta": dln2_beta
        }
        return dX, grads

class Model:
    def __init__(
        self,
        num_movies: int,# Number of classes
        d_model: int = 64, # Dimensionality of the model (size of emeddings, pos embeddings)
        max_seq_len: int = 10, # Maximum length of movie sequence
        num_heads: int = 4, # Number of attention heads
        d_ff: int = 128, # Size of hidden layer in FF block
        dropout_rate: float = 0.1, # Percentage of disabled units during training
        use_causal_mask: bool = True  # If true model only sees past positions
    ):
        self.num_movies = num_movies
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        self.num_heads = num_heads
        self.d_ff = d_ff
        self.dropout_rate = dropout_rate
        self.use_causal_mask = use_causal_mask

        # Embeddings
        self.item_emb: NDArray = np.random.normal(0, 0.1, (num_movies + 1, d_model))
        self.pos_emb: NDArray = np.random.normal(0, 0.1, (max_seq_len, d_model))

        # Single Transformer.transformerBlock
        self.transformerBlock = TransformerBlock(d_model, num_heads, d_ff, use_causal_mask, dropout_rate)

        # Attention projections
        self.W_Q = self.transformerBlock.multiHeadAttention.W_Q
        self.W_K = self.transformerBlock.multiHeadAttention.W_K
        self.W_V = self.transformerBlock.multiHeadAttention.W_V
        self.W_O = self.transformerBlock.multiHeadAttention.W_O

        # Feed-forward weights
        self.W1 = self.transformerBlock.feedForward.W1
        self.b1 = self.transformerBlock.feedForward.b1
        self.W2 = self.transformerBlock.feedForward.W2
        self.b2 = self.transformerBlock.feedForward.b2

        # LayerNorm objects
        self.ln1 = self.transformerBlock.addNorm.ln
        self.ln2 = self.transformerBlock.addNorm2.ln

        # Final output projection
        self.W_out: NDArray = np.random.normal(0, 0.1, (d_model, num_movies + 1))
        self.b_out: NDArray = np.zeros(num_movies + 1)


    def save(self, path: str) -> None:
        """Save all model parameters and architecture to a .npz file."""
        np.savez(
            path,
            # architecture
            num_movies=self.num_movies,
            d_model=self.d_model,
            max_seq_len=self.max_seq_len,
            num_heads=self.num_heads,
            d_ff=self.d_ff,
            dropout_rate=self.dropout_rate,
            use_causal_mask=self.use_causal_mask,

            # embeddings
            item_emb=self.item_emb,
            pos_emb=self.pos_emb,

            # attention weights
            W_Q=self.transformerBlock.multiHeadAttention.W_Q,
            W_K=self.transformerBlock.multiHeadAttention.W_K,
            W_V=self.transformerBlock.multiHeadAttention.W_V,
            W_O=self.transformerBlock.multiHeadAttention.W_O,

            # feed-forward network
            W1=self.transformerBlock.feedForward.W1,
            b1=self.transformerBlock.feedForward.b1,
            W2=self.transformerBlock.feedForward.W2,
            b2=self.transformerBlock.feedForward.b2,

            # layer norms
            ln1_gamma=self.ln1.gamma,
            ln1_beta=self.ln1.beta,
            ln2_gamma=self.ln2.gamma,
            ln2_beta=self.ln2.beta,

            # output
            W_out=self.W_out,
            b_out=self.b_out,
        )

    @staticmethod
    def load(path: str) -> "Model":
        """Load a model from a .npz file."""
        data = np.load(path, allow_pickle=True)

        # Missing fields are filled with defaults
        def get(k, default):
            return data[k] if k in data else default

        # architecture
        num_movies = int(get("num_movies", 0))
        d_model = int(get("d_model", 64))
        max_seq_len = int(get("max_seq_len", 10))
        num_heads = int(get("num_heads", 4))
        d_ff = int(get("d_ff", 128))
        dropout_rate = float(get("dropout_rate", 0.1))
        use_causal = bool(get("use_causal_mask", True))

        # Load model architecture
        model = Model(
            num_movies=num_movies,
            d_model=d_model,
            max_seq_len=max_seq_len,
            num_heads=num_heads,
            d_ff=d_ff,
            dropout_rate=dropout_rate,
            use_causal_mask=use_causal,
        )

        # Load model params
        if "item_emb" in data: model.item_emb = data["item_emb"]
        if "pos_emb" in data: model.pos_emb = data["pos_emb"]

        if "W_Q" in data: model.transformerBlock.multiHeadAttention.W_Q = data["W_Q"]
        if "W_K" in data: model.transformerBlock.multiHeadAttention.W_K = data["W_K"]
        if "W_V" in data: model.transformerBlock.multiHeadAttention.W_V = data["W_V"]
        if "W_O" in data: model.transformerBlock.multiHeadAttention.W_O = data["W_O"]

        if "W1" in data: model.transformerBlock.feedForward.W1 = data["W1"]
        if "b1" in data: model.transformerBlock.feedForward.b1 = data["b1"]
        if "W2" in data: model.transformerBlock.feedForward.W2 = data["W2"]
        if "b2" in data: model.transformerBlock.feedForward.b2 = data["b2"]

        if "ln1_gamma" in data: model.ln1.gamma = data["ln1_gamma"]
        if "ln1_beta" in data: model.ln1.beta = data["ln1_beta"]
        if "ln2_gamma" in data: model.ln2.gamma = data["ln2_gamma"]
        if "ln2_beta" in data: model.ln2.beta = data["ln2_beta"]

        if "W_out" in data: model.W_out = data["W_out"]
        if "b_out" in data: model.b_out = data["b_out"]

        
        model.W_Q = model.transformerBlock.multiHeadAttention.W_Q
        model.W_K = model.transformerBlock.multiHeadAttention.W_K
        model.W_V = model.transformerBlock.multiHeadAttention.W_V
        model.W_O = model.transformerBlock.multiHeadAttention.W_O

        model.W1 = model.transformerBlock.feedForward.W1
        model.b1 = model.transformerBlock.feedForward.b1
        model.W2 = model.transformerBlock.feedForward.W2
        model.b2 = model.transformerBlock.feedForward.b2

        model.ln1 = model.transformerBlock.addNorm.ln
        model.ln2 = model.transformerBlock.addNorm2.ln

        return model

    def predict_next(self, X_seq: np.ndarray, top_k: int) -> Tuple[np.ndarray, np.ndarray]:
        """Predict the top-K next possible movies."""
        probs, _ = self.forward(X_seq, training=False) # probs: (V+1,)
        idxs = np.argsort(probs)[-top_k:][::-1] # (top_k,)

        return idxs, probs[idxs]

    def forward(self, X_seq: NDArray, training: bool = True) -> Tuple[NDArray, NDArray, Dict[str, Any]]:
        """Perform forward through the model."""
        L = X_seq.shape[0]

        # Get input and postional embedings 
        # Embedding (L, d_model)
        X_emb = self.item_emb[X_seq] # Get embeddings for movie ids
        pos = self.pos_emb[:L]
        X0 = X_emb + pos # Add positional embeddigns

        # Forward through transformer block
        X2, block_cache = self.transformerBlock.forward(X0, training=training)

        # Get output
        h_last = X2[-1] # (d_model,)
        # Output linear projection
        logits = h_last @ self.W_out + self.b_out # (V+1,)
        # Output softmax over all movie classes
        probs = softmax(logits) # (V+1,)

        cache = {
            "X_seq": X_seq,
            "X2": X2,
            "block_cache": block_cache,
        }
        return probs, cache

    def backward(self, dlogits: NDArray, cache: Dict[str, Any], X_seq: NDArray,) -> Dict[str, NDArray]:
        """Perform backward through the model."""
        X2 = cache["X2"]
        h_last = X2[-1] # Get the hidden state that produced logits

        # Derivative of the linear projection is outer product: (d,) outer (V+1,) = (d, V+1)
        dW_out = np.outer(h_last, dlogits) # (d, V+1)
        # Derivative of bias is same
        db_out = dlogits.copy() # (V+1,)

        # Backprop into hidden state from transformer
        dX2 = np.zeros_like(X2)
        dX2[-1] = dlogits @ self.W_out.T # Gradient is zero for all positions except the last

        block_cache = cache["block_cache"] # Transformer block gradients
        # Get gradients from transformer 
        dX0_from_block, block_grads = self.transformerBlock.backward(dX2, block_cache)

        # Embeddings gradients
        dItem_emb = np.zeros_like(self.item_emb)
        for t, idx in enumerate(X_seq):
            # Dont do gradients for padding
            if idx != 0:
                dItem_emb[idx] += dX0_from_block[t]

        # Return all of the gradients for training
        grads = {
            "dW_out": dW_out, "db_out": db_out,
            "dW_O": block_grads["dW_O"],
            "dW_Q": block_grads["dW_Q"], "dW_K": block_grads["dW_K"], "dW_V": block_grads["dW_V"],
            "dW1": block_grads["dW1"], "db1": block_grads["db1"],
            "dW2": block_grads["dW2"], "db2": block_grads["db2"],
            "dln1_gamma": block_grads["dln1_gamma"], "dln1_beta": block_grads["dln1_beta"],
            "dln2_gamma": block_grads["dln2_gamma"], "dln2_beta": block_grads["dln2_beta"],
            "dItem_emb": dItem_emb,
        }

        return grads