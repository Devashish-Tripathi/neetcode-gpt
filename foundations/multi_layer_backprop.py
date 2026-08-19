import numpy as np
from typing import List


class Solution:
    def forward_and_backward(self,
                              x: List[float],
                              W1: List[List[float]], b1: List[float],
                              W2: List[List[float]], b2: List[float],
                              y_true: List[float]) -> dict:
        # Architecture: x -> Linear(W1, b1) -> ReLU -> Linear(W2, b2) -> predictions
        # Loss: MSE = mean((predictions - y_true)^2)
        #
        # Return dict with keys:
        #   'loss':  float (MSE loss, rounded to 4 decimals)
        #   'dW1':   2D list (gradient w.r.t. W1, rounded to 4 decimals)
        #   'db1':   1D list (gradient w.r.t. b1, rounded to 4 decimals)
        #   'dW2':   2D list (gradient w.r.t. W2, rounded to 4 decimals)
        #   'db2':   1D list (gradient w.r.t. b2, rounded to 4 decimals)
        z1 = np.dot(W1, x) + b1
        a1 = z1.copy()
        a1[a1 < 0] = 0
        y_hat = np.dot(W2, a1) + b2
        
        n = len(y_true)
        y_diff = y_hat-y_true
        L = np.sum(np.square(y_diff))/n
        
        db2 = y_diff*2/n
        dW2 = db2.reshape((1, -1)) @ a1.reshape((-1, a1.shape[0]))
        da1 = np.squeeze(db2.reshape((1, -1)) @ W2)

        db1 = da1 * (z1 > 0)
        dW1 = db1.reshape((-1, n)) @ np.array(x).reshape((n, -1))

        return {
            'loss': np.round(L, 4),
            'dW1': np.round(dW1, 4).tolist(),
            'db1': np.round(db1, 4).tolist(),
            'dW2': np.round(dW2, 4).tolist(),
            'db2': np.round(db2, 4).tolist(),
        }


