import numpy as np

def ridge_loss(X: np.ndarray, w: np.ndarray, y_true: np.ndarray, alpha: float) -> float:
     mse = 0
     for i in range(len(X)):
        mse = mse + (y_true[i]-np.transpose(X[i]).dot(w))**2
     penalty = 0
     mse = mse / X.shape[0]
     for i in range(len(w)):
        penalty += (w[i]*w[i])
     penalty = alpha * penalty
     return mse+penalty


   
