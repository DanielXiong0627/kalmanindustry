import torch
import numpy as np
import math

class KalmanFilter:
    """
    Implements a Kalman Filter for estimating fund weights based on stock price changes
    and observed fund growth, with constraints on the weights.

    Attributes:
        device (str): PyTorch device to run computations on ('cpu', 'cuda', or 'mps').
        dtype (torch.dtype): Data type for tensors (default: torch.float16).
        n (int): Number of stocks / state dimension.
        process_noise (float): Standard deviation of process noise added in prediction step.
        A (torch.Tensor): State transition matrix.
        B (torch.Tensor): Control input or bias vector.
        Q (torch.Tensor): Process noise covariance matrix.
        R (float): Measurement noise variance.
        w (torch.Tensor): Current estimated weights vector.
        ucw (torch.Tensor): Unconstrained weights vector (initial weights copy).
        wCov (torch.Tensor): Covariance matrix of state estimate uncertainty.
        I (torch.Tensor): Identity matrix of size n x n.
        indusbias (torch.Tensor): Industry bias matrix (currently zeros).
        weightmin (float): Minimum allowed sum of weights (constraint).
        weightmax (float): Maximum allowed sum of weights (constraint).
        investtype (int or str): Investment type parameter controlling penalty in update.

    Args:
        A (np.ndarray or array-like): State transition matrix.
        B (np.ndarray or array-like): Control input or bias vector.
        w0 (np.ndarray or array-like): Initial weights vector.
        wCov (np.ndarray or array-like): Initial covariance matrix of weights.
        Q (float or np.ndarray): Process noise covariance scale or matrix.
        weightmin (float, optional): Minimum allowed sum of weights. Default 0.75.
        weightmax (float, optional): Maximum allowed sum of weights. Default 0.95.
        process_noise (float, optional): Standard deviation for process noise. Default 0.0001.
        investtype (int or str, optional): Investment type identifier for update behavior. Default 7.
        measurement_noise (float, optional): Measurement noise variance. Default 0.001.
        device (str or torch.device, optional): Device for computation. Default selects automatically.
        dtype (torch.dtype, optional): Data type for tensors. Default torch.float16.
    
    """
    def __init__(self, A, B, w0, wCov,Q,weightmin=0.75,weightmax=0.95,
                process_noise=0.0001, investtype =7, chase_index=0, adaptive_noise=True,
                window_size=10, measurement_noise=0.001, device=None, dtype=torch.float32):
        
        self.device = device or ('mps' if torch.backends.mps.is_built() and torch.backends.mps.is_available() else 'cpu')
        self.dtype = dtype
        self.n = w0.shape[0]
        self.process_noise = process_noise
        if self.process_noise ==0:
            self.process_noise = 0.0003
        print("process noise", self.process_noise)
        self.A = torch.tensor(A, device=self.device, dtype=self.dtype)
        self.a = torch.zeros(self.n, device=self.device, dtype=self.dtype)
        self.B = torch.tensor(B, device=self.device, dtype=self.dtype)
        # self.Q = torch.diag(torch.normal(0, self.process_noise, (self.n,), device=self.device, dtype=self.dtype))
        self.Q=torch.tensor(Q, device=self.device, dtype=self.dtype)
        self.R = measurement_noise
        self.w = torch.tensor(w0, device=self.device, dtype=self.dtype)
        self.ucw = torch.tensor(w0, device=self.device, dtype=self.dtype)
        self.wCov = torch.tensor(wCov, device=self.device, dtype=self.dtype)
        self.I = torch.eye(self.n, device=self.device, dtype=self.dtype)
        self.weightmin = weightmin
        self.weightmax = weightmax


    def predict(self):
        """
        Perform the prediction step of the Kalman filter.

        Updates the internal state estimate (`self.w`) by adding process noise,
        and updates the state covariance matrix (`self.wCov`) to account for
        increased uncertainty due to process noise.

        Returns:
            np.ndarray: Predicted state vector (weights) as a NumPy array.

        Notes:
            - Adds random Gaussian noise with standard deviation scaled by `process_noise`.
            - The process noise covariance `self.Q` and an optional industry bias term 
              are added to the covariance matrix.
            - The predicted state and covariance represent the prior before seeing new measurements.
        """
        self.B = torch.normal(mean=0, std=self.process_noise, size=(self.n,), device=self.device, dtype= self.dtype)
        self.w = self.w + self.B
        self.wCov = self.wCov + self.Q
        return self.w.cpu().numpy()  # Return to CPU numpy array

    def update(self, pct_changes, growth):

        """
        Perform the update step of the Kalman filter for fund weight estimation.

        Args:
            pct_changes (array-like): 1D array or tensor of percent changes in stock prices 
                for the current day (shape: 1 x num_stocks).
            growth (float or array-like): Observed growth (RATIOINNV) of the fund on that day.

        Returns:
            np.ndarray: Updated estimated weights vector after projection to constraints.

        Description:
            This method updates the internal estimate of fund weights (`self.w`) using 
            the Kalman gain computed from the covariance matrix `self.wCov`, the percent 
            price changes `pct_changes`, and the observed growth `growth`. It incorporates
            a penalty term based on investment type and change in percent changes to 
            stabilize the update. The covariance matrix is updated accordingly.

            After the standard Kalman update, the method checks if the weights meet the 
            sum and positivity constraints. If not, it performs a projection step onto 
            a simplex defined by the weight sum bounds (`weightmin` and `weightmax`) to 
            ensure the weights are feasible.

        Notes:
            - The method internally handles numerical stability for matrix inversion.
            - Uses a small epsilon and noise to avoid singularities.
            - Clamps the Kalman gain to prevent extreme updates.
            - Keeps track of the last percent changes to apply a penalty.
        """

        # Convert to tensor on device if needed
        pct_changes = torch.tensor(pct_changes, device=self.device, dtype=self.dtype)
        growth = torch.tensor(growth, device=self.device, dtype=self.dtype)

        epsilon = 1e-7
        S = pct_changes @ self.wCov @ pct_changes.T + epsilon * torch.eye(1, 
           device=self.device, dtype=self.dtype)+torch.normal(mean=0, std=self.R, size=(1,), device=self.device, dtype=self.dtype)
        if torch.allclose(S, torch.zeros_like(S,device=self.device, dtype=self.dtype), atol=1e-7):
            # S is very close to 0
            S_inv = torch.zeros_like(S,device=self.device, dtype=self.dtype)  # Explicitly set to zero
        # Handle singular S
        else:
            if torch.isclose(torch.linalg.det(S.cpu().to(torch.float32)), torch.tensor(0., device='cpu')):
                S_inv = torch.linalg.pinv(S.to(torch.float32))+ epsilon * torch.eye(S.size(0), device=S.device, dtype=S.dtype)
            else:
                S_inv = torch.linalg.inv(S.to(torch.float32))+ epsilon * torch.eye(S.size(0), device=S.device, dtype=S.dtype)

        S_inv = S_inv.to(self.dtype)
        if S_inv.ndimension() == 0:
            S_inv = torch.tensor(0.0) 

        K = self.wCov @ pct_changes.T @ S_inv
        K = torch.nan_to_num(K, nan=0.0, posinf=1, neginf=-1) 

        diff = growth - (pct_changes @ self.w)
        print("diff", diff)
        self.w = self.w + K @ (growth - diff)

        self.wCov = (self.I - K @ pct_changes) @ self.wCov
        self.last_pct_changes = pct_changes

        if (torch.sum(self.w) > self.weightmin and torch.sum(self.w) < self.weightmax and torch.all(self.w > 0)):
            return self.w.cpu().numpy()

        curbest = 10000000000
        tempw = self.w.cpu().numpy()

        # projection to ensure weights follow >=0, and sum to 1
        for i in range(1,20):
            a= self.project(tempw, self.weightmin+(self.weightmax-self.weightmin)/i)
            if np.mean((a - tempw)**2) < curbest:
                curbest = np.average(a-tempw)
                tempw = a
        self.w = torch.tensor(tempw, device=self.device, dtype=self.dtype)
        return tempw


    def project(self, v, weightsum):
        """
        Projects a vector `v` onto the positive simplex using a randomized version 
        of Duchi et al.'s algorithm.

        The projection solves the following optimization problem:
            minimize_w  ||w - v||_2^2
            subject to  w_i >= 0,  sum_i w_i = weightsum

        Parameters:
        ----------
        v : np.ndarray
            Input 1D vector to be projected.
        weightsum : float
            The total sum that the projected vector should satisfy (e.g., 1.0 for 
            normalized weights). Must be finite and non-NaN.

        Returns:
        -------
        projected : np.ndarray
            The projected vector lying in the positive simplex of specified weight.

        Raises:
        ------
        ValueError
            If input vector `v` or `weightsum` contains NaN or infinite values.
        """
                
        if np.any(np.isnan(v)) or np.isnan(weightsum):
            raise ValueError("Input contains NaN values.")
        if np.any(np.isinf(v)) or np.isinf(weightsum):
            raise ValueError("Input contains infinite values.")
        
        projected = np.zeros_like(v)
        U = np.arange(len(v))
        s, rho = 0.0, 0.0
        
        while len(U) > 0:
            k = np.random.choice(U)
            G = U[v[U] >= v[k]]
            L = U[v[U] < v[k]]
            delta_s = np.sum(v[G])
            delta_rho = len(G)
            
            if (s + delta_s) - (rho + delta_rho) * v[k] < weightsum:
                s += delta_s
                rho += delta_rho
                U = L
            else:
                U = G[G != k]
        
        theta = (s - weightsum) / rho if rho != 0 else 0
        projected = np.maximum(v - theta, 0)
        return projected
