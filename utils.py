import numpy as np
import pandas as pd
import torch
import statsmodels.api as sm
import matplotlib.pyplot as plt
from scipy import stats
        
def cosine_error(actual, predicted):
    """
    Compute the cosine similarity between two vectors.

    Args:
        actual (np.ndarray): Actual values vector.
        predicted (np.ndarray): Predicted values vector.

    Returns:
        float: Cosine similarity score between -1 and 1.
    """
    actual = actual.flatten()
    predicted = predicted.flatten()
    dot_product = np.dot(actual, predicted)
    norm_a = np.linalg.norm(actual)
    norm_b = np.linalg.norm(predicted)
    cosine_sim = dot_product / (norm_a * norm_b)
    return  cosine_sim

def top_k(arr, k=200):
    """
    Return array with only the top k largest elements retained; others set to zero.

    Args:
        arr (np.ndarray or torch.Tensor): Input 1D array or tensor.
        k (int): Number of top elements to keep.

    Returns:
        Same type as input, with elements below the k-th largest zeroed out.
    """
    if hasattr(arr, 'numel'):  # PyTorch tensor
        size = arr.numel()
    elif hasattr(arr, 'size'):  # NumPy array
        size = arr.size
    else:
        size = len(arr)  # list

    if size <= k:
        return arr.copy()
    
    flat = arr.flatten()
    threshold = np.partition(flat, -k)[-k]
    result = arr.copy()
    result[result < threshold] = 0
    return result

def l2percerror(actual,predicted):
    '''actual: np nd array 
    predicted: np nd array'''
    actual= actual.flatten()
    predicted = predicted.flatten()
    res = np.sum((actual-predicted)**2)
    tot = np.sum((actual-np.average(actual))**2)
    return 1-res/tot

def covar_lagged(df, stock_to_index,date_col = 'ENDDATE', stock_col= 'STOCKSECUCODE', values='RATIOINNV', lag=1):
    '''
    Compute lagged covariance matrix of stock prices or returns.
    
    Args:
        portfoliodf: DataFrame with columns ['ENDDATE', 'STOCKSECUCODE', 'RATIOINNV']
        stock_to_index: dict mapping stock codes to matrix indices
        lag: time lag (in rows/days) to use in covariance computation
    
    Returns:
        A NumPy array representing lagged covariance matrix
    '''
    # Ensure time order
    df = df.drop_duplicates(subset=[date_col, stock_col], keep='last')
    df = df.sort_values(by=date_col)

    # Pivot: rows = dates, cols = stocks
    price_pivot = df.pivot(index=date_col, columns=stock_col, values=values)
    price_pivot.fillna(method= 'ffill', inplace=True)

    # Shift to compute lagged covariance
    current = price_pivot.iloc[lag:].to_numpy()
    lagged = price_pivot.iloc[:-lag].to_numpy()

    # Compute lagged covariance
    n = current.shape[1]
    lagged_cov = np.zeros((n, n))

    for i in range(n):
        for j in range(n):
            x = current[:, i]
            y = lagged[:, j]
            std_x = np.std(x,ddof=0)
            std_y = np.std(y,ddof=0)

            if np.isnan(std_x) or np.isnan(std_y) or std_x == 0 or std_y == 0:
                lagged_cov[i, j] = 0.0 
            else:
                lagged_cov[i, j] = np.cov(x, y)[0, 1]

    # Map columns back to index positions
    stock_codes = list(price_pivot.columns)

    aligned_cov = pd.DataFrame(lagged_cov, index=stock_codes, columns=stock_codes).fillna(0)
    aligned_cov = aligned_cov.reindex(index=stock_to_index.keys(), columns=stock_to_index.keys()).fillna(0)
    aligned_cov.index = [stock_to_index[secu] for secu in aligned_cov.index]
    aligned_cov.columns = [stock_to_index[secu] for secu in aligned_cov.columns]
    aligned_cov.sort_index(axis=0, inplace=True)
    aligned_cov.sort_index(axis=1, inplace=True)
    return aligned_cov.to_numpy()


