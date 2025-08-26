import numpy as np
import pandas as pd
# from kalmanfilter import KalmanFilter
from utils import l2percerror, covar_lagged
import sklearn as sk
from kalmanfiltergpu import KalmanFilter
import torch
# from sentimentprocess.sentimentmodel import SentimentModel

# 开始日期
teststartdate = pd.to_datetime("2023-12-31")
# Load data

# 行业总产值 
industrytotalvaldf = pd.read_csv("/industrytotalval.csv")
industrytotalvaldf["TRADINGDAY"] = pd.to_datetime(industrytotalvaldf["TRADINGDAY"])

# 每一个基金的收益
netvaluedf = pd.read_csv("/netvalue.csv",dtype={"SECUCODE": str})
netvaluedf["ENDDATE"] = pd.to_datetime(netvaluedf["ENDDATE"] )

# 每一个基金总共权重
funtotalwdf = pd.read_csv('/fundtotalw.csv',dtype={"SECUCODE": str})
funtotalwdf["REPORTDATE"] = pd.to_datetime(funtotalwdf["REPORTDATE"] )
funtotalwdf= funtotalwdf.sort_values(by='REPORTDATE')

# 行业上的 portfolio weights
industryportdf = pd.read_csv('/industryport.csv', dtype = {"FIRSTINDUSTRYNAME":str, "SECUCODE":str})
industryportdf["ENDDATE"] = pd.to_datetime(industryportdf["ENDDATE"] )

# Find dates where information is available
# print("startdate", portfoliodf["ENDDATE"].unique())
stockpricedates = pd.unique(industrytotalvaldf["TRADINGDAY"])
netvaluedates = netvaluedf.loc[(netvaluedf['NVDAILYGROWTHRATE'].notna()), 'ENDDATE'].unique()
common_dates = np.intersect1d(stockpricedates, netvaluedates)
sorteddates = pd.DataFrame({"date": common_dates}).sort_values(by="date")
sorteddates = sorteddates[(pd.to_datetime(sorteddates['date']) > pd.to_datetime(teststartdate))]

###  Initialize variables
num_industries = len(pd.unique(industrytotalvaldf["FIRSTINDUSTRYNAME"]))
num_funds = len(pd.unique(industryportdf["FUNSECUCODE"]))
fund_codes = pd.unique(industryportdf["FUNSECUCODE"])

# Create dictionaries
industry_to_index = {code: i for i, code in enumerate(pd.unique(industrytotalvaldf["FIRSTINDUSTRYNAME"]))}
fund_to_index = {code: i for i, code in enumerate(pd.unique(netvaluedf["SECUCODE"]))}

x = industryportdf.loc[pd.to_datetime(industryportdf["ENDDATE"]) == teststartdate, ["FIRSTINDUSTRYNAME", "RATIOINNV"]]

w0 = np.zeros(num_industries, dtype=np.float32)
idx = x["FIRSTINDUSTRYNAME"].map(industry_to_index).values
valid_mask = ~np.isnan(idx)
ratio_values = np.array(x["RATIOINNV"].values[valid_mask], dtype=np.float32)
w0[idx[valid_mask].astype(int)] = ratio_values

# Initialize Kalman filter 
A = np.eye(num_industries, dtype=np.float32)
print("calculating covariance...")
w0cov = covar_lagged(industryportdf[(industryportdf["ENDDATE"] < teststartdate)],industry_to_index)
wvaravg = np.average(np.abs(np.diag(w0cov)))
diagonal_elements = np.diag(w0cov).copy()

Q = diagonal_elements
B = np.random.normal(0,0,  num_industries).astype(np.float32)
wsumvar = funtotalwdf.loc[funtotalwdf["REPORTDATE"] <teststartdate, "RINOFSTOCK"].var()
wsum_min = np.sum(w0)-np.sqrt(wsumvar)
wsum_max = min(np.sum(w0)+np.sqrt(wsumvar),1)

kalman_filters = {}

kalman = KalmanFilter(A, B, w0, w0cov,Q,wsum_min, wsum_max,np.sqrt(wvaravg)/10)

# Main processing loop
accarray = []
olddate = teststartdate

# H=percentage change in price or value
H = np.zeros((num_funds, num_industries), dtype=np.float16)
count =1
for row in sorteddates.itertuples():
    date = row.date
    
    print("date", date)
    # Get price data
    indusvaluedf = industrytotalvaldf.loc[industrytotalvaldf["TRADINGDAY"] == date, ["SECUCODE", "VALUE"]]
    datenetvaldf = netvaluedf.loc[(netvaluedf["ENDDATE"] == date), ["SECUCODE", "NVDAILYGROWTHRATE"]]

    # Construct pctchange matrix (same for all funds)
    oldH = H.copy()
    stock_indices = indusvaluedf['FIRSTINDUSTRYNAME'].map(industry_to_index).values
    valid_prices = ~indusvaluedf['VALUE'].isna()
    H[:, stock_indices[valid_prices]] = indusvaluedf.loc[valid_prices, 'VALUE'].values
    nonzero = (oldH != 0)
    pct_change = np.zeros_like(H)
    pct_change[nonzero] = (H[nonzero] - oldH[nonzero])/oldH[nonzero]

    # Prediction step 
    kalman.predict()

    # Prepare growth data
    growth = np.ones(num_funds, dtype=np.float32)
    fund_indices = datenetvaldf['SECUCODE'].map(fund_to_index).values
    valid_growth = ~datenetvaldf['NVDAILYGROWTHRATE'].isna()
    growth[fund_indices[valid_growth]] = datenetvaldf.loc[valid_growth, 'NVDAILYGROWTHRATE'].values

    # Update step
    w_updated = kalman.update(pct_change, growth)

    # check if it is time for a midyear report
    currentport = industryportdf.loc[
        (industryportdf["ENDDATE"] > olddate) & (industryportdf["ENDDATE"]<=  date) | 
        (industryportdf["ENDDATE"] == olddate),["FIRSTINDUSTRYNAME", "RATIOINNV", "REPORTTYPE"]]
    
    # ！！ 如果不需要用半年报数据或季报数据下面不重要
    if not currentport.empty and count >5:
        count =1
        print("date", date)
        print("updated weights", np.sum(w_updated))
        datefuntotalw = funtotalwdf.loc[(pd.to_datetime(funtotalwdf["REPORTDATE"]) > olddate) & (pd.to_datetime(funtotalwdf["REPORTDATE"]) <=  date) | 
            (funtotalwdf["REPORTDATE"] == olddate)]
        act_weightsum= float(datefuntotalw["RINOFSTOCK"].iloc[0])
        print("actual weights", act_weightsum)

        # Get portfolio weights
        actual_weights = np.zeros( num_industries, dtype=np.float32)
        unmapped_stocks = set(currentport["FIRSTINDUSTRYNAME"]) - set(industry_to_index.keys())
        idx = currentport["FIRSTINDUSTRYNAME"].map(industry_to_index).values

        valid_mask = ~np.isnan(idx)
        valid_indices = idx[valid_mask].astype(int)
        ratio_values = np.array(currentport["RATIOINNV"].values[valid_mask], dtype=np.float32)
        actual_weights[valid_indices] = ratio_values

        # Convert kalman.w to numpy on CPU once at start
        kalman_w_np = kalman.w.cpu().numpy()
        currentport.loc[valid_mask, "FULLKALMAN_RATIOINNV"] = kalman_w_np[valid_indices]

        if currentport["REPORTTYPE"].iloc[0] == 5 or currentport["REPORTTYPE"].iloc[0] == 6:
            # full year/half year report
            acc = l2percerror(actual_weights, kalman_w_np)
            accarray.append(acc)
            kalman.wCov= torch.tensor(w0cov,device=kalman.device, dtype=kalman.dtype)
            kalman.weightmax = np.sum(kalman_w_np)+np.sqrt(wsumvar)
            kalman.weightmin = min(np.sum(kalman_w_np)-np.sqrt(wsumvar),1)
            print("max:", kalman.weightmax, "min", kalman.weightmin)
            
        else:
            acc = l2percerror(actual_weights[valid_indices], kalman_w_np[valid_indices])
            kalman.w[valid_indices] = actual_weights[valid_indices]
            
            # Write back to kalman.w tensor at the end
        kalman.w = torch.tensor(actual_weights, device=kalman.device, dtype=kalman.dtype)  # convert back to tensor

        print("accuracy", acc)
        
        kalman.A= torch.eye(num_industries,device=kalman.device, dtype=kalman.dtype)
    
    olddate = date
    count += 1

print(" accuracy", accarray)