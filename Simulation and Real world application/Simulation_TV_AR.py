from statsmodels.tsa.ar_model import AutoReg
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from PINN_TV_AR import TV_AR_Sequentialmodel
from tqdm import tqdm
import tensorflow as tf
import warnings
warnings.filterwarnings("ignore")
from sklearn.metrics import mean_absolute_error 
# Cite from Journal: Jia, Z.; Li, W.; Jiang, Y.; Liu, X. The Use of Minimization Solvers for Optimizing 
# Time-Varying Autoregressive Models and Their Applications in Finance. Mathematics 2025, 13. https://doi.org/10.3390/math13142230.
import Time_Varying_Vector_Autoregressive

def g_fun(A, t):
    # Changing her for switch Scenario 1 to 2
    t = 1-t
    t = -t/(1+np.exp(-10*(-(t-0.5))))
    # t = (t-0.5)**2
    return A+t

def y_t_generate(y_0, t, A0):
    eps_t = np.random.normal(0, 1, size=1)
    y_t = np.array([y_0])
    A_temp_1 = []
    for i,j in enumerate(t[1:]):
        eps_t = 0.05*np.random.normal(0, 1, size=1)
        A1 = g_fun(A0, j)
        A_temp_1.append(A1)
        y_t_next = y_t[-1]*A1 + (j-0.5) + eps_t
        y_t = np.concatenate([y_t, y_t_next.reshape(1,-1)], axis=0)
    return y_t

def TV_AR_predict(model, pred_step, current_time, t_h, current_y):
    current_y = np.concatenate([[1], current_y.reshape(-1,)])
    pred_res = []
    for i in range(pred_step):
        coef = model.evaluate(current_time.reshape(-1,1))
        current_res = np.array(tf.reduce_sum(current_y * coef))
        pred_res.append(current_res)
        current_y = np.concatenate([[1], current_y[2:].reshape(-1,)])
        current_y = np.concatenate([current_y, current_res.reshape(-1,)])
        current_time = current_time + t_h
    return pred_res

def one_res(lags_r, t, y_t, show_loss=True):
    ind_1 = -5
    layers = [1,10, 10]
    act_func = [tf.tanh, tf.tanh]
    opt_options = {'disp': None,'maxcor': 5000, 'ftol': 1e-16,
                'gtol': 1e-6, 'maxfun':  50000, 'maxiter': 800,
                'iprint': 10000,'maxls': 5000}

    t_train = t[:ind_1]
    y_train = y_t[:ind_1]
    temp_class = TV_AR_Sequentialmodel(layers, lags_r, t_train.reshape(-1,1), 
                                                    y_train, act_func,
                                                    opt_options,
                                                    min_method = 'l-bfgs-b', show_loss=show_loss)
    temp_class.train_main()

    pred_step = 2
    TV_AR_pred = TV_AR_predict(temp_class, pred_step, t[ind_1], t[1]-t[0], y_train[-lags_r:])
    trad_AR = AutoReg(y_train, lags = [lags_r]).fit()
    trad_pred = trad_AR.predict(start = len(y_train), end = len(y_train) + pred_step)

    GAM_pred = Time_Varying_Vector_Autoregressive.TV_VAR_GAM(lags_r, y_train, t_train)
    OKS_pred = Time_Varying_Vector_Autoregressive.TV_VAR_OKS(lags_r, y_train, t_train)

    return [np.array(TV_AR_pred)[:pred_step].reshape(-1,),
            np.array(GAM_pred.GAM_main(pred_step)).reshape(-1,),
            np.array(OKS_pred.OKS_main(pred_step)).reshape(-1,),
            np.array(trad_pred)[:pred_step].reshape(-1,),
            y_t[ind_1:ind_1+pred_step].reshape(-1,)]

# Scenario 1 & 2: sometimes the neural network might stop learning (due to the bad initial value and gradients vanishing), 
# break the for loop, and run the simulation one by one.
TV_AR_df = pd.DataFrame(columns=['PINN-H1','PINN-H2', 'GAM-H1','GAM-H2', 'OKS-H1','OKS-H2', 'AR-H1','AR-H2','True-H1','True-H2', 'r'])
for _ in tqdm(range(50)):
    t = np.linspace(0,1,210)
    A1_fixed = np.random.uniform(0.1,1,1)
    y_0 = np.random.uniform(-10,10,1)
    y_t = y_t_generate(y_0, t, A1_fixed)[10:]
    t = t[:-10]
    for r in range([1,2]):
        out_one = one_res(r, t, y_t, show_loss=False)
        out_one = list(np.array(out_one).reshape(-1,))
        out_one.append(r)
        # TV_AR_df.loc[0] = out_one
        TV_AR_df.loc[len(TV_AR_df)+1] = out_one
MAE_PINN, MAE_GAM, MAE_OKS, MAE_trad = [], [], [], []
for i in range(len(TV_AR_df)):
    MAE_PINN.append(np.abs(TV_AR_df.iloc[i,0] - TV_AR_df.iloc[i,-3]))
    MAE_GAM.append(np.abs(TV_AR_df.iloc[i,2] - TV_AR_df.iloc[i,-3]))
    MAE_OKS.append(np.abs(TV_AR_df.iloc[i,4] - TV_AR_df.iloc[i,-3]))
    MAE_trad.append(np.abs(TV_AR_df.iloc[i,6] - TV_AR_df.iloc[i,-3]))

print(np.mean(MAE_PINN))
print(np.mean(MAE_GAM))
print(np.mean(MAE_OKS))

print(np.mean(MAE_trad))
