
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from PINN_TV_VAR import TV_VAR_main
from tqdm import tqdm
import tensorflow as tf
from sklearn.metrics import mean_absolute_error 
import warnings
warnings.filterwarnings("ignore")
# Cite from Journal: Jia, Z.; Li, W.; Jiang, Y.; Liu, X. The Use of Minimization Solvers for Optimizing 
# Time-Varying Autoregressive Models and Their Applications in Finance. Mathematics 2025, 13. https://doi.org/10.3390/math13142230.
import Time_Varying_Vector_Autoregressive

def one_res(lags_r, t, y_t, show_loss=True):
    ind_1 = -10
    layers = [1,10,10]
    act_func = [tf.tanh, tf.tanh]
    opt_options = {'disp': None,'maxcor': 5000, 'ftol': 1e-16,
                'gtol': 1e-6, 'maxfun':  50000, 'maxiter': 800,
                'iprint': 10000,'maxls': 5000}

    t_train = t[:ind_1]
    y_train = y_t[:ind_1]
    PINN = TV_VAR_main(layers, lags_r, t_train.reshape(-1,1), 
                                    y_train, act_func, opt_options, loss_show=show_loss)
    PINN.main()
    pred_step = 2
    TV_VAR_pred = PINN.predict(t[ind_1], t[1]-t[0], y_train[-lags_r:], pred_step)
    GAM_pred_md = Time_Varying_Vector_Autoregressive.TV_VAR_GAM(lags_r, y_train, t_train)
    GAM_pred = GAM_pred_md.GAM_main(2)
    OKS_pred_md = Time_Varying_Vector_Autoregressive.TV_VAR_OKS(lags_r, y_train, t_train)
    OKS_pred = OKS_pred_md.OKS_main(2)

    VAR_pred = Time_Varying_Vector_Autoregressive.TV_VAR_trad(lags_r, y_train, t_train)
    trad_VAR = VAR_pred.VAR_main(pred_step)
    
    return [np.array(TV_VAR_pred).reshape(-1,),
            np.array(GAM_pred).reshape(-1,),
            np.array(OKS_pred).reshape(-1,),
            np.array(trad_VAR).reshape(-1,),
            y_t[ind_1:ind_1+pred_step].reshape(-1,)]


def g_fun(A, t):
    # Changing her for switch Scenario 3 to 4
    out = A +1/(1+np.exp(-10*(-(t-0.5))))
    # out = A + (t-0.5)**2
    out[:,-1] = 1-np.sum(out[:, :-1], axis=1)
    return out

def y_t_generate(y_0, t, A0):
    y_t = np.array([y_0])
    A_temp_1 = []
    for i,j in enumerate(t[1:]):
        eps_t = 0.1*np.random.normal(0, 1, size=y_0.shape)
        A1 = g_fun(A0, j)
        A_temp_1.append(A1[0,0])
        y_t_next = y_t[-1].dot(A1) + eps_t
        y_t = np.concatenate([y_t, y_t_next.reshape(1,-1)], axis=0)
    return y_t

def one_res(lags_r, t, y_t, show_loss=True):
    ind_1 = -10
    layers = [1,10,10]
    act_func = [tf.tanh, tf.tanh]
    opt_options = {'disp': None,'maxcor': 5000, 'ftol': 1e-16,
                'gtol': 1e-6, 'maxfun':  50000, 'maxiter': 800,
                'iprint': 10000,'maxls': 5000}

    t_train = t[:ind_1]
    y_train = y_t[:ind_1]
    PINN = TV_VAR_main(layers, lags_r, t_train.reshape(-1,1), 
                                    y_train, act_func, opt_options, loss_show=show_loss)
    PINN.main()
    pred_step = 2
    TV_VAR_pred = PINN.predict(t[ind_1], t[1]-t[0], y_train[-lags_r:], pred_step)

    temp_pred = PINN.predict(t[0], t[1]-t[0], y_train[:lags_r], len(t))
    
    GAM_pred_md = Time_Varying_Vector_Autoregressive.TV_VAR_GAM(lags_r, y_train, t_train)
    GAM_pred = GAM_pred_md.GAM_main(2)
    OKS_pred_md = Time_Varying_Vector_Autoregressive.TV_VAR_OKS(lags_r, y_train, t_train)
    OKS_pred = OKS_pred_md.OKS_main(2)

    VAR_pred = Time_Varying_Vector_Autoregressive.TV_VAR_trad(lags_r, y_train, t_train)
    trad_VAR = VAR_pred.VAR_main(pred_step)
    
    return [np.array(TV_VAR_pred).reshape(-1,),
            np.array(GAM_pred).reshape(-1,),
            np.array(OKS_pred).reshape(-1,),
            np.array(trad_VAR).reshape(-1,),
            y_t[ind_1:ind_1+pred_step].reshape(-1,)]

# Scenario 3 & 4: sometimes the neural network might stop learning (due to the bad initial value and gradients vanishing), 
# break the for loop, and run the simulation one by one.
TV_VAR_df = pd.DataFrame(columns=['PINN-H1','PINN-H2', 'GAM-H1','GAM-H2', 'OKS-H1','OKS-H2', 'VAR-H1','VAR-H2','True-H1','True-H2', 'r'])
for _ in tqdm(range(50)):
    p = 2
    y_0 = np.random.uniform(-3,3,size=(p,))
    t = np.linspace(0,1,210)
    A0 = np.random.uniform(0,1,size=(p,p))
    A0 = A0/np.sum(A0,axis=1).reshape(-1,1)
    y_t = y_t_generate(y_0, t, A0)[10:]
    t = t[:-10]
    for r in range([1,2,3]):
        out_one = one_res(r, t, y_t, show_loss=False)
        out_one = list(np.array(out_one).reshape(-1,))
        out_temp = []
        for one in out_one:
            out_temp = out_temp + np.array_split(one, 2)
        out_temp.append(r)
        TV_VAR_df.loc[len(TV_VAR_df)+1] = out_temp

MAE_PINN, MAE_GAM, MAE_OKS, MAE_trad = [], [], [], []
for i in range(len(TV_VAR_df)):
    MAE_PINN.append(np.abs(TV_VAR_df.iloc[i,0] - TV_VAR_df.iloc[i,-3]))
    MAE_GAM.append(np.abs(TV_VAR_df.iloc[i,2] - TV_VAR_df.iloc[i,-3]))
    MAE_OKS.append(np.abs(TV_VAR_df.iloc[i,4] - TV_VAR_df.iloc[i,-3]))
    MAE_trad.append(np.abs(TV_VAR_df.iloc[i,6] - TV_VAR_df.iloc[i,-3]))

print(np.mean(MAE_PINN))
print(np.mean(MAE_GAM))
print(np.mean(MAE_OKS))
print(np.mean(MAE_trad))


