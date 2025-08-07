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
    ind_1 = -1
    layers = [1,10, 10]
    act_func = [tf.tanh, tf.tanh]
    opt_options = {'disp': None,'maxcor': 5000, 'ftol': 1e-16,
                'gtol': 1e-6, 'maxfun':  50000, 'maxiter': 1200,
                'iprint': 10000,'maxls': 5000}

    t_train = t[:ind_1]
    y_train = y_t[:ind_1]
    PINN = TV_VAR_main(layers, lags_r, t_train.reshape(-1,1), 
                                    y_train, act_func, opt_options, loss_show=show_loss)
    PINN.main()
    pred_step = 1
    TV_VAR_pred = PINN.predict(t[ind_1], t[1]-t[0], y_train[-lags_r:], pred_step)

    temp_pred = PINN.predict(t[0], t[1]-t[0], y_train[:lags_r], len(t))
    
    GAM_pred_md = Time_Varying_Vector_Autoregressive.TV_VAR_GAM(lags_r, y_train, t_train)
    GAM_pred = GAM_pred_md.GAM_main(pred_step)
    OKS_pred_md = Time_Varying_Vector_Autoregressive.TV_VAR_OKS(lags_r, y_train, t_train)
    OKS_pred = OKS_pred_md.OKS_main(pred_step)

    VAR_pred = Time_Varying_Vector_Autoregressive.TV_VAR_trad(lags_r, y_train, t_train)
    trad_VAR = VAR_pred.VAR_main(pred_step)
    
    return [np.array(TV_VAR_pred).reshape(-1,),
            np.array(GAM_pred).reshape(-1,),
            np.array(OKS_pred).reshape(-1,),
            np.array(trad_VAR).reshape(-1,),
            y_t[ind_1:].reshape(-1,)]

def results_print(out_one, out_target):
    for i in range(4):
        print(np.abs(out_one[i] - out_target[i]))

real_data = pd.read_csv('real_world.csv')
real_data.groupby('Unnamed: 1').count()
DC_data = real_data[real_data['Unnamed: 1']=='DC']
MD_data = real_data[real_data['Unnamed: 1']=='MD']
VA_data = real_data[real_data['Unnamed: 1']=='VA']

r = 1
y_t = DC_data.iloc[:, 2:].to_numpy()
t = np.linspace(0, 1, len(y_t))
out_one = one_res(r, t, y_t, show_loss=False)
results_print(out_one[0], out_one[-1])
results_print(out_one[1], out_one[-1])
results_print(out_one[2], out_one[-1])
results_print(out_one[3], out_one[-1])


y_t = MD_data.iloc[:, 2:].to_numpy()
t = np.linspace(0, 1, len(y_t))
out_one = one_res(r, t, y_t, show_loss=False)
results_print(out_one[0], out_one[-1])
results_print(out_one[1], out_one[-1])
results_print(out_one[2], out_one[-1])
results_print(out_one[3], out_one[-1])

y_t = VA_data.iloc[:, 2:].to_numpy()
t = np.linspace(0, 1, len(y_t))
out_one = one_res(r, t, y_t, show_loss=False)
results_print(out_one[0], out_one[-1])
results_print(out_one[1], out_one[-1])
results_print(out_one[2], out_one[-1])
results_print(out_one[3], out_one[-1])

r = 2
y_t = DC_data.iloc[:, 2:].to_numpy()
t = np.linspace(0, 1, len(y_t))
out_one = one_res(r, t, y_t, show_loss=False)
results_print(out_one[0], out_one[-1])
results_print(out_one[1], out_one[-1])
results_print(out_one[2], out_one[-1])
results_print(out_one[3], out_one[-1])


y_t = MD_data.iloc[:, 2:].to_numpy()
t = np.linspace(0, 1, len(y_t))
out_one = one_res(r, t, y_t, show_loss=False)
results_print(out_one[0], out_one[-1])
results_print(out_one[1], out_one[-1])
results_print(out_one[2], out_one[-1])
results_print(out_one[3], out_one[-1])

y_t = VA_data.iloc[:, 2:].to_numpy()
t = np.linspace(0, 1, len(y_t))
out_one = one_res(r, t, y_t, show_loss=False)
results_print(out_one[0], out_one[-1])
results_print(out_one[1], out_one[-1])
results_print(out_one[2], out_one[-1])
results_print(out_one[3], out_one[-1])