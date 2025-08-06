import numpy as np
import tensorflow as tf
from scipy.optimize import minimize

class TV_VAR_one_index_Sequentialmodel(tf.Module): 
    def __init__(self, NN_layers, lags_r, t_list, series_data, activ_fun_list, opt_options, pred_index, 
                 min_method = 'L-BFGS-B', loss_show=False):
        # Weights and biases
        self.W = []  
        self.lags_r = lags_r
        self.series = series_data
        self.series_dimension = series_data.shape[1]
        self.t_list = t_list[lags_r:]
        TV_VAR_out_dimen = lags_r*self.series_dimension+1

        self.layers = NN_layers.copy()
        self.layers.append(TV_VAR_out_dimen)
        self.layers_len = len(self.layers)
        self.activation_function = activ_fun_list
        self.opt_options = opt_options
        self.min_method = min_method
        self.pred_index = pred_index
        self.loss_show = loss_show
        
        # initial the neural network layer
        for i in range(len(self.layers)-1):
            input_dim = self.layers[i]
            output_dim = self.layers[i+1]
            # Xavier standard deviation 
            std_dv = np.sqrt((2.0/(input_dim + output_dim)))
            w = tf.random.normal([input_dim, output_dim], dtype = 'float64') * std_dv
            w = tf.Variable(w, trainable=True, name = 'w' + str(i+1))
            b = tf.Variable(tf.cast(tf.zeros([output_dim]), dtype = 'float64'), 
                            trainable = True, name = 'b' + str(i+1))
            self.W.append(w)
            self.W.append(b)

    
    def evaluate(self, x):
        # where z = matrix.dot(X_sc , w) + b
        for i in range(self.layers_len-2):
            # For each layer, the output is tanh(Wx + b)
            z = tf.add(tf.matmul(x, self.W[2*i]), self.W[2*i+1])
            i_act_func = self.activation_function[i]
            x = i_act_func(z)

        # For regression, no activation to last layer
        x = tf.add(tf.matmul(x, self.W[-2]), self.W[-1]) 
        return x
    
    def get_weights(self):
        parameters_1d = [] 
        for i in range (self.layers_len-1):
            w_1d = tf.reshape(self.W[2*i],[-1]) 
            b_1d = tf.reshape(self.W[2*i+1],[-1]) 
            parameters_1d = tf.concat([parameters_1d, w_1d], 0) 
            parameters_1d = tf.concat([parameters_1d, b_1d], 0) 
        return parameters_1d
        
    def set_weights(self, parameters):
        for i in range (self.layers_len-1):
            shape_w = tf.shape(self.W[2*i]).numpy() 
            size_w = tf.size(self.W[2*i]).numpy() 
            pick_w = parameters[0:size_w] 
            self.W[2*i].assign(tf.reshape(pick_w,shape_w)) 
            parameters = np.delete(parameters,np.arange(size_w),0) 
            shape_b = tf.shape(self.W[2*i+1]).numpy() 
            size_b = tf.size(self.W[2*i+1]).numpy()  
            pick_b = parameters[0:size_b]
            self.W[2*i+1].assign(tf.reshape(pick_b,shape_b)) 
            parameters = np.delete(parameters,np.arange(size_b),0) 
    
    def TV_VAR_lagged(self, y_t):
        y_out = []
        for i in range(len(y_t) - self.lags_r):
            y_temp = np.concatenate([[1], y_t[i: self.lags_r+i, :].reshape(-1,)])
            y_out.append(y_temp)
        return np.array(y_out)

    # The TV-VAR loss (one row version)
    def TV_VAR_loss(self, x, y_t):
        left = y_t[self.lags_r:, self.pred_index].reshape(-1,)
        right = self.TV_VAR_lagged(y_t)
        g = tf.Variable(x, dtype = 'float64', trainable = False)
        TV_VAR_coef = self.evaluate(g)
        right = tf.reduce_sum(TV_VAR_coef * right, axis=1)
        return tf.reduce_mean(tf.square(left - right))
    
    # Gradient descent
    def optimizerfunc(self, parameters):
        self.set_weights(parameters)
        with tf.GradientTape() as tape:
            tape.watch(self.trainable_variables)
            loss_val = self.TV_VAR_loss(self.t_list, self.series)
        # Derivate on each parameters
        grads = tape.gradient(loss_val,self.trainable_variables)
        del tape
        
        grads_1d = [ ]
        for i in range (len(self.layers)-1):
            grads_w_1d = tf.reshape(grads[2*i],[-1])
            grads_b_1d = tf.reshape(grads[2*i+1],[-1])
            grads_1d = tf.concat([grads_1d, grads_w_1d], 0)
            grads_1d = tf.concat([grads_1d, grads_b_1d], 0)
        return loss_val.numpy(), grads_1d.numpy()
    
    def optimizer_callback(self, parameters):  
        loss_value= self.TV_VAR_loss(self.t_list, self.series)
        if self.loss_show == True:
            tf.print(loss_value)
    
    def train_main(self):
        init_params = self.get_weights().numpy()
        target_weitghts = minimize(fun = self.optimizerfunc, 
                                  x0 = init_params, 
                                  args=(), 
                                  method=self.min_method, 
                                  # The objective function returns both the function value and gradient.
                                  jac= True,
                                  callback = self.optimizer_callback,
                                  # Add the constraints in TV-VAR model 
                                  options = self.opt_options)
        self.set_weights(target_weitghts.x)
    
class TV_VAR_main():
    def __init__(self, layers, lags_r, t_list, series_data, activ_fun_list, opt_options, 
                 min_method = 'L-BFGS-B', loss_show=False):
        # Weights and biases
        self.W = []  
        self.lags_r = lags_r
        self.series = series_data
        self.t_list = t_list
        self.layers = layers
        self.activation_function = activ_fun_list
        self.opt_options = opt_options
        self.min_method = min_method
        self.TV_VAR_class = []
        self.loss_show = loss_show

    def predict(self, current_time, time_h, pred_data, pred_step):
        pred_result = []
        pred_data = pred_data.reshape(-1,)
        for _ in range(pred_step):
            right = np.concatenate([np.array([1]), pred_data])
            temp_predict = []
            for PINN_one in self.TV_VAR_class:
                TV_AR_coef = PINN_one.evaluate(current_time.reshape(-1,1))
                pred_res = tf.matmul(TV_AR_coef, right.reshape(-1,1))
                temp_predict.append(pred_res)
            temp_predict = np.array(temp_predict)
            pred_data = np.concatenate([right[1+len(self.TV_VAR_class):], temp_predict.reshape(-1,)])
            current_time = current_time + time_h
            pred_result.append(temp_predict.reshape(-1,))
        return pred_result
    
    def main(self):
        for i in range(self.series.shape[1]):
            temp_class = TV_VAR_one_index_Sequentialmodel(self.layers, self.lags_r, self.t_list, 
                                                          self.series, self.activation_function,
                                                          self.opt_options, i,
                                                          min_method = self.min_method,
                                                          loss_show=self.loss_show)
            temp_class.train_main()
            self.TV_VAR_class.append(temp_class)
