from tkinter import FALSE
import pandas as pd
import numpy as np
from scipy.stats import kstest, norm, expon, uniform, t, beta
from scipy.stats import distributions
import sys
sys.path.append('..')
from utils.vaery import VAE
from utils.vaery.preprocessing import VAEPreprocessor
from utils.vaery import SimpleBaseModel
from utils.vaery import BaseModel

import tensorflow as tf

def best_fit_distribution(data, distributions=None):
    """Find the best-fit distribution to data."""
    if distributions is None:
        distributions = [norm, expon, uniform,t,beta]

    best_distribution = None
    best_params = None
    best_s = np.inf
    best_p = 0

    for distribution in distributions:
        try:
            # Estimate distribution parameters from data
            params = distribution.fit(data)

            # get the KS test
            D, p = kstest(data, distribution.name, args=params)
            if p > best_p:
                best_distribution = distribution.name
                best_params = params
                best_s = D
                best_p = p
        except:
            pass

    return (best_distribution, best_params, best_s, best_p)


def gen_sample(data,data_size):
    # 使用之前的函数获取最佳分布
    best_fit_name, best_fit_params, best_s,best_p= best_fit_distribution(data)

    # 使用最佳分布名称获取分布对象
    dist_obj = getattr(distributions, best_fit_name)

    # 使用最佳参数sample新的值
    new_samples = dist_obj.rvs(*best_fit_params, size=data_size)
    
    #print(new_samples)
    return new_samples


def KS_gen(csv_file,data_size,data_columnslable_x):

    X = csv_file.to_numpy()

    #print(X[:,0:1].ravel())

    X_gen = np.array([gen_sample(X[:,i:i+1].ravel(),data_size) for i in range(len(X[0]))])
    X_gen_real = [X_gen[:,i:i+1].ravel() for i in range(len(X_gen[0]))]

    #print(X_gen_real[0])

    data1 = pd.DataFrame(X_gen_real,columns=data_columnslable_x)
    return data1

def VAE_gen(csv_file,mode,data_size,data_columnslable_x):
    df = csv_file
    vae = VAE(model=SimpleBaseModel(input_shape=df.shape[1]), preprocessor=VAEPreprocessor(), batch_size=20,
          callbacks=[tf.keras.callbacks.EarlyStopping(monitor='val_loss',
                                                     patience=50, 
                                                     restore_best_weights=False)])
    vae.fit(df)
    vae.sample(df)
    vae_output = vae.decoded_samples_
    return vae_output


if __name__ == "__main__":
    for i in range(200):
        csv_name = 'data_labeled'
        index = np.loadtxt('index.csv',  delimiter=',')
        labeled_num = 10
        data_samples = pd.read_csv(csv_name+'.csv',index_col=FALSE)
        data_labled = data_samples.loc[index[i][0:labeled_num]]
        data_gen = VAE_gen(data_labled,labeled_num*4,data_samples.columns)
        np.savetxt('./syn_data_VAE/result'+str(i)+'.csv', data_gen.to_numpy(), delimiter=',')

