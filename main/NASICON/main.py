from tkinter import FALSE
import pandas as pd
from SFS import Sequential_Forward_Selection_corr_test
from sklearn.linear_model import LinearRegression
from solve_loss import solve_loss_l5
from sklearn.model_selection import LeaveOneOut,cross_val_score
import numpy as np
import sklearn
import random
from tqdm import tqdm
from ours_nonlinear import ours_nonlinear_mape, ours_nonlinearMAPERegressor
from sklearn.metrics import mean_squared_error
from sklearn.metrics import root_mean_squared_error
from sklearn.metrics import mean_absolute_percentage_error, mean_absolute_error, median_absolute_error
import os
import zipfile

import warnings
import time
warnings.filterwarnings("ignore")


def modeling(csv_name,index,L,U,random_index_smote,random_index):
    """
    csv_name: name of the file of dataset
    L:number of labeled data
    U:number of unlabeled data
    random_index: a random sample of all the index of data
    repeat_num: random experiment index

    """

    data_samples = pd.read_csv(csv_name+'.csv',index_col=FALSE)
    data_shape = data_samples.shape
    data_columnslable_x = data_samples.columns[0:-1]
    data_columnslable_y = data_samples.columns[-1:]
    print(data_columnslable_y)

    print('labeled_num',L)
    data_labled = data_samples.loc[random_index[:L]]  
    data_unlabled = data_samples.loc[random_index[-U:]]
    

    print('unlabled_num',U)


    data_labled_x = data_labled[data_columnslable_x]
    data_labled_y = data_labled[data_columnslable_y]
    data_unlabled_x = data_unlabled[data_columnslable_x]
    if not os.path.exists("./syn_data_VAE"):
        with zipfile.ZipFile("syn_data.zip", 'r') as zip_ref:
            zip_ref.extractall(".")
    result = np.loadtxt("./syn_data_VAE/result"+str(index)+".csv",delimiter=",")
    data_sim = pd.DataFrame(result,columns=data_samples.columns)
    data_sim1 = data_sim[data_columnslable_x]
    data_unlabled_x_add = data_sim1.loc[random_index_smote]
 


    data_unlabled_y = data_unlabled[data_columnslable_y]
    ####Nomalize####
    mean_labled_x = data_labled_x.mean()
    std_labled_x = data_labled_x.std()

    mean_labled_y = data_labled_y.mean()
    std_labled_y = data_labled_y.std()


    X_train_labled = (data_labled_x-mean_labled_x)/std_labled_x

    X_train_unlabled = (data_unlabled_x-mean_labled_x)/std_labled_x
    X_train_unlabled_add = (data_unlabled_x_add-mean_labled_x)/std_labled_x
    y_train = (data_labled_y-mean_labled_y)/std_labled_y
    y_test = (data_unlabled_y-mean_labled_y)/std_labled_y
    #################

    ours_nonlinear_result = ours_nonlinear_mape(
        data_samples=data_samples, index=index, L=L, U=U,
        random_index_smote=random_index_smote,
        random_index=random_index,
        estimator=ours_nonlinearMAPERegressor(prediction_branch="full"),
        synthetic_dir="./syn_data_VAE",
    )
    OURS_MAPE = ours_nonlinear_result['mape_fraction']

    cv = LeaveOneOut()
    lasso_model = sklearn.linear_model.LassoCV(fit_intercept=False,cv=cv,alphas=[0.01,0.1,1,10])
    Reg_lasso = lasso_model.fit(X_train_labled.to_numpy(), y_train.to_numpy().ravel())
    test2_err_list = []
    err2_percent_list = []
    x_list = []
    y_list = []
    for i in range(y_test.shape[0]):
        tmp_y = y_test.iloc[i].to_numpy()*std_labled_y+mean_labled_y
        tmp_pre = Reg_lasso.predict([X_train_unlabled.iloc[i].to_numpy()])[0]*std_labled_y+mean_labled_y
        real_y = tmp_y
        pre_y = tmp_pre
        x_list.append(real_y)
        y_list.append(pre_y)
        tmp_error = (tmp_y.to_numpy()[0] - tmp_pre.to_numpy()[0])
        tmp_percent_err =abs(tmp_error/tmp_y.to_numpy()[0])*100
        tmp_error_square = tmp_error * tmp_error
        test2_err_list.append(tmp_error_square)
        err2_percent_list.append(tmp_percent_err)
    print('LS_lasso_RMSE',np.sqrt(np.mean(test2_err_list)))
    print('LS_lasso_ERR',np.mean(err2_percent_list))
    LS_lasso_RMSE_log = np.sqrt(np.mean(test2_err_list))

    LS_lasso_ERR = np.mean(err2_percent_list)
    LS_lasso_MAE = mean_absolute_error(x_list,y_list)
    LS_lasso_MAPE = mean_absolute_percentage_error(x_list,y_list)
    LS_lasso_RMSE = root_mean_squared_error(x_list,y_list)

    l1_ratio_list = [0.1,0.3,0.5,0.7,0.9]
    elasticNet_model = sklearn.linear_model.ElasticNetCV(fit_intercept=False,cv=cv,alphas=[0.01,0.1,1,10],l1_ratio = l1_ratio_list)
    Reg_elasticnet = elasticNet_model.fit(X_train_labled.to_numpy(), y_train.to_numpy().ravel())
    print('alpha and l1_ratio of elasticNet is',Reg_elasticnet.alpha_,Reg_elasticnet.l1_ratio_)

    test3_err_list = []
    err3_percent_list = []
    x_list = []
    y_list = []
    for i in range(y_test.shape[0]):
        tmp_y = y_test.iloc[i].to_numpy()*std_labled_y+mean_labled_y
        tmp_pre = Reg_elasticnet.predict([X_train_unlabled.iloc[i].to_numpy()])[0]*std_labled_y+mean_labled_y
        real_y = tmp_y
        pre_y = tmp_pre
        x_list.append(real_y)
        y_list.append(pre_y)
        tmp_error = (tmp_y.to_numpy()[0] - tmp_pre.to_numpy()[0])
        tmp_percent_err =abs(tmp_error/tmp_y.to_numpy()[0])*100
        tmp_error_square = tmp_error * tmp_error
        test3_err_list.append(tmp_error_square)
        err3_percent_list.append(tmp_percent_err)
    print('LS_elasnet_RMSE',np.sqrt(np.mean(test3_err_list)))
    print('LS_elasnet_ERR',np.mean(err3_percent_list))
    LS_elasnet_RMSE_log = np.sqrt(np.mean(test3_err_list))

    LS_elasnet_ERR = np.mean(err3_percent_list)
    LS_elasnet_MAE = mean_absolute_error(x_list,y_list)
    LS_elasnet_MAPE = mean_absolute_percentage_error(x_list,y_list)
    LS_elasnet_RMSE = root_mean_squared_error(x_list,y_list)

    return OURS_MAPE,LS_lasso_MAPE,LS_elasnet_MAPE

if __name__=="__main__":
    repeated_num = 200
    all_average = {}
    all_median = {}
    csv_name = 'cond'
    labeled_num = 50
    unlabeled_num = 20
    data_num = 70

    random_index = np.loadtxt('index.csv',  delimiter=',')
    random_index_smote = [random.sample(range(50),50) for i in range(repeated_num)]

    OURS_MAPE_all = {}
    ttt = range(50,75,25)
    for sweep_num in ttt:
        OURS_MAPE_all[sweep_num] = []

    for i in tqdm(range(repeated_num)):
    # for i in [9]:
        print('the ',i+1,'-th result')
        data_samples = pd.read_csv(csv_name+'.csv',index_col=FALSE)

        for sweep_num in ttt:
            start = time.time()

            OURS_MAPE,LS_lasso_MAPE,LS_elasnet_MAPE = modeling(csv_name,i,labeled_num,unlabeled_num,random_index_smote[i][:sweep_num],random_index[i])

            OURS_MAPE_all[sweep_num].append(OURS_MAPE)

            end = time.time()
            print('time for each trial: %s Seconds'%(end-start))


        pd.DataFrame(OURS_MAPE_all).to_csv('./OURS_MAPE_all.csv')
