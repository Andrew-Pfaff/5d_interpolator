import time
import tracemalloc
import json
import logging
import numpy as np
import sys
import os
from sklearn.metrics import r2_score
from sklearn.metrics import mean_squared_error

from fivedreg import data
from fivedreg import neural_net

logger = logging.getLogger(__name__)
#Save the logging output to a file and print to console
logging.basicConfig(
    level=logging.INFO,
    handlers=[
        logging.FileHandler("interpolator/scripts/logs/performance_profiling.log"),
        logging.StreamHandler()
    ]
)

def process_data_test(data_set_pkl):
    data_set = data.data_processing(data_set_pkl)
    data_split = data.data_split(*data_set,validation_size=0.1,test_size=0.1)
    return data_split

def train_model(data_set, epochs=500, input_size = 5, output_size = 1, profiling_layers = [64,32,16]):
    model = neural_net.NeuralNetwork(data_set,layers=profiling_layers, input_dim=input_size, output_dim=output_size)
    model.train_model(max_epochs=epochs,terminate_patience=None,max_time=None)
    return model


def error_scores(actual,predictions):
    mse = mean_squared_error(actual,predictions)
    r2 = r2_score(actual,predictions)
    return mse, r2

def trial_wrapper(data_set, trial_num, trial_epochs):
    time_data = {'process': [], 'train': [], 'predict': []}
    malloc_peak = {'process': [], 'train': [], 'predict': []}
    malloc_average = {'process': [], 'train': [], 'predict': []}
    mses = []
    r2s = []

    for i in range(trial_num):
        # Profile Data Processing
        start_time = time.time()
        tracemalloc.start()
        
        data_set_processed = process_data_test(data_set)
        
        current, peak = tracemalloc.get_traced_memory()
        end_time = time.time()
        tracemalloc.stop()
        
        time_data['process'].append(end_time - start_time)
        malloc_peak['process'].append(peak / 10**6)
        malloc_average['process'].append(current / 10**6)
        logger.info(f"Process - Time: {end_time - start_time}, Peak Memory: {peak / 10**6} MB, Average Memory: {current / 10**6} MB")



        # Profile Training
        start_time = time.time()
        tracemalloc.start()
        
        model = train_model(data_set_processed,trial_epochs)
        
        current, peak = tracemalloc.get_traced_memory()
        end_time = time.time()
        tracemalloc.stop()
        
        time_data['train'].append(end_time - start_time)
        malloc_peak['train'].append(peak / 10**6)
        malloc_average['train'].append(current / 10**6)
        logger.info(f"Train - Time: {end_time - start_time}, Peak Memory: {peak / 10**6} MB, Average Memory: {current / 10**6} MB")



        #Predict
        start_time = time.time()
        tracemalloc.start() 

        xtest = data_set_processed[2]
        ytest = data_set_processed[5]
        predictions = model.model_predict()[0]
        
        current, peak = tracemalloc.get_traced_memory()
        end_time = time.time()
        tracemalloc.stop()

        time_data['predict'].append(end_time - start_time)
        malloc_peak['predict'].append(peak / 10**6)
        malloc_average['predict'].append(current / 10**6)
        logger.info(f"Predict - Time: {end_time - start_time}, Peak Memory: {peak / 10**6} MB, Average Memory: {current / 10**6} MB")

        mse, r2 = error_scores(ytest,predictions)
        mses.append(mse)
        r2s.append(r2)
        logger.info(f"MSE: {mse}, R2: {r2}.")

    return time_data, malloc_peak, malloc_average, mses, r2s

if __name__ == "__main__":
    neural_net.set_seed(1)
    input_size = 5
    output_size = 1
    trials = 10
    epochs = 50
    profiling_layers = [64,32,16]

    s_size = 1250 #Creates a dataset with 1000 training points
    m_size = 6250 #Creates a dataset with 5000 training points
    l_size = 12500 #Creates a dataset with 10000 training points

    s_dataset_pkl = data.create_synthetic_pkl_data(num=s_size, input_dim=input_size, output_dim=output_size) 
    m_dataset_pkl = data.create_synthetic_pkl_data(num=m_size, input_dim=input_size, output_dim=output_size) 
    l_dataset_pkl = data.create_synthetic_pkl_data(num=l_size, input_dim=input_size, output_dim=output_size) 


    logger.info("Running Small Dataset...")
    s_time_data, s_malloc_peak, s_malloc_average, s_mse, s_r2 = trial_wrapper(s_dataset_pkl, trial_num=trials, trial_epochs=epochs)

    logger.info("Running Medium Dataset...")
    m_time_data, m_malloc_peak, m_malloc_average, m_mse, m_r2 = trial_wrapper(m_dataset_pkl, trial_num=trials, trial_epochs=epochs)

    logger.info("Running Large Dataset...")
    l_time_data, l_malloc_peak, l_malloc_average, l_mse, l_r2 = trial_wrapper(l_dataset_pkl, trial_num=trials, trial_epochs=epochs)

    logger.info("-" * 30)
    logger.info("Small Dataset Results")
    logger.info(f"Data set size:{int(s_size*0.8)}, Validation-{int(s_size*0.1)}, Test-{int(s_size*0.1)} | Epochs trained {epochs} | Trials {trials}")

    logger.info("-" * 30)
    logger.info(f"Process - Average Time: {np.average(s_time_data['process']):.2e} s, Average Peak Memory: {np.average(s_malloc_peak['process']):.2e} MB, Average Memory: {np.average(s_malloc_average['process']):.2e} MB")
    logger.info(f"Train - Average Time: {np.average(s_time_data['train']):.2f}s, Average Peak Memory: {np.average(s_malloc_peak['train']):.2f} MB, Average Memory: {np.average(s_malloc_average['train']):.2f} MB")
    logger.info(f"Predict - Average Time: {np.average(s_time_data['predict']):.2e}s, Average Peak Memory: {np.average(s_malloc_peak['predict']):.2e} MB, Average Memory: {np.average(s_malloc_average['predict']):.2e} MB, Average MSE: {np.average(s_mse):.6f}, Average R2: {np.average(s_r2):.6f}")

    logger.info("-" * 30)
    logger.info("Medium Dataset Results")
    logger.info(f"Data set size: Training-{int(m_size*0.8)}, Validation-{int(m_size*0.1)}, Test-{int(m_size*0.1)} | Epochs trained {epochs} | Trials {trials}")
    logger.info("-" * 30)
    logger.info(f"Process - Average Time: {np.average(m_time_data['process']):.2e}s, Average Peak Memory: {np.average(m_malloc_peak['process']):.2e} MB, Average Memory: {np.average(m_malloc_average['process']):.2e} MB")
    logger.info(f"Train - Average Time: {np.average(m_time_data['train']):.2f}s, Average Peak Memory: {np.average(m_malloc_peak['train']):.2f} MB, Average Memory: {np.average(m_malloc_average['train']):.2f} MB")
    logger.info(f"Predict - Average Time: {np.average(m_time_data['predict']):.2e}s, Average Peak Memory: {np.average(m_malloc_peak['predict']):.2e} MB, Average Memory: {np.average(m_malloc_average['predict']):.2e} MB, Average MSE: {np.average(m_mse):.6f}, Average R2: {np.average(m_r2):.6f}")

    logger.info("-" * 30)
    logger.info("Large Dataset Results")
    logger.info(f"Data set size: Training-{int(l_size*0.8)}, Validation-{int(l_size*0.1)}, Test-{int(l_size*0.1)} | Epochs trained: {epochs} | Trials: {trials}")
    logger.info("-" * 30)
    logger.info(f"Process - Average Time: {np.average(l_time_data['process']):.2e}s, Average Peak Memory: {np.average(l_malloc_peak['process']):.2f} MB, Average Memory: {np.average(l_malloc_average['process']):.2e} MB")
    logger.info(f"Train - Average Time: {np.average(l_time_data['train']):.2f}s, Average Peak Memory: {np.average(l_malloc_peak['train']):.2f} MB, Average Memory: {np.average(l_malloc_average['train']):.2f} MB")
    logger.info(f"Predict - Average Time: {np.average(l_time_data['predict']):.2e}s, Average Peak Memory: {np.average(l_malloc_peak['predict']):.2f} MB, Average Memory: {np.average(l_malloc_average['predict']):.2e} MB, Average MSE: {np.average(l_mse):.6f}, Average R2: {np.average(l_r2):.6f}")