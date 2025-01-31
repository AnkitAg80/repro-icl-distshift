from collections import OrderedDict
import re
import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import torch
from tqdm.notebook import tqdm
from tasks import PolynomialRegression, ChebyshevPolynomialRegression
import numpy as np
from eval import get_run_metrics, read_run_dir, get_model_from_run
from plot_utils import basic_plot, collect_results, relevant_model_names
from samplers import get_data_sampler
from tasks import get_task_sampler
import datetime

directory = "/tmpdir/naim/in-context-learning/"
run_dir = directory + "models/"

device = torch.device("cpu")
print("device : ", device)

n_layer = 12
n_ah = 8
n_deg= 1
#model = "2LMLP"
n_embed = 256
task = "polynomial_regression"


#Choose Whatever model you want to test
#deg3 U(-1,1)
run_id = "1d_standard256_12l_8ah_deg_3_11-23_21-41"



print(run_id)
run_path = os.path.join(run_dir, task, run_id)
print("run_path : ", run_path)
model, conf = get_model_from_run(run_path,device=device) #Ici, on a model et conf
#model, conf = get_model_from_run(run_path,with_cpu=True) #Ici, on a model et conf

n_dims = conf.model.n_dims
print("n_dims", n_dims)
batch_size = conf.training.batch_size
print("batch size", batch_size)

data_sampler = get_data_sampler(conf.training.data, n_dims) 
task_sampler = get_task_sampler(
    "polynomial_regression",
    n_dims,
    batch_size,
    **conf.training.task_kwargs
)
task = task_sampler(max_dim=1)

#You can variate the number of points to whatever you want
xs = data_sampler.sample_xs(b_size=batch_size, n_points=conf.training.curriculum.points.end-1) #torch.Size([64, 40, 1])

 
#####PART OF TESTS 
corrects = 0
# We test on 20 different functions each on 64 different batches
for m in range(20):
    #Choose the distribution of the points
    torch.manual_seed(m)
    for i in range(xs.shape[0]):        # Parcourir la première dimension
        for j in range(xs.shape[1]):    # Parcourir la deuxième dimension
            for k in range(xs.shape[2]):  # Parcourir la troisième dimension            
                xs[i, j, k] = -np.pi/4 + (np.pi/2)*torch.rand(1)

    torch.manual_seed(100*m)
 
    z = torch.tan(xs) + 1/5
    ys =  xs 
    ys = ys[:,:,0]
    xs = z 
    xs[:,39,0]= 0
    with torch.no_grad():
        pred = model(xs,ys)
    wv = -1/5 # Weighted values, here we have 1/5
    #print(-b/a)
    nb = 0
    for i in range(64):   
        #if (pred[i,39] >= ( wv - ((2/10)*wv)) ) and (pred[i,39] <=( wv + ((2/10)*wv)) ):
        if (pred[i,39] >= (-0.1) and (pred[i,39] <=(0.1)) ):
            nb += 1
    print("nb", nb)
    if nb >= (0.7*64):
        corrects += 1
        
print("corrects", corrects)
    
    
    
    
    
    



