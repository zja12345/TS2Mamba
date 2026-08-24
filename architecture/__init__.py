import torch
from .TS2Mamba import TS2Mamba

def model_generator(method):
    if method == 'my':
        model = TS2Mamba().cuda()
    return model