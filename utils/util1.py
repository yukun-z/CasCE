import os
import torch
import torch.nn as nn
import logging
import random
import numpy as np
from sklearn.metrics import mean_squared_error


def get_logger(logpath, package_files=None, displaying=True, saving=True, debug=False):
    logger = logging.getLogger()
    if debug:
        level = logging.DEBUG
    else:
        level = logging.INFO

    if (logger.hasHandlers()):
        logger.handlers.clear()

    logger.setLevel(level)
    formatter = logging.Formatter('%(asctime)s - %(message)s')
    if saving:
        info_file_handler = logging.FileHandler(logpath, mode="a")
        info_file_handler.setLevel(level)
        info_file_handler.setFormatter(formatter)
        logger.addHandler(info_file_handler)
    if displaying:
        console_handler = logging.StreamHandler()
        console_handler.setLevel(level)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

    for f in package_files or ():
        logger.info(f)
        with open(f, "r") as package_f:
            logger.info(package_f.read())

    return logger

class MSLELoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.mse = nn.MSELoss()

    def forward(self, pred, actual):
        return self.mse(torch.log2(pred + 1), torch.log2(actual + 1))

def msle(pred, label):
    pred = np.log2(pred + 1)
    label = np.log2(label + 1)
    return np.around(mean_squared_error(label, pred, multioutput='raw_values'), 4)[0]


def mape(pred, label):
    result = np.mean(
        np.abs(np.log2(pred + 2) - np.log2(label + 2)) / np.log2(label + 2)
    )
    return np.around(result, 4)


def set_seed(seed=2025):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    #torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
