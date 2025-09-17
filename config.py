import torch

MIN_BETA = 10 ** -4
MAX_BETA=0.02
NUM_STEPS = 1000
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LR = 0.0004
DATASET = "./ganyu"
CHANNELS_IMG = 3
EPOCHS = 60