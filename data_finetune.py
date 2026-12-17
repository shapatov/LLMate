import zstandard as zstd
import chess as ch
import json
import numpy as np
import multiprocessing as mp
import os
import math
from model import *
import torch

LIMIT = 386_297_942
split = int(0.99 * LIMIT)
K=10
C=0.3
pieces = [None, *'PNBRQKpnbrqk']
piece_id = {s: i for i, s in enumerate(pieces)}

positions = np.load('positions.npy', mmap_mode='r')
    
with torch.no_grad():
    take=[]
    for s in range(LIMIT):
        P = np.array(positions[s])
        pieceCnt = np.count_nonzero(P[:-5])
        if pieceCnt > 16: continue
        take.append(s)
        
        
    take=np.array(take, dtype=np.int32)
    np.save('finetune_ind_train.npy', [x for x in take if x<split])
    np.save('finetune_ind_val.npy', [x for x in take if x>=split])
    with open('count_finetune.txt', 'w') as co:
        co.write(str(len(take)))
