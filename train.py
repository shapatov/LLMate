import torch
import torch.nn as nn
from torch.nn import functional as F
import numpy as np
import time
import math
from model import *
t0 = time.time()

max_iters = 1_450_000
eval_interval = 1000
peak_lr = 3e-4
min_lr = 1e-5
eval_iters = 100
weight_decay = 0.1
warmup_steps=2000
batch_size = 384
#decay_start=0.783

cnt=386_297_942

try:
    with open('count.txt', 'r') as f:
        cnt=int(f.read())
except:
    pass

positions = np.load('positions.npy', mmap_mode='r')
moves = np.load('moves.npy', mmap_mode='r')
scores = np.load('scores.npy', mmap_mode='r')
pos_vals = np.load('valuation.npy', mmap_mode='r')

positions=positions[:cnt]
moves=moves[:cnt]
scores=scores[:cnt]
pos_vals=pos_vals[:cnt]

n = int(0.99*len(positions))

def get_lr(step: int) -> float:
    # linear decay with constant phase
    #if(step<=max_iters*decay_start):
    #    return peak_lr*min(1, step/warmup_steps)
    #return peak_lr*(1-(step-decay_start*max_iters)/(max_iters-decay_start*max_iters))

    # cosine decay
    # warmup
    if(step<=warmup_steps):
        return min_lr + (peak_lr - min_lr) * (math.cos(math.pi + (step/warmup_steps)*math.pi)+1)/2
    return min_lr + (peak_lr - min_lr) * (math.cos(((step-warmup_steps)/(max_iters-warmup_steps))*math.pi) + 1)/2

def get_batch(split: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if split=='train':
        ix=np.random.randint(0, len(positions[:n]), size=batch_size)
        data = torch.tensor(np.array(positions[:n][ix]))
        dataM = torch.tensor(np.array(moves[:n][ix]))
        dataS = torch.tensor(np.array(scores[:n][ix]))
        dataV = torch.tensor(np.array(pos_vals[:n][ix]))
    else:
        ix=np.random.randint(0, len(positions[n:]), size=batch_size)
        data = torch.tensor(np.array(positions[n:][ix]))
        dataM = torch.tensor(np.array(moves[n:][ix]))
        dataS = torch.tensor(np.array(scores[n:][ix]))
        dataV = torch.tensor(np.array(pos_vals[n:][ix]))

    x = data.long()
    y = dataM.long()
    z=dataS.float()
    t=dataV.float()
    x,y,z,t = x.to(device),y.to(device),z.to(device),t.to(device)
    return x,y,z,t

def get_mpt(M: torch.Tensor, S: torch.Tensor) -> torch.Tensor:
    #move probability tagets - the (B,4096) tensor that goes to the model as the targets
    #mpt is calculated from Y and Z - the top K moves and their win percentages
    mpt=torch.full((batch_size, 4096), float('-inf'), device=device)
    mpt=torch.scatter(mpt, dim=1, index=M, src=S/mpt_temp)
    mpt=F.softmax(mpt, dim=1)
    return mpt

@torch.no_grad()
def estimate_loss() -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    with torch.autocast(device_type=device, dtype=torch.bfloat16):
        out, out_acc, out_val = {}, {}, {}
        model.eval()
        for split in ['train', 'val']:
            losses = torch.zeros(eval_iters)
            accs = torch.zeros(eval_iters)
            val_losses = torch.zeros(eval_iters)
            for k in range(eval_iters):
                P, M, S, V = get_batch(split)
                mpt = get_mpt(M, S)

                logits, val_logits, loss, val_loss = model(P, mpt, V)
                losses[k] = loss.item()
                accs[k] = (logits.argmax(dim=-1) == M[:, 0]).float().mean().item()
                
                val_losses[k]=val_loss.item()
            out[split] = losses.mean()
            out_acc[split] = accs.mean()
            out_val[split] = val_losses.mean()
        model.train()
        return out, out_acc, out_val


model = Transformer(vocab_size_input, vocab_size_moves).to(device)
#t=torch.load('latest.pt', map_location=device)
#model.load_state_dict(t['model'])
m = model.to(device)
model = torch.compile(model, mode="reduce-overhead")

optimizer = torch.optim.AdamW(model.parameters(), lr = peak_lr, weight_decay=weight_decay)
#optimizer.load_state_dict(t['optimizer'])

for iter in range(0, max_iters):
    for l in optimizer.param_groups:
        l['lr']=get_lr(iter)
    
    if(iter%eval_interval==0):
        torch.save({'model': m.state_dict(),
            'optimizer': optimizer.state_dict(),
            'iter': iter}, 'latest.pt')
        losses, accs, val_losses=estimate_loss()
        elapsed = time.time() - t0
        print(f"step {iter}: policy train loss {losses['train']:.4f}, policy eval loss {losses['val']:.4f}, value head train loss {val_losses['train']:.4f}, value head eval loss {val_losses['val']:.4f}, train acc {accs['train']:.4f}, eval acc {accs['val']:.4f}, {(iter) * batch_size / max(elapsed, 1e-9):.1f} pos/s, lr={get_lr(iter):.2e}, {elapsed:.0f}s elapsed")

    if iter%20000 == 0:
        torch.save(m.state_dict(), f'model_{iter}.pt')
    P,M,S,V=get_batch('train')
    mpt = get_mpt(M, S)
    logits, val_logits, loss, val_loss = model(P, mpt, V)
    # combine the value head and policy loss together for training
    loss = loss + val_loss
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()

torch.save(m.state_dict(), 'model.pt')
