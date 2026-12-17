import torch
import torch.nn as nn
from torch.nn import functional as F
import numpy as np
import time

block_size = 69
vocab_size_input = 24
vocab_size_moves = 4096
device = 'cuda' if torch.cuda.is_available() else 'cpu'

n_embd = 768
n_head = 12
n_layer = 16
dropout = 0.0

mpt_temp = 0.03

class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads: int, head_size: int):
        super().__init__()
        #self.heads=nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        #self.proj = nn.Linear(n_embd, n_embd)
        #self.dropout=nn.Dropout(dropout)


        # compress K,Q,V into a single projection for speed
        self.kqv = nn.Linear(n_embd, 3*n_embd, bias=False)
        self.proj = nn.Linear(n_embd, n_embd)
        self.dropout=nn.Dropout(dropout)
        self.num_heads = num_heads
        self.head_size = head_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # separate kqv
        K,Q,V=self.kqv(x).split(n_embd, -1)

        B,T,_ = K.shape

        # for each, separate each head's K,Q,V vectors and transpose so pytorch is happy
        K,Q,V = [A.reshape(B,T,self.num_heads,self.head_size).transpose(1, 2) for A in (K,Q,V)]

        # attention
        out = F.scaled_dot_product_attention(Q, K, V, dropout_p=dropout if self.training else 0)

        # put the heads back together and merge into (B,T,n_embd)
        out=out.transpose(1, 2).reshape(B,T,-1)
        
        return self.dropout(self.proj(out))

# ffn
class FeedForward(nn.Module):
    def __init__(self, n_embd: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

# evaluation value head
# returns a single logit that represents the win probability
class ValueHead(nn.Module):
    def __init__(self, n_embd: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, int(n_embd//2.5)),
            nn.ReLU(),
            nn.Linear(int(n_embd//2.5), 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

# transformer block
class Block(nn.Module):
    def __init__(self, n_embd: int, n_head: int):
        super().__init__()
        head_size = n_embd // n_head
        self.sa=MultiHeadAttention(n_head, head_size)
        self.ffwd=FeedForward(n_embd)
        self.ln1=nn.LayerNorm(n_embd)
        self.ln2=nn.LayerNorm(n_embd)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x

class Transformer(nn.Module):
    def __init__(self, vocab_size_input: int, vocab_size_moves: int):
        super().__init__()
        self.token_embedding_table=nn.Embedding(vocab_size_input, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block(n_embd, n_head=n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size_moves)
        self.from_proj = nn.Linear(n_embd, n_embd)
        self.to_proj = nn.Linear(n_embd, n_embd)
        self.value_head=ValueHead(n_embd)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None, valTargets: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == 'cuda')):
            B,T=idx.shape
            tok_emb = self.token_embedding_table(idx)
            pos_emb = self.position_embedding_table(torch.arange(T, device=device))
            x = tok_emb+pos_emb
            x = self.blocks(x)
            x = self.ln_f(x)

            # this should turn the whole board into one vector, but it mixes too much information
            #x = x.mean(dim=1)

            # instead we do an attention like approach - after running our transformer blocks, we score each move based on a pair of squares
            sq = x[:, :64] # get the square vectors themselves
            f = self.from_proj(sq)
            t = self.to_proj(sq)
            logits = f@t.transpose(1, 2) * n_embd**-0.5 # (B, 64, 64) - score[i][j] = dot product of f_i and t_j; divided by 1/sqrt(n_embd) to normalize
            logits = logits.flatten(1) # logits[i*64+j] = score[i][j]

            # add the mean as well
            m=x.mean(dim=1) # (B, n_embd)
            logits = logits + self.lm_head(m)

            # call the value head and compute its loss
            val_logits = self.value_head(m) # (B, 1)
            val_logits = val_logits.reshape(B) # -> (B,)
            if valTargets is None:
                val_loss=None
            else:
                val_loss=F.binary_cross_entropy_with_logits(val_logits, valTargets)

            # policy loss
            if targets is None:
                loss=None
            else:
                loss=F.cross_entropy(logits, targets)

            return logits, val_logits, loss, val_loss

    def generate(self, idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits, val_logits, loss, val_loss = self(idx)
        probs=F.softmax(logits, dim=-1)
        idx_next=torch.argmax(probs)

        # turn the value logit into win probability of the position with sigmoid
        win_prob=torch.sigmoid(val_logits)
        return idx_next, win_prob
