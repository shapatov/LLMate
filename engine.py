import sys
import chess
from chess.engine import PlayResult, Limit
import random
import logging
import torch
import torch.nn as nn
from torch.nn import functional as F
import numpy as np
import time
import model as mod
import os
import math
import gc
gc.set_threshold(100000, 50, 100)
import chess.polyglot
import threading
import warnings

device = 'cuda' if torch.cuda.is_available() else 'cpu'

#device = 'cpu'
default_depth = 4

pieces = [None, *'PNBRQKpnbrqk']
piece_id = {s: i for i, s in enumerate(pieces)}

inf = float('inf')

MATE=1e9

def depth_cost(p:float):
    return max(0.65, min(2.5, -math.log(max(p, 1e-9))*0.75))

def getmove(i:int, flipped:bool, b:chess.Board):
    move = chess.Move(i//64, i%64)
    if move.to_square>=56 and b.piece_at(move.from_square) is not None and b.piece_at(move.from_square).piece_type == chess.PAWN:
        move.promotion = chess.QUEEN
    if flipped:
        move = chess.Move(chess.square_mirror(move.from_square), chess.square_mirror(move.to_square), move.promotion)
    return move

start=time.time()
timeCutoff=30
# in order to not throw away an iteration every move, record the best move at the partial depth iteration 
bestGlobal=None
# bestGlobal's eval without the root policy bonus
bestRawGlobal=0
oppReply=None
dbg=False

# model cache
cache={}
CACHE_MAX=1024*190

def modelcall(b:chess.Board, model:mod.Transformer, k:int, cap:int, check:bool=True, depth:int=-1):
    global cache
    zobrist=chess.polyglot.zobrist_hash(b)

    if zobrist in cache:
        t, cp = cache[zobrist]
    else:
        flipped = False
        board = b.copy(stack=False)
        if board.turn==chess.BLACK:
            board = board.mirror()
            flipped = True
        pos=[]
        for sq in range(64):
            p=board.piece_at(sq)
            pos.append(piece_id[p.symbol()] if p else 0)    
        pos.append(13+board.has_kingside_castling_rights(chess.WHITE))
        pos.append(13+board.has_queenside_castling_rights(chess.WHITE))
        pos.append(13+board.has_kingside_castling_rights(chess.BLACK))
        pos.append(13+board.has_queenside_castling_rights(chess.BLACK))
        pos.append(15+(chess.square_file(board.ep_square)+1 if board.has_legal_en_passant() else 0))  
  
        l = []
        for m in b.legal_moves:
            move = chess.Move(chess.square_mirror(m.from_square), chess.square_mirror(m.to_square), m.promotion) if flipped else m
            l.append(move.from_square*64+move.to_square)
        if len(l)==0:
            for m in board.legal_moves:
                l.append(m.from_square*64+m.to_square)

        l = list(dict.fromkeys(l))
        
        logits, w, _, _ = model.forward(torch.tensor([pos], dtype=torch.long, device=device))
        logits = logits[0, l].float() # fast
        probs=F.softmax(logits, dim=-1).flatten().tolist()

        # turn w into cp
        # w has no sigmoid applied - it is a logit 
        cp = w.item()/0.00368

        # sort legal moves
        t = sorted(((probs[idx], i) for idx, i in enumerate(l)), reverse=True)
        t = [[p, getmove(i, flipped, board)] for p, i in t]

        cache[zobrist]=(t,cp)

    # filter top k moves and top cap captures (and checks if check==True)
    # if mate, return immediately
    # removed for speed, add if needed
    # for x in t:
    #     og.push(x[1])
    #     if og.is_checkmate():
    #         og.pop()
    #         return [x], MATE
    #     og.pop()

    if k==-1: # adaptive branch - pick less moves when the model is more confident
        br=0
        sum=0
        for i in t:
            if sum+i[0]>0.95: break
            br+=1
            sum+=i[0]
    
        br += int(depth)//2
    
        br=max(br, 2)
        br=min(br, 8)
        k=br
        cap=max(1, min(3, 8-br))

    # first k
    ans=t[:k]
    # next
    for x in t[k:]:
        if(len(ans)>=k+cap): break
        isCap = b.is_capture(x[1])
        b.push(x[1])
        if not (isCap or (b.is_check() and check) or x[1].promotion is not None): 
            b.pop()
            continue
        ans.append(x)
        b.pop()
    return ans, cp

def batch(b:chess.Board, model:mod.Transformer, moves1:list[chess.Move]):
    global cache

    moves=[]
    legal=[]
    for curr in moves1:
        b.push(curr)
        zobrist=chess.polyglot.zobrist_hash(b)
        if zobrist not in cache:
            flipped = False
            board = b.copy(stack=False)
            if board.turn==chess.BLACK:
                board = board.mirror()
                flipped = True
            moves.append((zobrist, curr, flipped, board))
        b.pop()

    if len(moves)==0: return

    rows=[]
    for idx, (zobrist, curr, flipped, board) in enumerate(moves):
        pos=[]
        for sq in range(64):
            p=board.piece_at(sq)
            pos.append(piece_id[p.symbol()] if p else 0)    
        pos.append(13+board.has_kingside_castling_rights(chess.WHITE))
        pos.append(13+board.has_queenside_castling_rights(chess.WHITE))
        pos.append(13+board.has_kingside_castling_rights(chess.BLACK))
        pos.append(13+board.has_queenside_castling_rights(chess.BLACK))
        pos.append(15+(chess.square_file(board.ep_square)+1 if board.has_legal_en_passant() else 0))       
        l = []
        for m in board.legal_moves:
            l.append(m.from_square*64+m.to_square)

        rows.append(pos)
        legal.append(list(dict.fromkeys(l)))
    
    # model input
    input = torch.tensor(rows, dtype=torch.long, device=device)
    
    logits, w, _, _ = model.forward(input)
    
    probsT = [] # on gpu
    for i in range(len(legal)):
        rowLogits = logits[i, legal[i]].float() # fast
        probsT.append(F.softmax(rowLogits, dim=-1))

    probs = torch.cat([*probsT, w]).cpu().split([len(l) for l in [*legal, legal]]) # on cpu
    w = probs[-1]
    probs = [x.tolist() for x in probs[:-1]]
    
    # turn w into cp
    # w has no sigmoid applied - it is a logit
    w = w/0.00368
    w = w.tolist()

    for idx, (zobrist, curr, flipped, board) in enumerate(moves):
        # sort legal moves
        t = sorted(((probs[idx][moveidx], i) for moveidx, i in enumerate(legal[idx])), reverse=True)
        t = [[p, getmove(i, flipped, board)] for p, i in t]

        # get cp
        cp = w[idx]

        cache[zobrist]=(t,cp)

nodes=0
pvGlobal=[]
pvLast=[]

#failsoft alpha beta
def alphabeta(board:chess.Board, alpha, beta, d, model, ply, followPV):
    global nodes
    global oppReply
    global dbg
    global pvGlobal
    global pvLast
    nodes += 1
    if board.is_checkmate(): return -(MATE-ply), []
    if ply != 0 and (board.is_stalemate() or board.is_repetition(2)
                     or board.is_insufficient_material() or board.can_claim_fifty_moves()):
        return 0, []

    if board.is_check():
        d += 1

    if time.time()-start>=timeCutoff:
        raise TimeoutError

    if d<=0: return quiesce(board, alpha, beta, model, ply, followPV)

    best = -inf
    if ply==0: # at root
        moves, cp = modelcall(board, model, 8, 4)
    elif board.is_check():
        moves, cp = modelcall(board, model, 10, 0)
    else:
        # adaptive
        moves, cp = modelcall(board, model, -1, -1, depth=d)

    # pv move ordering
    followPV = followPV and len(pvLast) > ply
    if followPV:
        f = [x for x in moves if x[1]==pvLast[ply]]
        if len(f)==1:
            moves.remove(f[0])
            moves.insert(0, f[0])
        else:
            followPV=False

    global bestGlobal
    global bestRawGlobal
    bestmove = moves[0][1] if moves else None
    pv=[]
    if ply==0: bestGlobal=bestmove

    if dbg and ply==0 and d==1:
        for prob, move in moves[:5]:
            print(f"info string policy p={prob:.2f} move={move.uci()}")
        print(f"info string cp={cp:.2f}")
        sys.stdout.flush()

    # evaluate first move before batching the rest
    # this is because the first move is likely to prune
    for prob, move in moves[:1]:
        board.push(move)
        locbest, nxtpv = alphabeta(board, -beta, -max(best,alpha), d-(1 if ply==0 else depth_cost(prob)), model, ply+1, followPV)
        locbest=-locbest
        raw_locbest=locbest
        # add the model rating of the move to the eval
        if ply == 0:
            coef=40/d
            locbest += coef * math.log(max(prob, 1e-9))
        if locbest>best:
            best=locbest
            bestmove=move
            pv=[bestmove]+nxtpv
            if ply==0: 
                bestRawGlobal=raw_locbest
        if ply==0: 
            bestGlobal=bestmove
            pvGlobal=pv

        board.pop()
        if best>=beta: return best, pv

    # batch the rest
    batch(board, model, [x[1] for x in moves[1:]])
    for prob, move in moves[1:]:
        board.push(move)
        locbest, nxtpv = alphabeta(board, -beta, -max(best,alpha), d-(1 if ply==0 else depth_cost(prob)), model, ply+1, False)
        locbest=-locbest
        raw_locbest=locbest
        # add the model rating of the move to the eval
        if ply == 0:
            coef=40/d
            locbest += coef * math.log(max(prob, 1e-9))
        if locbest>best:
            best=locbest
            bestmove=move
            pv=[bestmove]+nxtpv
            if ply==0: 
                bestRawGlobal=raw_locbest
        if ply==0: 
            bestGlobal=bestmove
            pvGlobal=pv
        board.pop()
        if best>=beta: return best, pv
    return best, pv

def quiesce(board:chess.Board, alpha, beta, model, ply, followPV):
    global nodes
    nodes += 1
    if board.is_checkmate(): return -(MATE-ply), []
    if board.is_stalemate() or board.is_repetition(2) or board.is_insufficient_material() or board.can_claim_fifty_moves(): return 0, []

    r, stand_pat = modelcall(board, model, 0, 5, check=False) if not board.is_check() else modelcall(board, model, 10, 0, check=False)

    if not board.is_check() and stand_pat >= beta:
        return stand_pat, []

    if not board.is_check() and not r: 
        return stand_pat, []

    if time.time()-start>=timeCutoff:
        raise TimeoutError

    best = max(alpha, stand_pat) if not board.is_check() else -inf
    
    bestmove = None
    pv=[]

    # pv move ordering
    followPV = followPV and len(pvLast) > ply
    if followPV:
        f = [x for x in r if x[1]==pvLast[ply]]
        if len(f)==1:
            r.remove(f[0])
            r.insert(0, f[0])
        else:
            followPV=False

    # evaluate first move before batching the rest
    # this is because the first move is likely to prune
    for prob, move in r[:1]:
        board.push(move)
        locbest, nxtpv = quiesce(board, -beta, -max(alpha, best), model, ply+1, followPV)
        locbest=-locbest
        if locbest>best:
            best=locbest
            bestmove=move
            pv=[bestmove]+nxtpv
        board.pop()
        if best>=beta: return best, pv

    # batch the rest
    batch(board, model, [x[1] for x in r[1:]])
    for prob, move in r[1:]:
        board.push(move)
        locbest, nxtpv = quiesce(board, -beta, -max(alpha, best), model, ply+1, False)
        locbest=-locbest
        if locbest>best:
            best=locbest
            bestmove=move
            pv=[bestmove]+nxtpv
        board.pop()
        if best>=beta: return best, pv

    return best, pv

modelCompiled = None
model=None
modelFile = os.path.join(os.path.dirname(os.path.abspath(__file__)), "llmate.pt")

@torch.no_grad()
def init():
    global modelCompiled
    global modelFile
    global model
    mod.device=device
    if modelCompiled is None:
        torch._inductor.config.triton.cudagraph_dynamic_shape_warn_limit=None
        torch._inductor.config.max_autotune_gemm = False
        warnings.filterwarnings("ignore")
        logging.disable(logging.CRITICAL)

        os.environ["TORCH_CPP_LOG_LEVEL"] = "ERROR"
        os.environ["TORCH_LOGS"] = "-all"
        torch._logging.set_logs(all=logging.ERROR)
        model = mod.Transformer(mod.vocab_size_input, mod.vocab_size_moves)
        model.load_state_dict(torch.load(modelFile, map_location=device))
        m = model.to(device)
        model = model.to(torch.bfloat16)
        try:
            model = torch.compile(model, mode="reduce-overhead")
            model.eval()
            # dummy forwards to warm up the model
            for B in range(1, 13):
                #logging.info(f"warming batch size {B}...")
                dummy = torch.zeros((B, 69), dtype=torch.long, device=device)
                model(idx=dummy)
        except:
            model.eval()
        modelCompiled = model
    else: model=modelCompiled

def quit():
    global timeCutoff
    timeCutoff=0

@torch.no_grad()
def search(b: chess.Board, clock: float, inc: float, maxdepth: int = inf) -> chess.Move:
    global start
    global timeCutoff
    global cache
    global model
    global nodes
    global oppReply
    global bestRawGlobal
    global pvGlobal
    global pvLast
    
    if not any(b.legal_moves):
        while clock == -1 and timeCutoff == inf:
            time.sleep(0.01)
        print("bestmove 0000")
        sys.stdout.flush()
        return
    
    nodes=0
    pvLast=[]

    if len(cache)>CACHE_MAX:
        cache={}
    
    clock = inf if clock is None else clock
    inc = 0 if inc is None else inc
    # spend less time in the opening
    if clock!=-1:
        if clock==inf:
            timeCutoff=inf
        elif b.fullmove_number<=1:
            timeCutoff=min(3, clock-0.5)
        elif b.fullmove_number<=8:
            timeCutoff=min(2, clock-0.5, clock/80 + inc*0.5)
        elif b.fullmove_number<=15:
            timeCutoff=min(15, clock-0.5, clock/40 + inc*0.5)
        else:
            timeCutoff=min(30, clock-0.5, clock/25 + inc*0.9)
    
    start = time.time()
    move=None
    lastMove=None
    cntEq=0
    t0=time.time()
    # naive iterative deepening
    depth=1
    while depth<=maxdepth:
        bestRawGlobal = None
        try:
            e, pv = alphabeta(b.copy(stack=True), -inf, inf, depth, model, 0, True)
        except TimeoutError:
            if move is not None:
                move = bestGlobal
                if bestRawGlobal is not None: 
                    tm=time.time()-t0
                    plies = MATE - abs(bestRawGlobal)
                    mateIn = int((plies + 1) // 2)
                    evalstr=f"cp {int(bestRawGlobal)}" if abs(bestRawGlobal)<MATE-1000 else f"mate {mateIn if bestRawGlobal > 0 else -mateIn}"
                    print(f"info depth {depth} score {evalstr} lowerbound nodes {nodes} nps {int(math.floor(nodes/max(0.01,tm)))} pv {" ".join(x.uci() for x in pvGlobal)} time {int(math.floor(tm*1000.0))}")
            break
        pvLast=pvGlobal
        tm=time.time()-t0
        move = bestGlobal
        if lastMove==move: cntEq += 1
        else: cntEq = 0
        lastMove = move
        plies = MATE - abs(bestRawGlobal)
        mateIn = int((plies + 1) // 2)
        evalstr=f"cp {int(bestRawGlobal)}" if abs(bestRawGlobal)<MATE-1000 else f"mate {mateIn if bestRawGlobal > 0 else -mateIn}"
        print(f"info depth {depth} score {evalstr} nodes {nodes} nps {int(math.floor(nodes/max(0.01,tm)))} pv {" ".join(x.uci() for x in pvGlobal)} time {int(math.floor(tm*1000.0))}")
        sys.stdout.flush()
        if abs(e)>=MATE-1000 and not (clock==-1 and timeCutoff==inf): break
        # easy move detection
        # if at least 1/4 of the time is used
        # AND the best move hasn't changed in the last few iterations
        # AND the policy gives it high p, then stop
        t, _ = cache[chess.polyglot.zobrist_hash(b)]
        try: p = [x[0] for x in t if x[1]==move][0]
        except: p=0
        if time.time()-start>=timeCutoff/4.0 and cntEq>=3 and p>=0.9:
            break
        depth += 1  
    
    if move is None:
        moves, eval = modelcall(b, model, 1, 0)
        move = moves[0][1]

    # uci doesnt allow stopping at go infinite 
    while clock == -1 and timeCutoff == inf:
        time.sleep(0.01)
    quit()
    oppReply = pvGlobal[1] if len(pvGlobal) > 1 and pvGlobal[0] == move else None
    if oppReply is not None: print(f"bestmove {move.uci()} ponder {oppReply.uci()}")
    else: print(f"bestmove {move.uci()}")
    sys.stdout.flush()
    oppReply = None
    
    return move
