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
import chess.polyglot
import threading
import engine as E
import constants as c

bg = None
sys.stdout.flush()
b=chess.Board()
print(c.start)
sys.stdout.flush()
ponderT=E.inf
ponderI=E.inf
while True:
    inp = input().rstrip().split()
    if len(inp)==0: continue
    if inp[0]=="uci":
        print(c.uci)
        sys.stdout.flush()
    elif inp[0]=="debug":
        E.dbg=(len(inp) > 1 and inp[1] == "on")
        print(f"info string debug {"on" if E.dbg else "off"}")
        sys.stdout.flush()
    elif inp[0]=="setoption":
        if inp[2]=="Hash":
            E.CACHE_MAX=190*int(inp[4])
        elif inp[2]=="Clear":
            E.cache={}
        elif inp[2]=="Device":
            E.device=inp[4]
        elif inp[2]=="Ponder":
            E.ponder=(inp[4]=="true")
        elif inp[2]=="Model":
            E.modelFile=" ".join(inp[4:])
    elif inp[0]=="isready":
        E.init()
        print("readyok")
        sys.stdout.flush()
    elif inp[0]=="ucinewgame" or inp[0]=="stop" or inp[0]=="quit":
        E.quit()
        if bg is not None:
            bg.join()
            bg = None
        if inp[0]=="ucinewgame": E.cache={}
    elif inp[0]=="position":
        if inp[1]=="startpos":
            b=chess.Board()
        else:
            b=chess.Board(" ".join(inp[2:8]))
        if len(inp)>(3 if inp[1]=="startpos" else 9):
            for i in range((3 if inp[1]=="startpos" else 9), len(inp)):
                b.push(chess.Move.from_uci(inp[i]))
    elif inp[0]=="ponderhit":
        E.start=time.time()
        if ponderT==E.inf:
            E.timeCutoff=E.inf
        elif b.fullmove_number<=1:
            E.timeCutoff=min(3, ponderT-0.5)
        elif b.fullmove_number<=8:
            E.timeCutoff=min(2, ponderT-0.5, ponderT/80 + ponderI*0.5)
        elif b.fullmove_number<=15:
            E.timeCutoff=min(15, ponderT-0.5, ponderT/40 + ponderI*0.5)
        else:
            E.timeCutoff=min(30, ponderT-0.5, ponderT/25 + ponderI*0.9)
    elif inp[0]=="go":
        clock = E.inf
        inc = 0
        maxdepth=500
        ponder=("ponder" in inp)
        if b.is_game_over() and not ponder:
            print("bestmove 0000")
            sys.stdout.flush()
            continue
        for i in range(1, len(inp)):
            if inp[i]=="ponder" or inp[i]=="infinite":
                clock=-1
                E.timeCutoff=E.inf
            elif inp[i]=="wtime" and b.turn==chess.WHITE:
                if not ponder: clock=float(inp[i+1])/1000.0
                else: ponderT=float(inp[i+1])/1000.0
            elif inp[i]=="btime" and b.turn==chess.BLACK:
                if not ponder: clock=float(inp[i+1])/1000.0
                else: ponderT=float(inp[i+1])/1000.0
            elif inp[i]=="binc" and b.turn==chess.BLACK:
                if not ponder: inc=float(inp[i+1])/1000.0
                else: ponderI=float(inp[i+1])/1000.0
            elif inp[i]=="winc" and b.turn==chess.WHITE:
                if not ponder: inc=float(inp[i+1])/1000.0
                else: ponderI=float(inp[i+1])/1000.0
            elif inp[i]=="movestogo":
                continue
            elif inp[i]=="movetime":
                E.timeCutoff=float(inp[i+1])/1000.0
                clock=-1
            elif inp[i]=="depth":
                maxdepth=int(inp[i+1])
                
        bg = threading.Thread(daemon=True, target=E.search, args=[b, clock, inc, maxdepth])
        bg.start()

    if inp[0]=="quit" or inp[0]=="exit":
        break