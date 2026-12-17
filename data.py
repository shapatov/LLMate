import zstandard as zstd
import chess as ch
import json
import numpy as np
import multiprocessing as mp
import os
import math

LIMIT = 386_336_093
CHUNK=5000
K=10
C=0.3
WORKERS=os.cpu_count()-1

br=0
pieces = [None, *'PNBRQKpnbrqk']
piece_id = {s: i for i, s in enumerate(pieces)}

def work(z: list[str]) -> list[tuple[list[int], list[int], list[float], float]]:
    ret=[]
    for line in z:
        try:
            j = json.loads(line)
            board=ch.Board(j['fen'])
            b1=board.copy()
            turn = board.turn
            if board.turn == ch.BLACK:
                board = board.mirror()
            pvs=max([x for x in j['evals'] if int(x['depth'])>=20], key=lambda p: (len(p['pvs']), (int(p['depth']))))['pvs']
            pos_best=max(j['evals'], key=lambda p: int(p['depth']))['pvs'][0]
            pos_q=0
            if 'cp' in pos_best:
                pos_cp=pos_best['cp']
                if turn == ch.BLACK: pos_cp=-pos_cp

                # q is p_win
                pos_q = 1 / (1+math.exp(-0.00368*pos_cp))
            else:
                pos_cnt=pos_best['mate']
                if turn == ch.BLACK: pos_cnt=-pos_cnt

                if pos_cnt<0: pos_q = 0
                else: pos_q = 1

            moves=[]
            vals=[]
            
            for z in pvs:
                if(len(moves)>=K): break
                move = b1.parse_uci(z['line'].split()[0])  
                if turn == ch.BLACK:
                    move = ch.Move(ch.square_mirror(move.from_square), ch.square_mirror(move.to_square), move.promotion)
                moves.append(move.from_square*64+move.to_square)
                if 'cp' in z:
                    cp=float(z['cp'])
                    if turn == ch.BLACK: cp=-cp
                    # q is p_win
                    q = 1 / (1+math.exp(-0.00368*cp))
                    vals.append(q)
                else:
                    cnt=int(z['mate'])
                    if turn == ch.BLACK: cnt=-cnt
                    if cnt<0: q = C/cnt
                    else: q = 1 + C/cnt
                    vals.append(q)
            while len(moves)<K:
                moves.append(0)
                vals.append(float('-inf'))
                
            pos=[]
            for sq in range(64):
                p=board.piece_at(sq)
                pos.append(piece_id[p.symbol()] if p else 0)    

            pos.append(13+board.has_kingside_castling_rights(ch.WHITE))
            pos.append(13+board.has_queenside_castling_rights(ch.WHITE))
            pos.append(13+board.has_kingside_castling_rights(ch.BLACK))
            pos.append(13+board.has_queenside_castling_rights(ch.BLACK))
            pos.append(15+(ch.square_file(board.ep_square)+1 if board.has_legal_en_passant() else 0))
            ret.append((pos, moves, vals, pos_q))
            #print('bestmove ' + str(move))
        except Exception as e:
            continue
            #errors += 1
            #if errors <= 5:
            #    print('error:', repr(e), line[:100])
    return ret


if __name__=='__main__':
    f = np.lib.format.open_memmap('positions.npy', dtype=np.uint8, mode='w+', shape=(LIMIT, 69))
    fM = np.lib.format.open_memmap('moves.npy', dtype=np.uint16, mode='w+', shape=(LIMIT,K))
    fS = np.lib.format.open_memmap('scores.npy', dtype=np.float16, mode='w+', shape=(LIMIT,K))
    fV = np.lib.format.open_memmap('valuation.npy', dtype=np.float16, mode='w+', shape=(LIMIT,))

    with mp.Pool(processes=WORKERS) as pool:
        lines=[]
        try:
            with zstd.open('lichess_db_eval.jsonl.zst', 'r') as z:
                for line in z:
                    lines.append(line)
                    if(len(lines)>=CHUNK*WORKERS*2):
                        nw=[[] for _ in range(WORKERS)]
                        for i, l in enumerate(lines):
                            nw[i%WORKERS].append(l)
                        results = pool.map(work, nw)
                        for w in results:
                            for pos,moves,vals,pos_q in w:
                                f[br]=pos
                                fM[br]=moves
                                fS[br]=vals
                                fV[br]=pos_q
                                br += 1
                                if br%1000000==0:
                                    print(br)
                                if(br>=LIMIT): 
                                    f.flush()
                                    fM.flush()
                                    fS.flush()
                                    fV.flush()
                                    print("written: "+str(br))
                                    with open('count.txt', 'w') as co:
                                        co.write(str(br))
                                    exit()
                        nw.clear()
                        lines.clear()
        except KeyboardInterrupt:
            pass

        f.flush()
        fM.flush()
        fS.flush()
        fV.flush()
        print("written: "+str(br))
        with open('count.txt', 'w') as co:
            co.write(str(br))
