ver = 1.0
start = f"LLMate {ver:.1f}"
uci = f"""id name LLMate {ver:.1f}
id author Dimitar Shapatov

option name Hash type spin default 1024 min 1 max 33554432
option name Device type string default cuda
option name Clear Hash type button
option name Ponder type check default false
option name Model type string default llmate.pt
uciok"""