import sys
import time
import math
import random
from argparse import ArgumentParser
from collections import deque, namedtuple
from copy import deepcopy
from client import ClientSocket





MAX_TOTAL_TIME = 1.90
MINIMAX_BUDGET = 1.20  # Allocate time for minimax


# ============================================================
# DATA STRUCTURES
# ============================================================


Cell = namedtuple('Cell', ['humans', 'vampires', 'werewolves'])


GAME_STATE = {
    'rows': 0, 'cols': 0, 'cells': {},
    'hme': None, 'my_species': None, 'turn': 0
}


class TimeOutException(Exception):
    pass


class SearchState:
    __slots__ = ("rows", "cols", "board", "current_player", "my_species")
    def __init__(self, rows, cols, board, current_player, my_species):
        self.rows = rows
        self.cols = cols
        self.board = board
        self.current_player = current_player
        self.my_species = my_species
    
    def clone(self):
        return SearchState(self.rows, self.cols, self.board.copy(), 
                         self.current_player, self.my_species)


class Unit:
    """Enhanced unit tracking"""
    def __init__(self, x, y, count, species):
        self.x = x
        self.y = y
        self.count = count
        self.species = species
        self.is_dangered = False
        self.closest_enemy_dist = 999
        self.num_close_enemies = 0
        self.closest_enemy_pos = None
        self.nearby_allies = []
        self.nearby_enemies = []


# ============================================================
# UTILITY FUNCTIONS
# ============================================================


def opponent(species: str) -> str:
    if species == "V": return "W"
    elif species == "W": return "V"
    return "werewolves" if species == "vampires" else "vampires"


def get_counts(cell, species: str):
    if isinstance(cell, Cell):
        return cell.vampires if species in ("vampires", "V") else cell.werewolves
    H, V, W = cell
    return V if species in ("vampires", "V") else W


def set_counts(cell: Cell, species: str, new_count: int) -> Cell:
    if species in ("vampires", "V"):
        return Cell(cell.humans, new_count, cell.werewolves)
    else:
        return Cell(cell.humans, cell.vampires, new_count)


def neighbors8(x, y, cols, rows):
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            if dx == 0 and dy == 0: continue
            nx, ny = x + dx, y + dy
            if 0 <= nx < cols and 0 <= ny < rows:
                yield nx, ny


EIGHT_DIRECTIONS = [
    (0, 1), (0, -1), (1, 0), (-1, 0),
    (1, 1), (-1, 1), (1, -1), (-1, -1)
]


# ============================================================
# COMBAT SIMULATION (from your code)
# ============================================================


def win_probability(E1, E2):
    if E1 <= 0 and E2 <= 0: return 0.5
    if E1 <= 0: return 0.0
    if E2 <= 0: return 1.0
    
    if E1 == E2:
        P = 0.5
    elif E1 < E2:
        P = E1 / (2.0 * E2)
    else:
        P = E1 / float(E2) - 0.5
    return max(0.0, min(1.0, P))


def resolve_combat(n_att, n_def):
    if n_att <= 0 or n_def <= 0:
        return n_att, n_def
    
    if n_att >= 1.5 * n_def:
        return n_att, 0
    elif n_def >= 1.5 * n_att:
        return 0, n_def
    
    P = win_probability(n_att, n_def)
    exp_attackers = n_att * (P ** 2)
    exp_defenders = n_def * ((1.0 - P) ** 2)
    return int(round(exp_attackers)), int(round(exp_defenders))


# ============================================================
# MINIMAX ENGINE 
# ============================================================


def apply_move_deterministic(state: SearchState, species: str, moves_list):
    """Simulate moves deterministically for minimax"""
    new_state = state.clone()
    board = new_state.board
    
    for move in moves_list:
        sx, sy, nb, tx, ty = move
        src_cell = board.get((sx, sy))
        if not src_cell: return None
        
        src_count = get_counts(src_cell, species)
        if src_count < nb: return None
        
        # Update source
        remaining = src_count - nb
        if remaining == 0 and src_cell.humans == 0 and get_counts(src_cell, opponent(species)) == 0:
            board.pop((sx, sy), None)
        else:
            board[(sx, sy)] = set_counts(src_cell, species, remaining)
        
        # Update target
        tgt_cell = board.get((tx, ty), Cell(0, 0, 0))
        h_tgt = tgt_cell.humans
        opp = opponent(species)
        opp_tgt = get_counts(tgt_cell, opp)
        own_tgt = get_counts(tgt_cell, species)
        
        if h_tgt == 0 and opp_tgt == 0:
            board[(tx, ty)] = set_counts(tgt_cell, species, own_tgt + nb)
        elif h_tgt > 0:
            if nb >= h_tgt:
                total = nb + h_tgt + own_tgt
                board[(tx, ty)] = Cell(0, total, 0) if species in ("vampires", "V") else Cell(0, 0, total)
            else:
                return None
        elif opp_tgt > 0:
            if nb >= 1.5 * opp_tgt:
                final_nb = nb + own_tgt
                board[(tx, ty)] = Cell(0, final_nb, 0) if species in ("vampires", "V") else Cell(0, 0, final_nb)
            elif opp_tgt >= 1.5 * nb:
                # Lose battle - remove from source already
                pass
            else:
                return None
    
    return new_state


def score_move(move, board, species):
    """Score a single move for prioritization"""
    sx, sy, nb, tx, ty = move[0]
    tgt = board.get((tx, ty), Cell(0, 0, 0))
    opp = opponent(species)
    score = 0
    
    # High priority: capture humans
    if tgt.humans > 0 and nb >= tgt.humans:
        score += 2000
    # Medium priority: attack enemies
    elif get_counts(tgt, opp) > 0 and nb >= 1.5 * get_counts(tgt, opp):
        score += 1000
    # Low priority: merge with allies (but discourage pointless merges)
    elif get_counts(tgt, species) > 0:
        score += 50  # Reduced from 100 to discourage merging
    # Empty cells: slight exploration bonus
    elif tgt.humans == 0 and get_counts(tgt, opp) == 0:
        score += 10
    
    return score


def has_nearby_targets(sx, sy, board, species, cols, rows, max_dist=3):
    """
    Check if there are humans or weak enemies within max_dist
    Returns True if there's a strategic reason to be in this area
    """
    opp = opponent(species)
    
    for dist in range(1, max_dist + 1):
        for dx in range(-dist, dist + 1):
            for dy in range(-dist, dist + 1):
                if abs(dx) + abs(dy) > dist:  # Manhattan distance
                    continue
                
                nx, ny = sx + dx, sy + dy
                if not (0 <= nx < cols and 0 <= ny < rows):
                    continue
                
                cell = board.get((nx, ny), Cell(0, 0, 0))
                
                # Check for humans
                if cell.humans > 0:
                    return True
                
                # Check for beatable enemies
                opp_count = get_counts(cell, opp)
                if opp_count > 0:
                    return True
    
    return False


def generate_moves(state: SearchState, species: str):
    """
    ENHANCED SPLITTING with anti-waste logic
    """
    board = state.board
    cols, rows = state.cols, state.rows
    opp = opponent(species)
    moves_raw = []
    
    our_groups = []
    for (x, y), cell in board.items():
        cnt = get_counts(cell, species)
        if cnt > 0:
            our_groups.append((x, y, cnt))
    
    our_groups.sort(key=lambda g: -g[2])
    active_groups = our_groups[:10]  # Top 10 groups
    
    for sx, sy, cnt in active_groups:
        for tx, ty in neighbors8(sx, sy, cols, rows):
            tgt = board.get((tx, ty), Cell(0, 0, 0))
            h_tgt = tgt.humans
            opp_tgt = get_counts(tgt, opp)
            own_tgt = get_counts(tgt, species)
            
            # ========== FIX: SKIP POINTLESS FRIENDLY MERGES ==========
            # If target is ONLY friendly (no humans, no enemies), skip splits
            if h_tgt == 0 and opp_tgt == 0 and own_tgt > 0:
                # Only allow full army move (no splitting)
                # AND only if there's a strategic reason
                if has_nearby_targets(tx, ty, board, species, cols, rows, max_dist=3):
                    # Full army move toward strategic position
                    moves_raw.append([[sx, sy, cnt, tx, ty]])
                # Skip generating split options for friendly merges
                continue
            
            # ========== NORMAL SPLITTING LOGIC ==========
            splits = [cnt]  # Always consider full army
            needed = 0
            
            if h_tgt > 0:
                needed = h_tgt
            elif opp_tgt > 0:
                needed = math.ceil(1.5 * opp_tgt)
            
            # Only split if there's a tactical reason (humans or enemies)
            if needed > 0 and cnt > needed:
                splits.append(needed)
                # Buffer split
                if cnt > needed + 2:
                    splits.append(needed + 1)
            
            # Generate move for each split option
            for s_val in set(splits):
                moves_raw.append([[sx, sy, s_val, tx, ty]])
    
    moves_raw.sort(key=lambda m: -score_move(m, board, species))
    return moves_raw[:20]  # Keep top 20 moves


def evaluate_state(state: SearchState):
    """Evaluate board position for minimax"""
    board = state.board
    me = state.my_species
    en = opponent(me)
    
    my_pop, en_pop = 0, 0
    my_groups, hum_groups = [], []
    
    for (x, y), cell in board.items():
        if cell.humans > 0:
            hum_groups.append((x, y, cell.humans))
        
        mc = get_counts(cell, me)
        ec = get_counts(cell, en)
        
        if mc > 0:
            my_pop += mc
            my_groups.append((x, y, mc))
        if ec > 0:
            en_pop += ec
    
    # Terminal states
    if en_pop == 0 and my_pop > 0: return 100000
    if my_pop == 0: return -100000
    
    # Population advantage
    score = 100 * (my_pop - en_pop)
    
    # Proximity to humans
    if hum_groups and my_groups:
        pressure = 0
        for hx, hy, h_val in hum_groups:
            best_dist = 999
            for mx, my, m_val in my_groups:
                if m_val >= h_val:
                    d = abs(mx - hx) + abs(my - hy)
                    if d < best_dist:
                        best_dist = d
            if best_dist < 999:
                pressure += (50 / (best_dist + 1)) * h_val
        score += pressure
    
    # NEW: Penalize fragmentation when no targets nearby
    if len(my_groups) > 3 and not hum_groups:
        score -= 20 * (len(my_groups) - 3)  # Encourage consolidation
    
    return score


def alphabeta(state, depth, alpha, beta, maximizing, deadline):
    """Alpha-beta pruning search"""
    if time.time() >= deadline:
        raise TimeOutException()
    if depth == 0:
        return evaluate_state(state)
    
    species = state.current_player
    moves = generate_moves(state, species)
    if not moves:
        return evaluate_state(state)
    
    if maximizing:
        max_eval = -math.inf
        for move in moves:
            child = apply_move_deterministic(state, species, move)
            if not child: continue
            child.current_player = opponent(species)
            val = alphabeta(child, depth - 1, alpha, beta, False, deadline)
            max_eval = max(max_eval, val)
            alpha = max(alpha, val)
            if beta <= alpha: break
        return max_eval
    else:
        min_eval = math.inf
        for move in moves:
            child = apply_move_deterministic(state, species, move)
            if not child: continue
            child.current_player = opponent(species)
            val = alphabeta(child, depth - 1, alpha, beta, True, deadline)
            min_eval = min(min_eval, val)
            beta = min(beta, val)
            if beta <= alpha: break
        return min_eval


def iterative_deepening(state: SearchState, time_limit):
    """Iterative deepening minimax"""
    start = time.time()
    deadline = start + time_limit
    
    root_moves = generate_moves(state, state.my_species)
    if not root_moves:
        return []
    
    best_move_list = root_moves[0]
    depth = 1
    
    try:
        while True:
            if time.time() >= deadline: break
            
            current_best = None
            max_val = -math.inf
            alpha = -math.inf
            beta = math.inf
            
            for move in root_moves:
                if time.time() >= deadline:
                    raise TimeOutException()
                
                child = apply_move_deterministic(state, state.my_species, move)
                if not child: continue
                
                child.current_player = opponent(state.my_species)
                val = alphabeta(child, depth - 1, alpha, beta, False, deadline)
                
                if val > max_val:
                    max_val = val
                    current_best = move
                
                alpha = max(alpha, val)
            
            if current_best:
                best_move_list = current_best
            depth += 1
            if depth > 6: break
            
    except TimeOutException:
        pass
    
    return best_move_list


# ============================================================
# GREEDY COMPLETION 
# ============================================================


def complete_moves_smart_greedy(state_dict, primary_moves, absolute_deadline):
    """Complete moves with greedy heuristic"""
    try:
        cells = state_dict['cells']
        rows, cols = state_dict['rows'], state_dict['cols']
        species = state_dict['my_species']
        opp = opponent(species)
        
        final_moves = list(primary_moves) if primary_moves else []
        occupied = set((m[0], m[1]) for m in final_moves)
        
        targets_humans, targets_enemies, targets_friends = [], [], []
        for (x, y), (H, V, W) in cells.items():
            if H > 0:
                targets_humans.append((x, y, H))
            if species == "V" and W > 0:
                targets_enemies.append((x, y, W))
            elif species == "W" and V > 0:
                targets_enemies.append((x, y, V))
            if (species == "V" and V > 0) or (species == "W" and W > 0):
                my_count = V if species == "V" else W
                targets_friends.append((x, y, my_count))
        
        for (sx, sy), (H, V, W) in cells.items():
            if time.time() > absolute_deadline:
                return final_moves
            
            my_nb = V if species == "V" else W
            if my_nb > 0 and (sx, sy) not in occupied:
                best_target = None
                min_dist = 9999
                
                # PRIORITY 1: Capturable humans/enemies
                potentials = []
                for tx, ty, h_nb in targets_humans:
                    if my_nb >= h_nb:
                        potentials.append((tx, ty))
                for tx, ty, e_nb in targets_enemies:
                    if my_nb >= math.ceil(1.5 * e_nb):
                        potentials.append((tx, ty))
                
                if potentials:
                    for tx, ty in potentials:
                        d = abs(sx - tx) + abs(sy - ty)
                        if d < min_dist:
                            min_dist, best_target = d, (tx, ty)
                else:
                    # PRIORITY 2: Move toward friends ONLY if isolated
                    # Don't merge if already adjacent to friendlies
                    adjacent_friends = 0
                    for nx, ny in neighbors8(sx, sy, cols, rows):
                        if (nx, ny) in cells:
                            nH, nV, nW = cells[(nx, ny)]
                            friend_count = nV if species == "V" else nW
                            if friend_count > 0:
                                adjacent_friends += 1
                    
                    # Only merge if isolated (no adjacent friends)
                    if adjacent_friends == 0:
                        for tx, ty, f_nb in targets_friends:
                            if (tx, ty) == (sx, sy): continue
                            d = abs(sx - tx) + abs(sy - ty)
                            if d < min_dist:
                                min_dist, best_target = d, (tx, ty)
                    
                    # PRIORITY 3: Approach uncapturable humans
                    if not best_target and targets_humans:
                        for tx, ty, h_nb in targets_humans:
                            d = abs(sx - tx) + abs(sy - ty)
                            if d < min_dist and d > 1:  # Don't move adjacent if can't capture
                                min_dist, best_target = d, (tx, ty)
                
                if best_target:
                    tx_aim, ty_aim = best_target
                    best_step, best_step_d = None, 9999
                    for nx, ny in neighbors8(sx, sy, cols, rows):
                        d = abs(nx - tx_aim) + abs(ny - ty_aim)
                        if d < best_step_d:
                            best_step_d, best_step = d, (nx, ny)
                    
                    if best_step:
                        final_moves.append([sx, sy, my_nb, best_step[0], best_step[1]])
        
        return final_moves
    except Exception:
        return primary_moves if primary_moves else []


# ============================================================
# MOVE SANITIZATION 
# ============================================================


def sanitize_moves(game_state, moves):
    """
    Clean moves to prevent server kicks
    Prevents chaining (A->B and B->C simultaneously)
    """
    clean_moves = []
    cells = game_state['cells']
    species = game_state['my_species']
    rows = game_state['rows']
    cols = game_state['cols']
    
    temp_counts = {}
    sources_used = set()
    targets_used = set()
    
    # Sort by count (process largest first)
    moves.sort(key=lambda x: -int(x[2]))
    
    for m in moves:
        try:
            sx, sy, nb, tx, ty = int(m[0]), int(m[1]), int(m[2]), int(m[3]), int(m[4])
            
            # Bounds check
            if not (0 <= sx < cols and 0 <= sy < rows): continue
            if not (0 <= tx < cols and 0 <= ty < rows): continue
            
            # Anti-chaining check
            if (tx, ty) in sources_used: continue
            if (sx, sy) in targets_used: continue
            
            # Source exists
            if (sx, sy) not in cells: continue
            
            H, V, W = cells[(sx, sy)]
            available = V if species == "V" else W
            
            if (sx, sy) in temp_counts:
                available = temp_counts[(sx, sy)]
            
            if available < nb:
                nb = available
                if nb <= 0: continue
            
            # Update tracking
            temp_counts[(sx, sy)] = available - nb
            sources_used.add((sx, sy))
            targets_used.add((tx, ty))
            
            # Adjacency check
            if abs(sx - tx) > 1 or abs(sy - ty) > 1: continue
            
            clean_moves.append([sx, sy, nb, tx, ty])
            
        except Exception:
            continue
    
    return clean_moves


# ============================================================
# PARSE SERVER MESSAGES
# ============================================================


def UPDATE_GAME_STATE(message):
    if message is None: return
    
    typ = message[0]
    
    if typ == "set":
        n, m = message[1]
        GAME_STATE.clear()
        GAME_STATE.update({
            'rows': n, 'cols': m, 'cells': {},
            'hme': None, 'my_species': None, 'turn': 0
        })
    
    elif typ == "hme":
        GAME_STATE["hme"] = tuple(message[1])
    
    elif typ in ("map", "upd"):
        for (x, y, H, V, W) in message[1]:
            if H + V + W > 0:
                GAME_STATE.setdefault("cells", {})
                GAME_STATE["cells"][(x, y)] = (H, V, W)
            else:
                GAME_STATE.get("cells", {}).pop((x, y), None)
        
        if typ == "upd":
            GAME_STATE["turn"] = GAME_STATE.get("turn", 0) + 1
        
        # Detect species
        if GAME_STATE.get("my_species") is None and GAME_STATE.get("hme"):
            hx, hy = GAME_STATE["hme"]
            if (hx, hy) in GAME_STATE.get("cells", {}):
                H, V, W = GAME_STATE["cells"][(hx, hy)]
                if V > 0 and W == 0:
                    GAME_STATE["my_species"] = "V"
                elif W > 0 and V == 0:
                    GAME_STATE["my_species"] = "W"


# ============================================================
# MAIN DECISION (integrated approach)
# ============================================================


def COMPUTE_NEXT_MOVE(game_state):
    start_time = time.time()
    ABSOLUTE_DEADLINE = start_time + MAX_TOTAL_TIME
    
    try:
        species = game_state.get('my_species')
        if not species:
            return 0, []
        
        # Convert to SearchState format for minimax
        board = {}
        for (x, y), (H, V, W) in game_state['cells'].items():
            board[(x, y)] = Cell(H, V, W)
        
        search_state = SearchState(
            game_state['rows'], game_state['cols'],
            board, species, species
        )
        
        # Phase 1: Minimax with splitting (THE KEY IMPROVEMENT)
        primary_moves = []
        try:
            primary_moves = iterative_deepening(search_state, MINIMAX_BUDGET)
        except Exception as e:
            print(f"[MINIMAX ERROR] {e}")
        
        # Flatten primary moves
        flat_primary = []
        if primary_moves:
            for move in primary_moves:
                flat_primary.append(move)
        
        # Phase 2: Greedy completion
        raw_moves = complete_moves_smart_greedy(
            game_state, flat_primary, ABSOLUTE_DEADLINE
        )
        
        # Phase 3: Sanitization (prevents illegal moves)
        clean_moves = sanitize_moves(game_state, raw_moves)
        
        # Fallback
        if not clean_moves:
            # Emergency: any valid move
            for (x, y), (H, V, W) in game_state['cells'].items():
                my_count = V if species == "V" else W
                if my_count > 0:
                    for nx, ny in neighbors8(x, y, game_state['cols'], game_state['rows']):
                        clean_moves = [[x, y, my_count, nx, ny]]
                        break
                if clean_moves: break
        
        elapsed = time.time() - start_time
        print(f"[Turn {game_state.get('turn', 0)}] {len(clean_moves)} moves ({elapsed:.3f}s)")
        
        return len(clean_moves), clean_moves
        
    except Exception as e:
        print(f"[ERROR] {e}")
        import traceback
        traceback.print_exc()
        return 0, []


# ============================================================
# GAME LOOP
# ============================================================


def play_game(args):
    client = ClientSocket(args.ip, args.port)
    client.send_nme("EnhancedMachiavelli")
    
    for _ in range(4):
        UPDATE_GAME_STATE(client.get_message())
    
    while True:
        msg = client.get_message()
        if msg is None: break
        typ = msg[0]
        
        if typ in ("set", "hum", "hme", "map", "upd"):
            UPDATE_GAME_STATE(msg)
        
        if typ == "upd":
            n, moves = COMPUTE_NEXT_MOVE(GAME_STATE)
            client.send_mov(n, moves)
        
        elif typ == "end":
            GAME_STATE.clear()
        
        elif typ == "bye":
            break


# ============================================================
# MAIN
# ============================================================


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument('--ip', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=5555)
    args = parser.parse_args()
    play_game(args)
