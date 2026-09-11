import heapq
import time
import numpy as np
from pathlib import Path
from collections import defaultdict
from graphviz import Digraph
class Node:
    def __init__(
        self, 
        m, 
        x, 
        transitions, 
        costs, 
        parents, 
        childrens,
        Q, 
        is_target,
        g,
        num
    ):
        self.m = m
        self.x = x
        self.transitions = transitions
        self.costs = costs
        self.parents = parents
        self.childrens = childrens
        self.h = float("inf")
        self.is_target = is_target
        self.open = False
        self.Q = Q
        self.g = g
        self.num = num

    def __lt__(self, other):
        if self.h == float("inf"):
            return self.g < other.g
        else:
            return self.h < other.h

def forward_traversal_test(
        init_m, 
        init_x, 
        pn, 
        is_target, 
        target_is_leaf=True,
        get_state_key=lambda m, x:
            np.array2string(m, max_line_width=np.inf) +
            np.array2string(x, max_line_width=np.inf)
    ):

    get_m_key = lambda m: np.array2string(m, max_line_width=np.inf)
    get_x_g_key = lambda m, x, g: np.array2string(x[(m * pn.delay) > 0], max_line_width=np.inf) + str(g)

    start_time = time.time()
    root = Node(
        m=init_m, x=init_x, 
        transitions=[], costs=[], parents=[], childrens=[],
        Q=np.ones(pn.num_transitions, dtype=float),
        g = 0,
        num = 0,
        is_target=is_target(init_m)
    )

    open_list = []
    targets = []           
    heapq.heappush(open_list, root)
    visited_nodes = defaultdict(dict)
    visited_nodes = {get_m_key(init_m): {get_x_g_key(init_m, init_x,0): root}}
    
    old_node_flag =False
    
    num=0
    while open_list:       
        node = heapq.heappop(open_list)       

        enable_transitions = pn.get_enable_transitions(node.m)
        next_ms, next_xs, costs, timesteps = pn.get_nexts(node.m, node.x, enable_transitions)
        
        for i, transition in enumerate(enable_transitions):
            next_m_key = get_m_key(next_ms[i])
            next_x_key = get_x_g_key(next_ms[i], next_xs[i],node.g + costs[i])
            visited_nodes_with_same_m = visited_nodes.get(next_m_key)
            old_node_flag =False
            if num % 1000 ==0 :
                print(num)
            if visited_nodes_with_same_m is None:   
                num += 1 
                new_node = Node(
                    m = next_ms[i], 
                    x = next_xs[i],
                    transitions=[transition],
                    costs=[costs[i]],
                    parents=[node], 
                    childrens=[],
                    Q=np.ones(pn.num_transitions, dtype=float),
                    g = node.g + costs[i],
                    num = num,
                    is_target=is_target(next_ms[i])
                ) 
                if node.is_target:           
                    targets.append(node)
                    print(node.num)
                    print(node.g)
                else:
                    node.childrens.append(new_node)
                    open_list.append(new_node)
                    visited_nodes[next_m_key] = {next_x_key:new_node}
            else:
                for old_node in visited_nodes_with_same_m:        
                    new_node_x = next_xs[i]
                    new_node_g = node.g + costs[i]
                    old_node_x = visited_nodes_with_same_m[old_node].x
                    old_node_g = visited_nodes_with_same_m[old_node].g

                    if (np.minimum(old_node_x + (new_node_g - old_node_g), pn.delay) >= new_node_x).all():
                            old_node_flag = True
                            break
                
                if not old_node_flag :
                    if visited_nodes.get(next_m_key).get(next_x_key) is None or is_target(next_ms[i]):
                        num +=1
                        new_node = Node(
                                    m = next_ms[i], 
                                    x = next_xs[i],
                                    transitions=[transition],
                                    costs=[costs[i]],
                                    parents=[node], 
                                    childrens=[],
                                    Q=np.ones(pn.num_transitions, dtype=float),
                                    g = node.g + costs[i],
                                    num = num,
                                    is_target=is_target(next_ms[i])
                                    )
                        if node.is_target:           
                            targets.append(node)
                            print(node.num)
                            print(node.g)
                        else:
                            node.childrens.append(new_node)
                            open_list.append(new_node)
                            visited_nodes[next_m_key].update({next_x_key:new_node})

    print("forward traversal runtime:", time.time() - start_time, "s")
    return targets, visited_nodes

def forward_traversal(
        init_m, 
        init_x, 
        pn, 
        is_target, 
        target_is_leaf=True,
        get_state_key=lambda m, x:
            np.array2string(m, max_line_width=np.inf) +
            np.array2string(x, max_line_width=np.inf)
    ):
    get_m_key = lambda m: np.array2string(m, max_line_width=np.inf)
    start_time = time.time()

    root = Node(
        m=init_m, x=init_x, 
        transitions=[], costs=[], parents=[], childrens=[],
        Q=np.ones(pn.num_transitions, dtype=float),
        g = 0,
        num = 0,
        is_target=is_target(init_m)
    )
    
    open_list = [root]
    visited_nodes = {get_state_key(init_m, init_x): root}
    targets = []
    flag_time=0
    while open_list:
        node = heapq.heappop(open_list)
        flag_time = flag_time+1 
        if node.is_target:
            targets.append(node)
            print(flag_time)
            print(node.m)
            print(node.transitions)
            if target_is_leaf:
                continue

        enable_transitions = pn.get_enable_transitions(node.m)
        next_ms, next_xs, costs, timesteps = pn.get_nexts(node.m, node.x, enable_transitions)
        if flag_time % 1000 ==0 :
            print(flag_time)
        for i, transition in enumerate(enable_transitions):
            next_state_key = get_state_key(next_ms[i], next_xs[i])
            next_m_key = get_m_key(next_ms[i])
            
            visited_nodes_with_same_m = visited_nodes.get(next_m_key)
            visited_node = visited_nodes.get(next_state_key)
            if visited_node is None :
                new_node = Node(
                    next_ms[i], next_xs[i],
                    transitions=[transition],
                    costs=[costs[i]],
                    parents=[node], 
                    childrens=[],
                    Q=np.ones(pn.num_transitions, dtype=float),
                    g = node.g + costs[i],
                    num = 0,
                    is_target=is_target(next_ms[i])
                )
                open_list.append(new_node)
                visited_nodes[next_state_key] = new_node
            else:
                visited_node.parents.append(node)
                visited_node.transitions.append(transition)
                visited_node.costs.append(costs[i])
    print("forward traversal runtime:", time.time() - start_time, "s")
    return targets, visited_nodes


def backward_traversal(
    targets, 
    num_nodes,
    get_state_key=lambda m, x:
        np.array2string(m, max_line_width=np.inf) +
        np.array2string(x, max_line_width=np.inf)
):
    visited_nodes = dict()
    open_list = []
    for node in targets:
        node.open = True
        node.h = 0
        heapq.heappush(open_list, node)
        visited_nodes[get_state_key(node.m, node.x)] = node

    cnt = 0
    start_time = time.time()
    while open_list:
        node = heapq.heappop(open_list)
        node.open = False
        cnt += 1
        print("\r{:^3.0f}%[{}->{}]{:.2f}s".format((cnt / num_nodes) * 100,
                                                  "*" * int(cnt / num_nodes * 50),
                                                  "." * int((1 - cnt / num_nodes) * 50),
                                                  time.time() - start_time), end=" ")

        for i, parent in enumerate(node.parents):
            parent.Q[node.transitions[i]] = -node.h - node.costs[i]
            next_state_key = get_state_key(parent.m, parent.x)
            visited_node = visited_nodes.get(next_state_key)
            if visited_node is None:
                parent.h = node.h + node.costs[i]
                parent.open = True
                heapq.heappush(open_list, parent)
                visited_nodes[next_state_key] = parent
            else:
                if visited_node.open:
                    visited_node.h = min(visited_node.h, node.h + node.costs[i])
                    heapq.heapify(open_list)
        

    print("\nbackward traversal runtime:", time.time() - start_time, 's')

    return visited_nodes

def draw_forward(g, visited_nodes, targets):
    for nodes in visited_nodes:
        for node in visited_nodes[nodes]:
            for i, parent in enumerate(visited_nodes[nodes][node].parents):
                g.edge(str(parent.num), str(visited_nodes[nodes][node].num), label=str(visited_nodes[nodes][node].transitions[i]))
                
    for target in targets:
        g.node(str(target.num),color='red',style='filled')
        

def draw_backward(g, visited_nodes, targets):
    for node in visited_nodes:
            for i, parent in enumerate(visited_nodes[node].parents):
                g.edge(str(parent.num), str(visited_nodes[node].num), label=str(visited_nodes[node].transitions[i]))
    for target in targets:
        g.node(str(target.num),color='red',style='filled')
    


def train_data_generate(
        init_m, 
        init_x, 
        pn, 
        is_target, 
        path=None,
        target_is_leaf=True,
        target_mute=True,
        get_state_key=lambda m, x: tuple(m) +
                                   tuple(x)
):
    g = Digraph('G', filename='hello.gv')
    targets, visited_nodes = forward_traversal_test(init_m, init_x, pn, is_target, target_is_leaf, get_state_key)
    num_nodes = 0
    num_nodes = len(visited_nodes)
    print('num_nodes',num_nodes)
    print('targets',len(targets))
    visited_nodes = backward_traversal(targets, num_nodes, get_state_key)
    

    from collections import defaultdict

    m_to_nodes = defaultdict(list)
    num_visited_nodes = 0
    for node in visited_nodes.values():
       m_string = tuple(node.m)
       if len(m_to_nodes[m_string]) >= 10000:
           continue
       num_visited_nodes = num_visited_nodes +1 
       m_to_nodes[m_string].append(node)

    m = np.zeros((num_visited_nodes, pn.num_places), dtype=int)
    x = np.zeros((num_visited_nodes, pn.num_places), dtype=int)
    Q = np.zeros((num_visited_nodes, pn.num_transitions), dtype=float)
    h = np.zeros((num_visited_nodes, 1), dtype=float)
    g = np.zeros((num_visited_nodes, 1), dtype=float)

    i = 0
    for m_nodes in m_to_nodes.values():
        for node in m_nodes:
            if node.is_target and target_mute:
                continue
            m[i] = node.m
            x[i] = node.x
            Q[i] = node.Q
            h[i] = node.h
            g[i] = node.g
            i += 1
    print(i,num_nodes)
    if target_mute:
        m = m[: i-len(targets)]
        x = x[: i-len(targets)]
        Q = Q[: i-len(targets)]
        h = h[: i-len(targets)]
        g = g[: i-len(targets)]
    p = (Q == -h)
    p = p / np.expand_dims(p.sum(1), 1)
    if path:
        path = Path(path)
        if not path.exists():
            path.mkdir(parents=True)
        np.savetxt(path / "m.csv", m, delimiter=',', fmt="%d")
        np.savetxt(path / "x.csv", x, delimiter=',', fmt="%d")
        np.savetxt(path / "Q.csv", Q, delimiter=',', fmt="%f")
        np.savetxt(path / "h.csv", h, delimiter=',', fmt="%f")
        np.savetxt(path / "p.csv", p, delimiter=',', fmt="%f")
        np.savetxt(path / "g.csv", g, delimiter=',', fmt="%f")
    return m, x, Q, h, p
