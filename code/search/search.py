import heapq
import numpy as np
import time
from collections import deque
from collections import defaultdict


class Node:
    def __init__(
        self, 
        m, 
        x, 
        parent, 
        g, 
        f, 
        transition_from, 
        num= None,
        path_code=None, 
        time=None, 
        is_target=False,
        depth=None,
        is_deadlock = False,
    ):
        self.num = num
        self.depth = depth
        self.time = time
        self.m = m
        self.x = x
        self.g = g
        self.f = f
        self.parent = parent
        self.transition_from = transition_from
        self.children = []
        self.loop = 0
        self.open = True
        self.is_target = is_target
        self.path_code = path_code
        self.discarded = False
        self.children = []
        self.is_deadlock = is_deadlock

    def __lt__(self, other):
        return self.f < other.f


def remove_except(node, the_unremoving):
    if node and node is not the_unremoving:
        node.discarded = True
        for child in node.children:
            remove_except(child, the_unremoving)


def search_by_Q(
    init_m,
    init_x,
    pn,
    is_target,
    get_h,
):
    get_state_key = lambda m, x: tuple(m) + tuple(x)
    root = Node(
        m=init_m, x=init_x,
        g=0, f=-np.inf, time=0,
        parent=None, transition_from=None,
        is_target=is_target(init_m)
    )
    num=0
    open_list = []
    heapq.heappush(open_list, root)
    visited_nodes = {get_state_key(init_m, init_x): root}
    while open_list:
        node = heapq.heappop(open_list)
        if node.discarded:
            continue
        node.open = False
        if node.is_target:
            return node, visited_nodes
        enable_transitions = pn.get_enable_transitions(node.m)
        next_ms, next_xs, costs, timesteps = pn.get_nexts(node.m, node.x, enable_transitions)
        for i, transition in enumerate(enable_transitions):
            h = get_h(next_ms[i], next_xs[i])
            next_gs = node.g + costs[i]
            next_fs = next_gs + h  
            next_times = node.time + timesteps
            next_state_key = get_state_key(next_ms[i], next_xs[i])
            visited_node = visited_nodes.get(next_state_key)
            is_target_ = is_target(next_ms[i])
            next_f = next_gs if is_target_ else next_fs
            if visited_node is None or visited_node.discarded:
                new_node = Node(
                    m=next_ms[i], x=next_xs[i],
                    g=next_gs, f=next_f, time=next_times[i],
                    parent=node,
                    transition_from=transition,
                    is_target=is_target_,
                )
                heapq.heappush(open_list, new_node)
                visited_nodes[next_state_key] = new_node
            elif visited_node.open and visited_node.g > next_gs:
                visited_node.discarded = True
                new_node = Node(
                    m=next_ms[i], x=next_xs[i],
                    g=next_gs, f=next_f, time=next_times[i],
                    parent=node,
                    transition_from=transition,
                    is_target=is_target_,
                )
                heapq.heappush(open_list, new_node)
                visited_nodes[next_state_key] = new_node
            num +=1
            if num %1000 == 0:
                print("num:", num,"f:",next_f,"g:",next_gs)



def quick_search_by_Q(
    init_m,
    init_x,
    pn,
    is_target,
    get_Qs,
):
    get_state_key = lambda m, x: np.array2string(m, max_line_width=np.inf)
    root = Node(
        m=init_m, x=init_x,
        g=0, f=-np.inf, time=0,
        parent=None, transition_from=None,
        is_target=is_target(init_m)
    )
    open_list = []
    heapq.heappush(open_list, root)
    visited_nodes = {get_state_key(init_m, init_x): root}

    while open_list:
        node = heapq.heappop(open_list)
        if node.discarded:
            continue

        node.open = False

        if node.is_target:
            return node, visited_nodes
        
        enable_transitions = pn.get_enable_transitions(node.m)
        Qs = get_Qs(node.m, node.x)[0, enable_transitions]
        next_ms, next_xs, costs, timesteps = pn.get_nexts(node.m, node.x, enable_transitions)
        next_gs = node.g + costs
        next_fs = node.g - Qs
        next_times = node.time + timesteps

        for i, transition in enumerate(enable_transitions):
            next_state_key = get_state_key(next_ms[i], next_xs[i])
            visited_node = visited_nodes.get(next_state_key)
            is_target_ = is_target(next_ms[i])
            next_f = next_gs[i] if is_target_ else next_fs[i]

            if visited_node is None or visited_node.discarded:
                new_node = Node(
                    m=next_ms[i],
                    x=next_xs[i],
                    g=next_gs[i],
                    f=next_f,
                    time=next_times[i],
                    parent=node,
                    transition_from=transition,
                    is_target=is_target_
                )
                heapq.heappush(open_list, new_node)
                visited_nodes[next_state_key] = new_node
            elif visited_node.open:
                if next_times[i] > visited_node.time:
                    exchange = (np.minimum(visited_node.x + (next_times[i] - visited_node.time), pn.delay) < next_xs[i]).any()
                else:
                    exchange = (visited_node.x < np.minimum(next_xs[i] + (visited_node.time - next_times[i]), pn.delay)).any()
                
                if exchange:
                    visited_node.discarded = True
                    new_node = Node(
                        m=next_ms[i],
                        x=next_xs[i],
                        g=next_gs[i],
                        f=next_f,
                        time=next_times[i],
                        parent=node,
                        transition_from=transition,
                        is_target=is_target_
                    )
                    heapq.heappush(open_list, new_node)
                    visited_nodes[next_state_key] = new_node

                    '''
                    # 方案二: 不创建新节点 直接替换原来的节点 并重排优先队列
                    is_target_ = is_target(next_ms[i])
                    visited_node.g = next_gs[i]
                    visited_node.f = next_gs[i] if is_target_ else next_fs[i]
                    visited_node.time=next_times[i]
                    visited_node.parent = node
                    visited_node.transition_from = transition
                    visited_node.is_target=is_target_
                    heapq.heapify(open_list)'''


def improved_search_by_Q(
    init_m,
    init_x,
    pn,
    is_target,
    get_Qs,
    better_than,
):
    get_m_key = lambda m: np.array2string(m, max_line_width=np.inf)
    get_x_key = lambda m, x: np.array2string(x[(m * pn.delay) > 0], max_line_width=np.inf)

    root = Node(
        m=init_m, x=init_x,
        g=0, f=-np.inf, time=0,
        parent=None, transition_from=None,
        is_target=is_target(init_m)
    )
    open_list = []
    heapq.heappush(open_list, root)
    visited_nodes = defaultdict(dict)
    visited_nodes = {get_m_key(init_m): {get_x_key(init_m, init_x): root}}

    while open_list:
        node = heapq.heappop(open_list)

        if node.discarded:
            continue

        node.open = False

        if node.is_target:
            return node, visited_nodes

        enable_transitions = pn.get_enable_transitions(node.m)
        Qs = get_Qs(node.m, node.x)[0, enable_transitions]
        next_ms, next_xs, costs, timesteps = pn.get_nexts(node.m, node.x, enable_transitions)
        next_gs = node.g + costs
        next_fs = node.g - Qs
        next_times = node.time + timesteps

        for i, transition in enumerate(enable_transitions):
            next_m_key = get_m_key(next_ms[i])
            next_x_key = get_x_key(next_ms[i], next_xs[i])

            visited_nodes_with_same_m = visited_nodes.get(next_m_key)

            is_target_ = is_target(next_ms[i])
            next_f = next_gs[i] if is_target_ else next_fs[i]

            if visited_nodes_with_same_m is None:
                new_node = Node(
                    m=next_ms[i], x=next_xs[i],
                    g=next_gs[i], f=next_f, time=next_times[i],
                    parent=node,
                    transition_from=transition,
                    is_target=is_target_,
                )
                heapq.heappush(open_list, new_node)
                visited_nodes[next_m_key] = {}
                visited_nodes[next_m_key][next_x_key] = new_node
            else:
                used = False
                x_keys = list(visited_nodes_with_same_m.keys())
                for x_key in x_keys:
                    visited_node = visited_nodes_with_same_m[x_key]

                    if x_key == next_x_key:
                        if visited_node.open and next_gs[i] < visited_node.g:
                            visited_node.discarded = True
                            visited_nodes.get(next_m_key).pop(x_key)
                            if not used:
                                new_node = Node(
                                    m=next_ms[i], x=next_xs[i],
                                    g=next_gs[i], f=next_f, time=next_times[i],
                                    parent=node,
                                    transition_from=transition,
                                    is_target=is_target_,
                                )
                                heapq.heappush(open_list, new_node)
                                visited_nodes[next_m_key][next_x_key] = new_node
                                used = True
                        else:
                            used = True
                            break

                    else:
                        better_than_ = better_than(next_gs[i], next_xs[i], visited_node, pn.delay)

                        if better_than_ == -1:
                            used = True
                            break

                        if visited_node.open and better_than_ == 1:
                            visited_node.discarded = True
                            visited_nodes.get(next_m_key).pop(x_key)
                            if not used:
                                new_node = Node(
                                    m=next_ms[i], x=next_xs[i],
                                    g=next_gs[i], f=next_f, time=next_times[i],
                                    parent=node,
                                    transition_from=transition,
                                    is_target=is_target_,
                                )
                                heapq.heappush(open_list, new_node)
                                visited_nodes[next_m_key][next_x_key] = new_node
                                used = True

                if not used:
                    new_node = Node(
                        m=next_ms[i], x=next_xs[i],
                        g=next_gs[i], f=next_f, time=next_times[i],
                        parent=node,
                        transition_from=transition,
                        is_target=is_target_,
                    )
                    heapq.heappush(open_list, new_node)
                    visited_nodes[next_m_key][next_x_key] = new_node

    
def beam_search_by_Q(
        init_m,
        init_x,
        pn,
        is_target,
        get_Qs,
        k,
):
    get_state_key=lambda m, x: tuple(m)
    init_time = 0
    num = 0
    visited_nodes_with_key_ = defaultdict(list)
    visited_nodes = []
    open_list = []
    top_k_nodes = [
        Node(
            num = num,
            m=init_m, x=init_x,
            g=0, f=-np.inf, time=init_time,
            parent=None, transition_from=None,
            is_target=is_target(init_m)
        )
    ]
    while True:
        for node in top_k_nodes:
            node.open = True
            heapq.heappush(open_list, node)
            visited_nodes_with_key_[get_state_key(init_m, init_x)].append(node)
        while open_list:
            top_k_nodes = []
            while open_list and len(top_k_nodes) < k:
                top_k_node = heapq.heappop(open_list)
                if top_k_node.open and not top_k_node.discarded:
                    top_k_nodes.append(top_k_node)
            while open_list:
                node = heapq.heappop(open_list)
                node.discarded = True
            size = len(top_k_nodes)
            batched_ms = np.zeros((size,) + init_m.shape)
            batched_xs = np.zeros((size,) + init_x.shape)
            for i in range(size):
                batched_ms[i, :] = top_k_nodes[i].m
                batched_xs[i, :] = top_k_nodes[i].x
            batched_Qs = get_Qs(batched_ms, batched_xs).reshape(size, -1)
            for i in range(size):
                node = top_k_nodes[i]
                node.open = False
                if node.is_target:
                    return node,visited_nodes_with_key_
                enable_transitions = pn.get_enable_transitions(node.m)
                Qs = batched_Qs[i, enable_transitions]
                next_ms, next_xs, timesteps = pn.search_get_nexts(node.m, node.x, enable_transitions)
                next_gs = node.g + timesteps
                next_fs = node.g- Qs
                next_times = node.time + timesteps
                for j, transition in enumerate(enable_transitions):
                    num+=1
                    if num %1000 == 0:
                        print("num:", num,"f:",node.f,"g:",node.g,len(top_k_nodes))
                    next_state_key = get_state_key(next_ms[j], next_xs[j])
                    visited_nodes = visited_nodes_with_key_[next_state_key]
                    adding = True
                    for visited_node in visited_nodes:
                        if (np.minimum(visited_node.x + (next_gs[j] - visited_node.g), pn.delay) >= next_xs[j]).all():
                            adding = False
                            break
                    is_target_ = is_target(next_ms[j])
                    new_node = Node(
                            num = num,
                            m=next_ms[j],
                            x=next_xs[j],
                            g=next_gs[j],
                            f=next_gs[j] if is_target_ else next_fs[j],
                            time=next_times[j],
                            parent=node,
                            transition_from=transition,
                            is_target=is_target_
                        )
                    if adding:
                        heapq.heappush(open_list, new_node)
                    visited_nodes_with_key_[next_state_key].append(new_node)
                    
def beam_search_by_h(
        init_m,
        init_x,
        pn,
        is_target,
        get_h,
        k,
):
    get_state_key=lambda m, x: tuple(m)
    init_time = 0
    num = 0
    visited_nodes = []
    top_k_nodes = [
        Node(
            num = num,
            m=init_m, x=init_x,
            g=0, f=-np.inf, time=init_time,
            parent=None, transition_from=None,
            is_target=is_target(init_m)
        )
    ]
    visited_nodes_with_key_ = defaultdict(list)
    open_list = []
    while True:
        for node in top_k_nodes:
            node.open = True
            heapq.heappush(open_list, node)
            visited_nodes_with_key_[get_state_key(init_m, init_x)].append(node)
        while open_list:
            top_k_nodes = []
            while open_list and len(top_k_nodes) < k:
                top_k_node = heapq.heappop(open_list)
                if top_k_node.open and not top_k_node.discarded:
                    top_k_nodes.append(top_k_node)
            while open_list:
                node = heapq.heappop(open_list)
                node.discarded = True
            size = len(top_k_nodes)
            batched_ms = np.zeros((size,) + init_m.shape)
            batched_xs = np.zeros((size,) + init_x.shape)
            for i in range(size):
                batched_ms[i, :] = top_k_nodes[i].m
                batched_xs[i, :] = top_k_nodes[i].x
            for i in range(size):
                node = top_k_nodes[i]
                node.open = False
                if node.is_target:
                    return node,visited_nodes_with_key_
                enable_transitions = pn.get_enable_transitions(node.m)
                Qs = get_h(batched_ms[i], batched_xs[i])
                next_ms, next_xs, costs, timesteps = pn.get_nexts(node.m, node.x, enable_transitions)
                next_gs = node.g + costs
                next_fs = node.g + Qs
                next_times = node.time + timesteps
                for j, transition in enumerate(enable_transitions):
                    num+=1
                    if num %1000 == 0:
                        print("num:", num,"f:",node.f,"g:",node.g,len(top_k_nodes))
                    next_state_key = get_state_key(next_ms[j], next_xs[j])
                    visited_nodes = visited_nodes_with_key_[next_state_key]
                    adding = True
                    for visited_node in visited_nodes:
                        if (np.minimum(visited_node.x + (next_times[j] - visited_node.time), pn.delay) >= next_xs[j]).all():
                            adding = False
                            break
                    is_target_ = is_target(next_ms[j])
                    new_node = Node(
                            num = num,
                            m=next_ms[j],
                            x=next_xs[j],
                            g=next_gs[j],
                            f=next_gs[j] if is_target_ else next_fs,
                            time=next_times[j],
                            parent=node,
                            transition_from=transition,
                            is_target=is_target_
                        )
                    if adding:
                        heapq.heappush(open_list, new_node)
                    visited_nodes_with_key_[next_state_key].append(new_node)

def beam_search_by_Q_1(
        init_m,
        init_x,
        pn,
        is_target,
        get_Qs,
        k,
):
    get_state_key=lambda m, x: np.array2string(m, max_line_width=np.inf)
    init_time = 0
    num = 0
    visited_nodes = []
    top_k_nodes = [
        Node(
            m=init_m, x=init_x,
            g=0, f=-np.inf, time=init_time,
            parent=None, transition_from=None,
            is_target=is_target(init_m)
        )
    ]
    open_list = []
    while True:
        visited_nodes_with_key_ = defaultdict(list)
        for node in top_k_nodes:
            node.open = True
            heapq.heappush(open_list, node)
            visited_nodes_with_key_[get_state_key(init_m, init_x)].append(node)

        while open_list:

            while len(top_k_nodes):
                node = heapq.heappop(top_k_nodes)
                heapq.heappush(open_list, node)

            top_k_nodes = []
            while open_list and len(top_k_nodes) < k:
                top_k_node = heapq.heappop(open_list)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 
                if top_k_node.open and not top_k_node.discarded:
                    top_k_nodes.append(top_k_node)
            
            while len(open_list):
                node = heapq.heappop(open_list)
                node.discarded = True
            
            size = len(top_k_nodes)
            batched_ms = np.zeros((size,) + init_m.shape)
            batched_xs = np.zeros((size,) + init_x.shape)
            for i in range(size):
                batched_ms[i, :] = top_k_nodes[i].m
                batched_xs[i, :] = top_k_nodes[i].x

            batched_Qs = get_Qs(batched_ms, batched_xs).reshape(size, -1)

            for i in range(size):
                node = top_k_nodes[i]
                node.open = False
                if node.is_target:
                    return node,visited_nodes_with_key_
                
                enable_transitions = pn.get_enable_transitions(node.m)

                Qs = batched_Qs[i, enable_transitions]
                next_ms, next_xs, costs, timesteps = pn.get_nexts(node.m, node.x, enable_transitions)
                next_gs = node.g + costs
                next_fs = -Qs + node.g
                next_times = node.time + timesteps
                for j, transition in enumerate(enable_transitions):
                    num+=1
                    if num %1000 == 0:
                        print("num:", num,"f:",node.f,"g:",node.g,size)
                    next_state_key = get_state_key(next_ms[j], next_xs[j])
                    visited_nodes = visited_nodes_with_key_[next_state_key]
                    adding = True
                    for visited_node in visited_nodes:
                        if visited_node.discarded:
                            continue
                        if next_times[j] > visited_node.time:
                                    if (np.minimum(visited_node.x + (next_times[j] - visited_node.time), pn.delay) >= next_xs[j]).all():
                                        adding = False
                                        break
                                    else:
                                        visited_node.discarded = True
                        else:
                                    if (visited_node.x >= np.minimum(next_xs[j] + (visited_node.time - next_times[j]), pn.delay)).all():
                                        adding = False
                                        break
                                    else:
                                        visited_node.discarded = True
                    if adding:
                        is_target_ = is_target(next_ms[j])
                        new_node = Node(
                            m=next_ms[j],
                            x=next_xs[j],
                            g=next_gs[j],
                            f=next_gs[j] if is_target_ else next_fs[j],
                            time=next_times[j],
                            parent=node,
                            transition_from=transition,
                            is_target=is_target_
                        )
                        heapq.heappush(open_list, new_node)
                        visited_nodes_with_key_[next_state_key].append(new_node)
                
                    


def dynamic_A_star_search(
    init_m,
    init_x,
    pn,
    is_target,
    get_Qs,
    first_infering_time,
    ratio=1,
    time_limit=None,
    view=True
):
    get_state_key=lambda m, x: np.array2string(m, max_line_width=np.inf)
    max_infering_time = first_infering_time
    root = Node(
        m=init_m, x=init_x, 
        g=0, f=-np.inf, time=0,
        path_code="0",
        parent=None, transition_from=None,
        is_target=is_target(init_m)
    )
    open_list = []
    heapq.heappush(open_list, root)
    visited_nodes = {get_state_key(init_m, init_x): root}

    while True:
        last_time = time.time()
        while time.time() - last_time < (max_infering_time - 1e-1) and open_list:
            node = heapq.heappop(open_list)
            if node.discarded:
                continue
            node.open = False

            if node.is_target:
                return node

            enable_transitions = pn.get_enable_transitions(node.m)
            Qs = get_Qs(node.m, node.x)[0, enable_transitions]
            next_ms, next_xs, costs, timesteps = pn.get_nexts(node.m, node.x, enable_transitions)
            next_gs = node.g + costs
            next_fs = node.g - Qs
            next_times = node.time + timesteps

            best_idxs = set(next_fs.argsort()[:max(int(ratio*len(enable_transitions)), 1)])

            for i, transition in enumerate(enable_transitions):
                if i not in best_idxs:
                    continue
                next_state_key = get_state_key(next_ms[i], next_xs[i])
                visited_node = visited_nodes.get(next_state_key)
                is_target_ = is_target(next_ms[i])
                next_f = next_gs[i] if is_target_ else next_fs[i]

                if visited_node is None or visited_node.discarded:
                    new_node = Node(
                        m=next_ms[i],
                        x=next_xs[i],
                        g=next_gs[i],
                        f=next_f,
                        time=next_times[i],
                        parent=node,
                        transition_from=transition,
                        is_target=is_target_
                    )
                    node.children.append(new_node)
                    heapq.heappush(open_list, new_node)
                    visited_nodes[next_state_key] = new_node
                elif visited_node.open:
                    if next_times[i] > visited_node.time:
                        exchange = (np.minimum(visited_node.x + (next_times[i] - visited_node.time), pn.delay) < next_xs[i]).any()
                    else:
                        exchange = (visited_node.x < np.minimum(next_xs[i] + (visited_node.time - next_times[i]), pn.delay)).any()
                    
                    if exchange:
                        visited_node.discarded = True
                        new_node = Node(
                            m=next_ms[i],
                            x=next_xs[i],
                            g=next_gs[i],
                            f=next_f,
                            time=next_times[i],
                            parent=node,
                            transition_from=transition,
                            is_target=is_target_
                        )
                        node.children.append(new_node)
                        heapq.heappush(open_list, new_node)
                        visited_nodes[next_state_key] = new_node

        if view:
            print(time.time() - last_time, "/", max_infering_time)
        max_infering_time = 0
        while max_infering_time == 0:
            best_node = heapq.heappop(open_list)
            tmp = best_node
            if not best_node.discarded:
                while best_node.parent.time > root.time:
                    best_node = best_node.parent

                max_infering_time = best_node.time - root.time
        
        heapq.heappush(open_list, tmp)
        
        if time_limit:
            if best_node.time > time_limit:
                return None

        remove_except(root, best_node)

        if view:
            print(len(open_list))
            tmp = best_node
            str_ = ""
            while tmp is not root:
                str_ = pn.transition_names[tmp.transition_from] + '\n' + str_
                visited_nodes[get_state_key(tmp.m, tmp.x)] = tmp
                tmp = tmp.parent
            print(str_)

        root = best_node


def dynamic_A_star_search_no_preinfer(
    init_m,
    init_x,
    pn,
    is_target,
    get_Qs,
    ratio=1,
    time_limit=None,
    view=True
):
    get_state_key=lambda m, x: np.array2string(m, max_line_width=np.inf)
    root = Node(
        m=init_m, x=init_x, 
        g=0, f=0, time=0,
        path_code="0",
        parent=None, transition_from=None,
        is_target=is_target(init_m)
    )
    node = root
    while node.time <= root.time:
        enable_transitions = pn.get_enable_transitions(node.m)
        Qs = get_Qs(node.m, node.x)[0, enable_transitions]
        transition = enable_transitions[Qs.argmax()]
        next_m, next_x, cost, timestep = pn.get_nexts(node.m, node.x, [transition])
        next_m = next_m[0]
        next_x = next_x[0]
        cost = cost[0]
        timestep = timestep[0]
        new_node = Node(
            m=next_m,
            x=next_x,
            g=node.g + cost,
            f=0,
            time=node.time + timestep,
            parent=node,
            transition_from=transition,
            is_target=is_target(next_m)
        )
        node = new_node
        if view:
            print(pn.transition_names[transition])
    print()

    max_infering_time = node.time - root.time
    root = node
    open_list = []
    heapq.heappush(open_list, root)
    visited_nodes = {get_state_key(init_m, init_x): root}

    while True:
        last_time = time.time()
        while time.time() - last_time < (max_infering_time - 1e-1) and open_list:
            node = heapq.heappop(open_list)
            if node.discarded:
                continue
            node.open = False

            if node.is_target:
                return node

            enable_transitions = pn.get_enable_transitions(node.m)
            Qs = get_Qs(node.m, node.x)[0, enable_transitions]
            next_ms, next_xs, costs, timesteps = pn.get_nexts(node.m, node.x, enable_transitions)
            next_gs = node.g + costs
            next_fs = node.g - Qs
            next_times = node.time + timesteps

            best_idxs = set(next_fs.argsort()[:max(int(ratio*len(enable_transitions)), 1)])

            for i, transition in enumerate(enable_transitions):
                if i not in best_idxs:
                    continue
                next_state_key = get_state_key(next_ms[i], next_xs[i])
                visited_node = visited_nodes.get(next_state_key)
                is_target_ = is_target(next_ms[i])
                next_f = next_gs[i] if is_target_ else next_fs[i]

                if visited_node is None or visited_node.discarded:
                    
                    new_node = Node(
                        m=next_ms[i],
                        x=next_xs[i],
                        g=next_gs[i],
                        f=next_f,
                        time=next_times[i],
                        parent=node,
                        transition_from=transition,
                        is_target=is_target_
                    )
                    node.children.append(new_node)
                    heapq.heappush(open_list, new_node)
                    visited_nodes[next_state_key] = new_node
                elif visited_node.open:
                    if next_times[i] > visited_node.time:
                        exchange = (np.minimum(visited_node.x + (next_times[i] - visited_node.time), pn.delay) < next_xs[i]).any()
                    else:
                        exchange = (visited_node.x < np.minimum(next_xs[i] + (visited_node.time - next_times[i]), pn.delay)).any()
                    
                    if exchange:
                        visited_node.discarded = True
                        new_node = Node(
                            m=next_ms[i],
                            x=next_xs[i],
                            g=next_gs[i],
                            f=next_f,
                            time=next_times[i],
                            parent=node,
                            transition_from=transition,
                            is_target=is_target_
                        )
                        node.children.append(new_node)
                        heapq.heappush(open_list, new_node)
                        visited_nodes[next_state_key] = new_node

        if view:
            print(time.time() - last_time, "/", max_infering_time)
        max_infering_time = 0
        while max_infering_time == 0:
            best_node = heapq.heappop(open_list)
            tmp = best_node
            if not best_node.discarded:
                while best_node.parent.time > root.time:
                    best_node = best_node.parent

                max_infering_time = best_node.time - root.time
        
        heapq.heappush(open_list, tmp)
        
        if time_limit:
            if best_node.time > time_limit:
                return None

        remove_except(root, best_node)

        if view:
            print(len(open_list))
            tmp = best_node
            str_ = ""
            while tmp is not root:
                str_ = pn.transition_names[tmp.transition_from] + '\n' + str_
                visited_nodes[get_state_key(tmp.m, tmp.x)] = tmp
                tmp = tmp.parent
            print(str_)

        root = best_node


def quick_search_by_h(
    init_m,
    init_x,
    pn,
    is_target,
    get_h,
):
    get_state_key = lambda m, x: np.array2string(m, max_line_width=np.inf)
    root = Node(
        m=init_m, x=init_x,
        g=0, f=0, time=0,
        parent=None, transition_from=None,
        is_target=is_target(init_m)
    )
    open_list = []
    heapq.heappush(open_list, root)
    visited_nodes = {get_state_key(init_m, init_x): root}

    while open_list:
        node = heapq.heappop(open_list)
        if node.discarded:
            continue
        node.open = False

        if node.is_target:
            return node, visited_nodes
        
        enable_transitions = pn.get_enable_transitions(node.m)
        next_ms, next_xs, costs, timesteps = pn.get_nexts(node.m, node.x, enable_transitions)
        next_gs = node.g + costs
        next_times = node.time + timesteps

        for i, transition in enumerate(enable_transitions):
            next_state_key = get_state_key(next_ms[i], next_xs[i])
            visited_node = visited_nodes.get(next_state_key)
            is_target_ = is_target(next_ms[i])
            next_f = next_gs[i] if is_target_ else next_gs[i] + get_h(next_ms[i], next_xs[i])

            if visited_node is None or visited_node.discarded:
                new_node = Node(
                    m=next_ms[i],
                    x=next_xs[i],
                    g=next_gs[i],
                    f=next_f,
                    time=next_times[i],
                    parent=node,
                    transition_from=transition,
                    is_target=is_target_
                )
                heapq.heappush(open_list, new_node)
                visited_nodes[next_state_key] = new_node
            elif visited_node.open:
                if next_times[i] > visited_node.time:
                    exchange = (np.minimum(visited_node.x + (next_times[i] - visited_node.time), pn.delay) < next_xs[i]).any()
                else:
                    exchange = (visited_node.x < np.minimum(next_xs[i] + (visited_node.time - next_times[i]), pn.delay)).any()
                
                if exchange:
                    visited_node.discarded = True
                    new_node = Node(
                        m=next_ms[i],
                        x=next_xs[i],
                        g=next_gs[i],
                        f=next_f,
                        time=next_times[i],
                        parent=node,
                        transition_from=transition,
                        is_target=is_target_
                    )
                    heapq.heappush(open_list, new_node)
                    visited_nodes[next_state_key] = new_node


def improved_search_by_h(
    init_m,
    init_x,
    pn,
    is_target,
    get_h,
    better_than,
):
    get_m_key = lambda m: np.array2string(m, max_line_width=np.inf)
    get_x_key = lambda m, x: np.array2string(x[(m * pn.delay) > 0], max_line_width=np.inf)

    root = Node(
        m=init_m, x=init_x,
        g=0, f=get_h(init_m, init_x), time=0,
        parent=None, transition_from=None,
        is_target=is_target(init_m)
    )
    open_list = []
    heapq.heappush(open_list, root)
    visited_nodes = defaultdict(dict)
    visited_nodes = {get_m_key(init_m): {get_x_key(init_m, init_x): root}}

    while open_list:
        node = heapq.heappop(open_list)

        if node.discarded:
            continue

        node.open = False

        if node.is_target:
            return node, visited_nodes

        enable_transitions = pn.get_enable_transitions(node.m)
        next_ms, next_xs, costs, timesteps = pn.get_nexts(node.m, node.x, enable_transitions)
        next_gs = node.g + costs
        next_times = node.time + timesteps

        for i, transition in enumerate(enable_transitions):
            next_m_key = get_m_key(next_ms[i])
            next_x_key = get_x_key(next_ms[i], next_xs[i])

            visited_nodes_with_same_m = visited_nodes.get(next_m_key)

            is_target_ = is_target(next_ms[i])
            next_f = next_gs[i] if is_target_ else next_gs[i] + get_h(next_ms[i], next_xs[i])

            if visited_nodes_with_same_m is None:
                new_node = Node(
                    m=next_ms[i], x=next_xs[i],
                    g=next_gs[i], f=next_f, time=next_times[i],
                    parent=node,
                    transition_from=transition,
                    is_target=is_target_,
                )
                heapq.heappush(open_list, new_node)
                visited_nodes[next_m_key] = {}
                visited_nodes[next_m_key][next_x_key] = new_node
            else:
                used = False
                x_keys = list(visited_nodes_with_same_m.keys())
                for x_key in x_keys:
                    visited_node = visited_nodes_with_same_m[x_key]

                    if x_key == next_x_key:
                        if visited_node.open and next_gs[i] < visited_node.g:
                            visited_node.discarded = True
                            visited_nodes.get(next_m_key).pop(x_key)
                            if not used:
                                new_node = Node(
                                    m=next_ms[i], x=next_xs[i],
                                    g=next_gs[i], f=next_f, time=next_times[i],
                                    parent=node,
                                    transition_from=transition,
                                    is_target=is_target_,
                                )
                                heapq.heappush(open_list, new_node)
                                visited_nodes[next_m_key][next_x_key] = new_node
                                used = True
                        else:
                            used = True
                            break

                    else:
                        better_than_ = better_than(next_gs[i], next_xs[i], visited_node, pn.delay)

                        if better_than_ == -1:
                            used = True
                            break

                        if visited_node.open and better_than_ == 1:
                            visited_node.discarded = True
                            visited_nodes.get(next_m_key).pop(x_key)
                            if not used:
                                new_node = Node(
                                    m=next_ms[i], x=next_xs[i],
                                    g=next_gs[i], f=next_f, time=next_times[i],
                                    parent=node,
                                    transition_from=transition,
                                    is_target=is_target_,
                                )
                                heapq.heappush(open_list, new_node)
                                visited_nodes[next_m_key][next_x_key] = new_node
                                used = True

                if not used:
                    new_node = Node(
                        m=next_ms[i], x=next_xs[i],
                        g=next_gs[i], f=next_f, time=next_times[i],
                        parent=node,
                        transition_from=transition,
                        is_target=is_target_,
                    )
                    heapq.heappush(open_list, new_node)
                    visited_nodes[next_m_key][next_x_key] = new_node


def dws(
    init_m,
    init_x,
    pn,
    is_target,
    get_h,
    high,
    max_size,
    max_vertexes,
    max_top
):
    get_state_key = lambda m, x: np.array2string(m, max_line_width=np.inf)
    root = Node(
        m=init_m, x=init_x,
        g=0, f=get_h(init_m, init_x), time=0,
        parent=None, transition_from=None,
        is_target=is_target(init_m),
        depth=0
    )
    open_list = []
    heapq.heappush(open_list, root)
    visited_nodes = {get_state_key(init_m, init_x): root}

    bottom_depth = 0
    top_depth = high
    num_nodes_in_depth_ = defaultdict(int)
    num_explored_nodes_in_depth_ = defaultdict(int)
    num_nodes_in_depth_[0] = 1
    min_f_in_depth_ = [np.inf for _ in range(high + 1)]
    min_f_in_depth_[0] = root.f

    while open_list:
        if num_explored_nodes_in_depth_[bottom_depth] >= num_nodes_in_depth_[bottom_depth]:
            bottom_depth += 1
            top_depth += 1
            min_f_in_depth_.append(np.inf)

        node = heapq.heappop(open_list)
        tmp = []
        while node.discarded or node.depth >= top_depth or node.depth < bottom_depth:
            if node.depth >= top_depth and not node.discarded:
                tmp.append(node)
            node = heapq.heappop(open_list)

        for node_ in tmp:
            heapq.heappush(open_list, node_)

        num_explored_nodes_in_depth_[node.depth] += 1
        node.open = False

        if node.is_target:
            return node, visited_nodes

        enable_transitions = pn.get_enable_transitions(node.m)
        next_ms, next_xs, costs, timesteps = pn.get_nexts(node.m, node.x, enable_transitions)
        next_gs = node.g + costs
        next_times = node.time + timesteps

        Ls = np.zeros_like(costs)
        deadlocks = np.zeros_like(costs)
        for i in range(len(enable_transitions)):
            next_m = next_ms[i]
            next_x = next_xs[i]
            next_m_enable_transitions = pn.get_enable_transitions(next_m).tolist()
            if not next_m_enable_transitions:
                if not is_target(next_m):
                    deadlocks[i] = 1
                    Ls[i] = np.inf
            else:
                Ls[i] = min((pn.delay - next_x)[next_m_enable_transitions]) + timesteps[i]

        for i in Ls.argsort():
            if deadlocks[i]:
                continue
            transition = enable_transitions[i]

            next_state_key = get_state_key(next_ms[i], next_xs[i])
            visited_node = visited_nodes.get(next_state_key)
            is_target_ = is_target(next_ms[i])
            new_f = next_gs[i] if is_target_ else next_gs[i] + get_h(next_ms[i], next_xs[i])

            if visited_node is None or visited_node.discarded:
                if (num_nodes_in_depth_[node.depth + 1] - num_explored_nodes_in_depth_[node.depth + 1]) < max_size or \
                    new_f < min_f_in_depth_[node.depth + 1]:
                    new_node = Node(
                        m=next_ms[i],
                        x=next_xs[i],
                        g=next_gs[i],
                        f=new_f,
                        time=next_times[i],
                        parent=node,
                        transition_from=transition,
                        is_target=is_target_,
                        depth=node.depth + 1
                    )
                    heapq.heappush(open_list, new_node)
                    visited_nodes[next_state_key] = new_node
                    node.children.append(new_node)
                    num_nodes_in_depth_[node.depth + 1] += 1
                    min_f_in_depth_[node.depth + 1] = min(min_f_in_depth_[node.depth + 1], new_f)

            elif visited_node.open:
                if next_times[i] > visited_node.time:
                    exchange = (np.minimum(visited_node.x + (next_times[i] - visited_node.time), pn.delay) < next_xs[i]).any()
                else:
                    exchange = (visited_node.x < np.minimum(next_xs[i] + (visited_node.time - next_times[i]), pn.delay)).any()
                
                if exchange:
                    visited_node.discarded = True
                    new_node = Node(
                        m=next_ms[i],
                        x=next_xs[i],
                        g=next_gs[i],
                        f=new_f,
                        time=next_times[i],
                        parent=node,
                        transition_from=transition,
                        is_target=is_target_,
                        depth=node.depth + 1
                    )
                    heapq.heappush(open_list, new_node)
                    visited_nodes[next_state_key] = new_node
                    node.children.append(new_node)
                    min_f_in_depth_[node.depth + 1] = min(min_f_in_depth_[node.depth + 1], new_f)

            if len(node.children) > max_vertexes:
                break

        if num_nodes_in_depth_[top_depth] >= max_top:
            top_depth += 1
            bottom_depth += 1
            min_f_in_depth_.append(np.inf)


def dws_by_Q(
        init_m,
        init_x,
        pn,
        is_target,
        get_Qs,
        high,
        max_size,
        max_vertexes,
        max_top
):
    get_state_key = lambda m, x: np.array2string(m, max_line_width=np.inf)
    root = Node(
        m=init_m, x=init_x,
        g=0, f=-np.inf, time=0,
        parent=None, transition_from=None,
        is_target=is_target(init_m),
        depth=0
    )
    open_list = []
    heapq.heappush(open_list, root)
    visited_nodes = {get_state_key(init_m, init_x): root}

    bottom_depth = 0
    top_depth = high
    num_nodes_in_depth_ = defaultdict(int)
    num_explored_nodes_in_depth_ = defaultdict(int)
    num_nodes_in_depth_[0] = 1
    min_f_in_depth_ = [np.inf for _ in range(high + 1)]
    min_f_in_depth_[0] = root.f

    while open_list:
        if num_nodes_in_depth_[bottom_depth] - num_explored_nodes_in_depth_[bottom_depth] == 0:
            bottom_depth += 1
            top_depth += 1
            min_f_in_depth_.append(np.inf)

        node = heapq.heappop(open_list)

        tmp = deque()
        while node.discarded or node.depth >= top_depth or node.depth < bottom_depth:
            if node.depth >= top_depth and not node.discarded:
                tmp.append(node)

            if open_list:
                node = heapq.heappop(open_list)
            else:
                node = None
                break

        if node is None:
            node = tmp.popleft()
            bottom_depth += 1
            top_depth += 1
            min_f_in_depth_.append(np.inf)

        while tmp:
            heapq.heappush(open_list, tmp.popleft())

        num_explored_nodes_in_depth_[node.depth] += 1
        node.open = False

        if node.is_target:
            return node, visited_nodes

        enable_transitions = pn.get_enable_transitions(node.m)
        Qs = get_Qs(node.m, node.x)[0, enable_transitions]
        next_ms, next_xs, costs, timesteps = pn.get_nexts(node.m, node.x, enable_transitions)
        next_gs = node.g + costs
        next_fs = node.g - Qs
        next_times = node.time + timesteps

        Ls = np.zeros_like(costs)
        deadlocks = np.zeros_like(costs)
        for i in range(len(enable_transitions)):
            next_m = next_ms[i]
            next_x = next_xs[i]
            next_m_enable_transitions = pn.get_enable_transitions(next_m).tolist()
            if not next_m_enable_transitions:
                if not is_target(next_m):
                    deadlocks[i] = 1
                    Ls[i] = np.inf
            else:
                Ls[i] = min((pn.delay - next_x)[next_m_enable_transitions]) + timesteps[i]

        for i in Ls.argsort():
            if deadlocks[i]:
                continue
            transition = enable_transitions[i]

            next_state_key = get_state_key(next_ms[i], next_xs[i])
            visited_node = visited_nodes.get(next_state_key)
            is_target_ = is_target(next_ms[i])
            new_f = next_gs[i] if is_target_ else next_fs[i]

            if visited_node is None or visited_node.discarded:
                if (num_nodes_in_depth_[node.depth + 1]) < max_size or \
                        new_f < min_f_in_depth_[node.depth + 1]:
                    new_node = Node(
                        m=next_ms[i],
                        x=next_xs[i],
                        g=next_gs[i],
                        f=new_f,
                        time=next_times[i],
                        parent=node,
                        transition_from=transition,
                        is_target=is_target_,
                        depth=node.depth + 1
                    )
                    heapq.heappush(open_list, new_node)
                    visited_nodes[next_state_key] = new_node
                    node.children.append(new_node)
                    num_nodes_in_depth_[node.depth + 1] += 1
                    min_f_in_depth_[node.depth + 1] = min(min_f_in_depth_[node.depth + 1], new_f)

            elif visited_node.open:
                if next_times[i] > visited_node.time:
                    exchange = (np.minimum(visited_node.x + (next_times[i] - visited_node.time), pn.delay) < next_xs[
                        i]).any()
                else:
                    exchange = (visited_node.x < np.minimum(next_xs[i] + (visited_node.time - next_times[i]),
                                                            pn.delay)).any()

                if exchange:
                    visited_node.discarded = True
                    num_nodes_in_depth_[visited_node.depth] -= 1
                    if (num_explored_nodes_in_depth_[node.depth + 1]) < max_size or \
                            new_f < min_f_in_depth_[node.depth + 1]:
                        new_node = Node(
                            m=next_ms[i],
                            x=next_xs[i],
                            g=next_gs[i],
                            f=new_f,
                            time=next_times[i],
                            parent=node,
                            transition_from=transition,
                            is_target=is_target_,
                            depth=node.depth + 1
                        )
                        heapq.heappush(open_list, new_node)
                        visited_nodes[next_state_key] = new_node
                        node.children.append(new_node)
                        num_nodes_in_depth_[node.depth + 1] += 1
                        min_f_in_depth_[node.depth + 1] = min(min_f_in_depth_[node.depth + 1], new_f)

            if len(node.children) > max_vertexes:
                break

        if (num_nodes_in_depth_[top_depth] - num_explored_nodes_in_depth_[top_depth]) >= max_top:
            top_depth += 1
            bottom_depth += 1
            min_f_in_depth_.append(np.inf)

import time

def search_by_Q_test_1(
        init_m,
        init_x,
        pn,
        is_target,
        get_Qs
):
    get_m_key = lambda m: tuple(m)
    num=0
    root = Node(
        num = num,
        m=init_m, x=init_x,
        g=0, f=-np.inf, time=0,
        parent=None, transition_from=None,
        is_target=is_target(init_m)
    )

    open_list = []
    targets = []           
    heapq.heappush(open_list, root)
    visited_nodes = defaultdict(dict)
    visited_nodes = {get_m_key(init_m):[root]}
    while open_list:       
        node = heapq.heappop(open_list)
        if node.discarded:
            continue
        if node.is_target:
            print("num:", num+1)
            return node, visited_nodes
        
        enable_transitions = pn.get_enable_transitions(node.m)
        Qs = get_Qs(node.m, node.x)[enable_transitions]
        if node.g >= 0 and node.g < 100:
            pn.delay = np.array([0,2,2,2,1000,17,2,39,2,0,0,2,34,2,1000,2,2,44,2,0,0,2,35,2,1000,39,2,22,2,0,0,0,0,0,0,2,2,2,2,2,2,2,2,0,0,0,0,0])

        next_ms, next_xs, costs, timesteps = pn.get_nexts(node.m, node.x, enable_transitions)
        next_gs = np.round(node.g + costs, 1)
        next_fs = np.round(node.g - Qs, 1)
        next_times = node.time + timesteps
        for i, transition in enumerate(enable_transitions):
            next_m_key = get_m_key(next_ms[i])
            visited_nodes_with_same_m = visited_nodes.get(next_m_key)
            is_target_ = is_target(next_ms[i])
            next_f = next_gs[i] if is_target_ else next_fs[i]
            old_node_flag =False
            if visited_nodes_with_same_m is None:       
                new_node = Node(
                    num = num,
                    m=next_ms[i], x=next_xs[i],
                    g=next_gs[i], f=next_f, time=next_times[i],
                    parent=node,
                    transition_from=transition,
                    is_target=is_target_
                )
                heapq.heappush(open_list, new_node)
                visited_nodes.update({next_m_key : [new_node]})
                num +=1
                if num %1000 == 0:
                    print("num:", num,"f:",next_f,"g:",next_gs[i])
            else:
                for visited_node in visited_nodes_with_same_m:  
                    if not visited_node.discarded:
                        if (visited_node.x + (next_gs[i] - visited_node.g) >= next_xs[i]).all():
                                old_node_flag = True
                                break
                new_node = Node(
                            num = num,
                            m=next_ms[i], x=next_xs[i],
                            g=next_gs[i], f=next_f, time=next_times[i],
                            parent=node,
                            transition_from=transition,
                            is_target=is_target_
                        )
                num +=1
                if num %1000 == 0:
                    print("num:", num,"f:",next_f,"g:",next_gs[i])
                visited_nodes[next_m_key].append(new_node)
                if  old_node_flag :
                    new_node.discarded = True
                else:
                    heapq.heappush(open_list, new_node)
            
                
def search_by_h(
        init_m,
        init_x,
        pn,
        is_target,
        get_h  
):
    
    get_m_key = lambda m: tuple(m)
    num=0
    root = Node(
        m=init_m, x=init_x,
        num = num,
        g=0, f=-np.inf, time=0,
        parent=None, transition_from=None,
        is_target=is_target(init_m)
    )
    open_list = []
    targets = []           
    heapq.heappush(open_list, root)
    visited_nodes = defaultdict(dict)
    visited_nodes = {get_m_key(init_m):[root]}
    old_node_flag =False
    while open_list:       
        node = heapq.heappop(open_list)
        if num %1000 == 0:
                print("num:", num,"f:",node.f,"g:",node.g,len(open_list))
        if node.is_target:
            print("num:", num+1)
            return node, visited_nodes
        enable_transitions = pn.get_enable_transitions(node.m)
        if node.g >= 0 and node.g < 100:
            pn.delay = np.array([0,2,2,2,1000,17,2,39,2,0,0,2,34,2,1000,2,2,44,2,0,0,2,35,2,1000,39,2,22,2,0,0,0,0,0,0,2,2,2,2,2,2,2,2,0,0,0,0,0])
        else:
             pn.delay = np.array([0,2,2,2,17,17,2,39,2,0,0,2,34,2,2,2,2,44,2,0,0,2,35,2,39,39,2,22,2,0,0,0,0,0,0,2,2,2,2,2,2,2,2,0,0,0,0,0])

        next_ms, next_xs, costs, timesteps = pn.get_nexts(node.m, node.x, enable_transitions)
        for i, transition in enumerate(enable_transitions):
            h = get_h(next_ms[i], next_xs[i])
            next_gs = np.round(node.g + costs[i],1)
            next_fs = np.round(next_gs + h,1)
            next_times = node.time + timesteps[i]
            next_m_key = get_m_key(next_ms[i])
            visited_nodes_with_same_m = visited_nodes.get(next_m_key)
            is_target_ = is_target(next_ms[i])
            next_f = next_gs if is_target_ else next_fs
            old_node_flag =False
            num += 1 
            if visited_nodes_with_same_m is None:   
                new_node = Node(
                    m=next_ms[i], x=next_xs[i],
                    num = num,
                    g=next_gs, f=next_f, time=next_times,
                    parent=node,
                    transition_from=transition,
                    is_target=is_target_
                )
                heapq.heappush(open_list, new_node)
                visited_nodes.update({next_m_key : [new_node]})
                   
            else:
                for visited_node in visited_nodes_with_same_m:  
                    if not visited_node.discarded:
                        if (visited_node.x + (next_gs - visited_node.g) >= next_xs[i]).all():
                                old_node_flag = True
                                break

                new_node = Node(
                            m=next_ms[i], x=next_xs[i],
                            num = num,
                            g=next_gs, f=next_f, time=next_times,
                            parent=node,
                            transition_from=transition,
                            is_target=is_target_
                        )
                
                visited_nodes[next_m_key].append(new_node)
                
                if not old_node_flag :
                    heapq.heappush(open_list, new_node)
                else:
                    new_node.discarded = True

def search_by_h_star(
        init_m,
        init_x,
        pn,
        is_target,
        get_h,
        k
):
    get_m_key = lambda m: tuple(m)
    num = 0
    root = Node(
        m=init_m, x=init_x,
        num=num,
        g=0, f=-np.inf, time=0,
        parent=None, transition_from=None,
        is_target=is_target(init_m)
    )
    open_list = []
    targets = []
    heapq.heappush(open_list, root)
    visited_nodes = defaultdict(dict)
    visited_nodes = {get_m_key(init_m): [root]}
    old_node_flag = False

    while open_list:
        if len(open_list) > k:
            open_list = heapq.nsmallest(k, open_list)
            heapq.heapify(open_list)

        node = heapq.heappop(open_list)
        if num % 1000 == 0:
            print("num:", num, "f:", node.f, "g:", node.g, len(open_list))
        if node.is_target:
            print("num:", num + 1)
            return node, visited_nodes
        enable_transitions = pn.get_enable_transitions(node.m)
        next_ms, next_xs, costs, timesteps = pn.get_nexts(node.m, node.x, enable_transitions)
        for i, transition in enumerate(enable_transitions):
            h = get_h(next_ms[i], next_xs[i])
            next_gs = node.g + costs[i]
            next_fs =  h  
            next_times = node.time + timesteps[i]
            next_m_key = get_m_key(next_ms[i])
            visited_nodes_with_same_m = visited_nodes.get(next_m_key)
            is_target_ = is_target(next_ms[i])
            next_f = next_gs if is_target_ else next_fs
            old_node_flag = False
            num += 1
            if visited_nodes_with_same_m is None:
                new_node = Node(
                    m=next_ms[i], x=next_xs[i],
                    num=num,
                    g=next_gs, f=next_f, time=next_times,
                    parent=node,
                    transition_from=transition,
                    is_target=is_target_
                )
                if len(open_list) < k or new_node.f < open_list[-1].f:
                    heapq.heappush(open_list, new_node)
                visited_nodes.update({next_m_key: [new_node]})
            else:
                for visited_node in visited_nodes_with_same_m:
                    if not visited_node.discarded:
                        if (visited_node.x + (next_gs - visited_node.g) >= next_xs[i]).all():
                            old_node_flag = True
                            break

                new_node = Node(
                    m=next_ms[i], x=next_xs[i],
                    num=num,
                    g=next_gs, f=next_f, time=next_times,
                    parent=node,
                    transition_from=transition,
                    is_target=is_target_
                )
                visited_nodes[next_m_key].append(new_node)

                if not old_node_flag:
                    if len(open_list) < k or new_node.f < open_list[-1].f:
                        heapq.heappush(open_list, new_node)
                else:
                    new_node.discarded = True

    return None, visited_nodes
            

def search_by_Q_test(
        init_m,
        init_x,
        pn,
        is_target,
        get_Qs
):
    
    get_m_key = lambda m: tuple(m)
    get_x_g_key = lambda m, x, g: tuple(x[(m * pn.delay) > 0])+ (g,)

    root = Node(
        m=init_m, x=init_x,
        g=0, f=-np.inf, time=0,
        parent=None, transition_from=None,
        is_target=is_target(init_m)
    )
    open_list = []
    heapq.heappush(open_list, root) 
    visited_nodes = defaultdict(dict)
    visited_nodes = {get_m_key(init_m): {get_x_g_key(init_m, init_x,0): root}}
    num = 0

    while open_list:
        node = heapq.heappop(open_list)
        if num %1000 == 0:
            print("num:", num,"f:",node.f,"g:",node.g)
        if node.discarded:
            continue

        node.open = False
        
        if node.is_target:
            print("num:", num+1)
            return node, visited_nodes
        
        enable_transitions = pn.get_enable_transitions(node.m)
        
        Qs = get_Qs(node.m, node.x)[enable_transitions]
        next_ms, next_xs, costs, timesteps = pn.get_nexts(node.m, node.x, enable_transitions)
        next_gs = node.g + costs
        next_fs = node.g - Qs
        next_times = node.time + timesteps
        for i, transition in enumerate(enable_transitions):
            next_m_key = get_m_key(next_ms[i])
            next_x_key = get_x_g_key(next_ms[i], next_xs[i],node.g + costs[i])
            visited_nodes_with_same_m = visited_nodes.get(next_m_key)
            is_target_ = is_target(next_ms[i])
            next_f = next_gs[i] if is_target_ else next_fs[i]
            if visited_nodes_with_same_m is None:
                new_node = Node(
                    m=next_ms[i], x=next_xs[i],
                    g=next_gs[i], f=next_f, time=next_times[i],
                    parent=node,
                    transition_from=transition,
                    is_target=is_target_
                )
                heapq.heappush(open_list, new_node)
                visited_nodes[next_m_key] = {}
                visited_nodes[next_m_key][next_x_key] = new_node
                num += 1
            else:
                x_keys = list(visited_nodes_with_same_m.keys())
                for x_key in x_keys:
                    visited_node = visited_nodes_with_same_m[x_key]
                    if np.any(next_xs[i]+next_gs[i] < visited_node.x+visited_node.g):
                        if visited_node.open and visited_node.g >= next_gs[i] and np.all(
                           visited_node.x <= next_xs[i]):
                            visited_node.discarded = True
                        visited_nodes.get(next_m_key).pop(x_key)
                        new_node = Node(
                            m=next_ms[i], x=next_xs[i],
                            g=next_gs[i], f=next_f, time=next_times[i],
                            parent=node,
                            transition_from=transition,
                            is_target=is_target_
                        )
                        heapq.heappush(open_list, new_node)
                        visited_nodes[next_m_key][next_x_key] = new_node
                        num += 1
def search_by_h_test(
        init_m,
        init_x,
        pn,
        is_target,
        get_h
):
    
    get_m_key = lambda m: tuple(m)
    get_x_g_key = lambda m, x, g: tuple(x[(m * pn.delay) > 0])+ (g,)

    root = Node(
        m=init_m, x=init_x,
        g=0, f=-np.inf, time=0,
        parent=None, transition_from=None,
        is_target=is_target(init_m)
    )
    open_list = []
    heapq.heappush(open_list, root)
    visited_nodes = defaultdict(dict)
    visited_nodes = {get_m_key(init_m): {get_x_g_key(init_m, init_x,0): root}}
    num = 0

    while open_list:
        node = heapq.heappop(open_list)
        if num %1000 == 0:
            print("num:", num,"f:",node.f,"g:",node.g)
        if node.discarded:
            continue

        node.open = False
        
        if node.is_target:
            print("num:", num+1)
            return node, visited_nodes
        
        enable_transitions = pn.get_enable_transitions(node.m)
        
        next_ms, next_xs, costs, timesteps = pn.get_nexts(node.m, node.x, enable_transitions)
        for i, transition in enumerate(enable_transitions):

            h = get_h(next_ms[i], next_xs[i])
            next_gs = node.g + costs[i]
            next_fs = node.g + h
            next_times = node.time + timesteps[i]
            next_m_key = get_m_key(next_ms[i])
            next_x_key = get_x_g_key(next_ms[i], next_xs[i],0)
            visited_nodes_with_same_m = visited_nodes.get(next_m_key)
            is_target_ = is_target(next_ms[i])
            next_f = next_gs if is_target_ else next_fs
            if visited_nodes_with_same_m is None:
                new_node = Node(
                    m=next_ms[i], x=next_xs[i],
                    g=next_gs, f=next_f, time=next_times,
                    parent=node,
                    transition_from=transition,
                    is_target=is_target_
                )
                heapq.heappush(open_list, new_node)
                visited_nodes[next_m_key] = {next_x_key:new_node}
                num += 1
            else:
                x_keys = list(visited_nodes_with_same_m.keys())
                for x_key in x_keys:
                    visited_node = visited_nodes_with_same_m[x_key]
                    if np.any(next_xs[i]+next_gs < visited_node.x+visited_node.g):
                        if visited_node.open and visited_node.g >= next_gs and np.all(
                           visited_node.x <= next_xs[i]):
                            visited_node.discarded = True
                        visited_nodes.get(next_m_key).pop(x_key)
                        new_node = Node(
                            m=next_ms[i], x=next_xs[i],
                            g=next_gs, f=next_f, time=next_times,
                            parent=node,
                            transition_from=transition,
                            is_target=is_target_
                        )
                        heapq.heappush(open_list, new_node)
                        visited_nodes[next_m_key].update({next_x_key:new_node})
                        num += 1


def reinforcement_learning_search(
        init_m,
        init_x,
        pn,
        is_target,
        get_Qs,
        is_deadlock
):
    root = Node(
        m=init_m, x=init_x,
        g=0, f=-np.inf, time=0,
        parent=None, transition_from=None,
        is_target=is_target(init_m),
        is_deadlock = is_deadlock(init_m)
    )
    open_next = []
    heapq.heappush(open_next, root)
    visited_nodes = []
    num = 0
    while open_next:
        node = heapq.heappop(open_next)
        if node.is_target:
            return node, visited_nodes
        if num %100 == 0:
            print("num:", num,"f:",node.f,"g:",node.g)
        enable_transitions = pn.get_enable_transitions(node.m)
        Qs = get_Qs(node.m, node.x)[0, enable_transitions]
        i = np.argmax(Qs)
        next_ms, next_xs, costs, timesteps = pn.get_nexts(node.m, node.x, enable_transitions)
        transition = enable_transitions[i]
        is_target_ = is_target(next_ms[i])
        is_deadlock_ = is_deadlock(next_ms[i])
        next_g = node.g + costs[i]
        next_f = node.g - Qs[i]
        print(next_f,next_g,Qs[i],costs[i])
        next_time = node.time + timesteps[i]
        next_f = next_g if is_target_ else next_f

        new_node = Node(
            m=next_ms[i],
            x=next_xs[i],
            g=next_g,
            f=next_f,
            time=next_time,
            parent=node,
            transition_from=transition,
            is_target=is_target_,
            is_deadlock=is_deadlock_
        )
        if not new_node.is_deadlock:
            heapq.heappush(open_next, new_node)
        visited_nodes.append(new_node)
        num+=1



def reinforcement_learning_search_with_noloop(
               init_m,
        init_x,
        pn,
        is_target,
        get_Qs
):
    
    get_m_key = lambda m: tuple(m)
    get_x_key = lambda m, x: tuple(x[(m * pn.delay) > 0])

    root = Node(
        m=init_m, x=init_x,
        g=0, f=-np.inf, time=0,
        parent=None, transition_from=None,
        is_target=is_target(init_m)
    )
    open_list = []
    heapq.heappush(open_list, root)
    visited_nodes = defaultdict(dict)
    visited_nodes = {get_m_key(init_m): {get_x_key(init_m, init_x): root}}
    num = 0

    while open_list:
        node = heapq.heappop(open_list)
        if num %500 == 0:
            print("num:", num,"f:",node.f,"g:",node.g)
        if node.discarded:
            continue
        
        if node.is_target:
            print("num:", num+1)
            return node, visited_nodes
        
        enable_transitions = pn.get_enable_transitions(node.m)
        Qs = get_Qs(node.m, node.x)[0, enable_transitions]
        if node.loop:
            for x in range(node.loop):
                i = np.argmax(Qs)
                Qs[i] -= 1000

        i = np.argmax(Qs)
        next_ms, next_xs, costs, timesteps = pn.get_nexts(node.m, node.x, enable_transitions)
        transition = enable_transitions[i]
        is_target_ = is_target(next_ms[i])
        next_m_key = get_m_key(next_ms[i])
        next_x_key = get_x_key(next_ms[i], next_xs[i])
        visited_nodes_with_same_m = visited_nodes.get(next_m_key)
        next_g = node.g + costs[i]
        next_f = node.g - Qs[i]
        next_time = node.time + timesteps[i]
        next_f = next_g if is_target_ else next_f
        if visited_nodes_with_same_m is None:
                new_node = Node(
                            m=next_ms[i],
                            x=next_xs[i],
                            g=next_g,
                            f=next_f,
                            time=next_time,
                            parent=node,
                            transition_from=transition,
                            is_target=is_target_,
                            )
                heapq.heappush(open_list, new_node)
                visited_nodes[next_m_key] = {}
                visited_nodes[next_m_key][next_x_key] = new_node
                num += 1
        else:
                visited_nodes_with_same_m_x = visited_nodes_with_same_m.get(next_x_key)
                if visited_nodes_with_same_m_x is None:
                    new_node = Node(
                            m=next_ms[i],
                            x=next_xs[i],
                            g=next_g,
                            f=next_f,
                            time=next_time,
                            parent=node,
                            transition_from=transition,
                            is_target=is_target_,
                            )
                    heapq.heappush(open_list, new_node)
                    visited_nodes[next_m_key][next_x_key] = new_node
                    num += 1
                else:
                    new_node = visited_nodes_with_same_m_x
                    new_node.loop += 1
                    heapq.heappush(open_list, new_node)
                    num += 1


