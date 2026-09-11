import torch
import time
import os
import numpy as np
from pathlib import Path
from pn.timed_pn_env import TimedPNEnv
from models import PNWrapper
from value_based_rl.run import val_episode
from value_based_rl.value_based_policies import DQNActionSelector
from search.search import search_by_Q_test_1, beam_search_by_Q, search_by_h, search_by_h_test, search_by_Q, beam_search_by_Q_1, reinforcement_learning_search, search_by_Q_test
from search.apf_search import quick_search_by_h_apf, search_by_h_apf_test
from models import PNCN
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
class Config:

    num_classes=2
    in_channel=4
    num_pnc_layers=9
    hidden_channel=128 
    expand_ratio=0.25

    device = "cuda:0"

    num_iters = 30
    batch_size = 128
    val_period = 20
    gamma = 0.9997

    soft_update_tau = 0.1
    randomness = 0.3
    learning_rate = 1e-4
    warmup_randomness = 0.5 

    do_log_print_to_screen = True
    do_log_save_to_file = True
    do_figure_save = True
    do_train_visualized = True

    buffer_whether_filter_data = True
    buffer_train_real_reward = False

    val_start_period = 0

    model_save_period = [20, 40, 60, 80, 100]

    rd_seed = 1020

    val_env_max_time = 1000
    max_time = 1000

    step_cost =0.1

    num_val_envs = 3

    patience = 100


    model_type_is_rl = False

    figure_save_path = "./figure/rl/"
    log_save_path = "./log/rl/"

    model_save_path = Path("./data/model/reinforcement_learning")    
    
    data_path = Path("./data/train_data/test")  

    decline_val_epoch = 40
    randomness_down_step_radio = 0.005
    randomness_min = 0.05
    buffer_capacity = 2**17
    visualized_val_begin =5
    visualized_train_begin = 0
    cur_time = time.strftime("%Y_%m_%d_%H_%M_%S", time.localtime())
    model_save_path = model_save_path/cur_time 




def better_than0(node_new_g, node_new_x, node_old, delay):

    node_old_x = node_old.x.copy()

    if node_new_g > node_old.g:
        node_new_x = np.maximum(node_new_x - (node_new_g - node_old.g), 0)

    elif node_new_g < node_old.g:
        node_old_x = np.maximum(node_old_x - (node_old.g - node_new_g), 0)

    masked_timed_mask = (node_old.m * delay) > 0
    if (node_new_x[masked_timed_mask] == node_old_x[masked_timed_mask]).all():
        return -1
    elif (node_new_x[masked_timed_mask] <= node_old_x[masked_timed_mask]).all():
        return -1
    elif (node_new_x[masked_timed_mask] >= node_old_x[masked_timed_mask]).all():
        return 1
    else:
        return 0


def better_than1(node_new_g, node_new_x, node_old, delay):

    if node_new_g != node_old.g:
        return 0

    masked_timed_mask = (node_old.m * delay) > 0
    if (node_new_x[masked_timed_mask] >= node_old.x[masked_timed_mask]).all():
        return 1
    elif (node_new_x[masked_timed_mask] <= node_old.x[masked_timed_mask]).all():
        return -1
    else:
        return 0


def better_than2(node_new_g, node_new_x, node_old, delay):
    return 0


def better_than3(node_new_g, node_new_x, node_old, delay):
    return 1 if node_new_g < node_old.g else -1


def better_than4(node_new_g, node_new_x, node_old, delay):
    return -1


def better_than5(node_new_g, node_new_x, node_old, delay):

    node_old_x = node_old.x.copy()

    if node_new_g < node_old.g:
        node_new_x = np.minimum(node_new_x + (node_old.g - node_new_g), delay)

    elif node_new_g > node_old.g:
        node_old_x = np.minimum(node_old_x + (node_new_g - node_old.g), delay)

    masked_timed_mask = (node_old.m * delay) > 0
    if (node_new_x[masked_timed_mask] == node_old_x[masked_timed_mask]).all():
        return -1
    elif (node_new_x[masked_timed_mask] <= node_old_x[masked_timed_mask]).all():
        return -1
    elif (node_new_x[masked_timed_mask] >= node_old_x[masked_timed_mask]).all():
        return 1
    else:
        return 0


def better_than6(node_new_g, node_new_x, node_old, delay):

    node_old_x = node_old.x.copy()

    if node_new_g < node_old.g:
        node_new_x = np.minimum(node_new_x + (node_old.g - node_new_g), delay)

    elif node_new_g > node_old.g:
        node_old_x = np.minimum(node_old_x + (node_new_g - node_old.g), delay)

    masked_timed_mask = (node_old.m * delay) > 0

    if (node_new_x[masked_timed_mask] == node_old_x[masked_timed_mask]).all():
        return -1
    elif (node_new_x[masked_timed_mask] <= node_old_x[masked_timed_mask]).all():
        return -1
    elif (node_new_x[masked_timed_mask] >= node_old_x[masked_timed_mask]).all():
        return 1
    else:
        return -1


def better_than7(node_new_g, node_new_x, node_old, delay):

    node_old_x = node_old.x.copy()

    if node_new_g > node_old.g:
        exchange = (np.minimum(node_old_x + (node_new_g - node_old.g), delay) < node_new_x).any()
    else:
        exchange = (node_old_x < np.minimum(node_new_x + (node_old.g - node_new_g), pn.delay)).any()

    return 1 if exchange else -1



class CustomizedTimePN(TimedPNEnv):
    def cost_fn(self, m, timesteps, transitions):
        return timesteps + (self.deadlock and not self.achieved) * 1000
        
def timed_petri_net_input(C_pre_path,C_post_path,
                                  place_names_path,
                                  m0_path,m_target_path,
                                  delay_path,
                                  transition_names_path):
        C_pre = np.loadtxt(C_pre_path,dtype = 'int16')
        C_post = np.loadtxt(C_post_path,dtype = 'int16')
        place_names = np.loadtxt(place_names_path,dtype = 'int16')
        m0 = np.loadtxt(m0_path,dtype = 'int16')
        m_target = np.loadtxt(m_target_path,dtype = 'int16')
        delay = np.loadtxt(delay_path,dtype = 'int16')
        ransition_names = np.loadtxt(transition_names_path,dtype = 'int16')
        return C_pre,C_post,place_names,m0,m_target,delay,ransition_names

if __name__ == "__main__":

    config =Config()
    data_path = Path("./data/train_data/test")  
    env=CustomizedTimePN.timed_petri_net_input(data_path)  
    
    env.reset()

    pncn = PNCN(
        num_classes = config.num_classes,
        in_channel = config.in_channel,
        num_pnc_layers = config.num_pnc_layers,
        hidden_channel = config.hidden_channel, 
        expand_ratio = config.expand_ratio,
    )

    pretrained_model = torch.load(config.pretrained_model_path, map_location="cpu") if config.pretrained_model_path else pncn
    model = PNWrapper(pretrained_model, torch.FloatTensor(env.C_stack), torch.FloatTensor(env.C_t_stack),torch.FloatTensor(env.C_pre)).to(config.device)
    if config.model_type_is_rl:
        model = model.model
   
    m_target = env.m_target
    delay = env.delay
    init_m = env.m
    init_x = env.x
    is_target = lambda m: np.all(m >= env.m_target)
    is_deadlock = lambda m: not (np.expand_dims(m, 1) >= env.C_pre).all(0).any()

    def get_Qs(m, x):
        if m.ndim == 1:
            model_inp = np.zeros((1,) + m.shape + (4,), np.float32)
        else:
            model_inp = np.zeros(m.shape + (4,), np.float32)
        model_inp[:, :, 0] = m
        model_inp[:, :, 1] = m_target
        model_inp[:, :, 2] = x
        model_inp[:, :, 3] = delay
        with torch.no_grad():
            Qs = model(torch.as_tensor(model_inp).to(config.device)).cpu().numpy()
        return Qs

    import time
    start_time = time.time()
    """ node, visited_nodes = search_by_h(
        init_m=init_m,
        init_x=init_x,
        pn=env,
        is_target=is_target,
        # better_than=better_than5,
        get_h=get_h_fun_2,        
        #get_h=lambda ms, xs: 0  # Dijkstra
    ) """

    """node, visited_nodes = search_by_Q_test_1(
        init_m=init_m,
        init_x=init_x,
        pn=env,
        is_target=is_target,
        #better_than=better_than5,
        #get_Qs=get_h_fun_1,
        #get_Qs=lambda ms, xs: np.zeros((env.num_transitions))  # Dijkstra
    )"""
    node, visited_nodes = search_by_Q(
        init_m=init_m,
        init_x=init_x,
        pn=env,
        is_target=is_target,
        get_h = get_Qs,
    )

    time_cost = time.time() - start_time

    """ node_ = node
    transitions = []
    while node_:
        transitions.append(node_.transition_from)
        node_ = node_.parent
    transitions.pop()    
    transitions.reverse()
    print(transitions)
    for transition in transitions:
        env.step(transition) """
    print("g:", node.g)
    print("time:", node.time)
    print("计算时间:", time_cost)
    print("扩展结点数:", sum(len(values) for values in visited_nodes.values()))
