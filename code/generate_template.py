import numpy as np
from pathlib import Path

from data_generate.pn_dataset import PNDataset
from data_generate.save_pn_as_files import save_pn_as_files
from data_generate.train_data_generate import train_data_generate
from pn.timed_pn_env import TimedPNEnv

class CustomizedTimePN(TimedPNEnv):
        
        def cost_fn(self, m, timesteps, transitions):
            return timesteps 

def obs_parser(obs):
        return obs

if __name__ == "__main__":
    path = Path("./data/train_data/sub_test3")
    pn=CustomizedTimePN.timed_petri_net_input(path)
                
    obj_fn_name = ['train_sub_data_5_9_21'][0]
    save_pn_as_files(pn = pn,path=path / obj_fn_name)
    
    m, x, Q, h, p = train_data_generate(
    init_m = pn.m_0, init_x = pn.x, pn =pn, 
    is_target = lambda marking: np.all(marking >= pn.m_target),
    target_mute = True,
    path=path / obj_fn_name)
    
    pn_dataset = PNDataset.load_and_process(path / obj_fn_name, "Q", obs_parser=obs_parser)
    pn_dataset.save(path / obj_fn_name) 

