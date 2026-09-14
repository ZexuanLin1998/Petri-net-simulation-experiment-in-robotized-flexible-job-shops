import gym
import numpy as np
import pandas as pd
from pathlib import Path

class TimedPNEnv(gym.Env):
    """
    Observation:
        Type: Box(num_places, 4)
        Num	Observation                 Min         Max
        0	current number of tokens    0           inf
        1   target number of tokens     0           inf
        2   time experienced            0           inf
        3   delay                       0           inf

    Actions:
        Type: Discrete(num_transitions)
        i.e. Transitions
    """
    metadata = {}
    
    def __init__(
        self, 
        C_pre, 
        C_post, 
        place_names=None, 
        m_0=None, 
        m_target=None, 
        delay=None, 
        transition_names=None
    ):
        self.C_pre = C_pre
        self.C_post = C_post
        self.C_Matrix = self.C_post - self.C_pre
        self.C_stack = None
        self.C_t_stack = None
        self.place_names = place_names
        self.transition_names = transition_names
        self.idx_of_transition_named = {transition_name: idx for idx, transition_name in enumerate(transition_names)}
        self.idx_of_place_named = {place_name: idx for idx, place_name in enumerate(place_names)}

        self.m_0 = m_0
        self.m_target_0 = m_target
        self.m = None
        self.m_target = m_target
        self.last_m = None

        self._num_places, self._num_transitions = C_pre.shape

        self.delay = delay
        self.x = np.zeros(self.num_places, dtype=np.float32)
        self.time = 0
        self.num_steps = 0
        self.max_time = None

        self.out_of_time = None
        self.achieved = None
        self.deadlock = None

        self.last_act = None

        low = np.zeros((self.num_places, 4), dtype=np.float32)
        high = np.ones((self.num_places, 4), dtype=np.float32) * np.finfo(np.float32).max
        self.observation_space = gym.spaces.Box(low, high, dtype=np.float32)
        self.action_space = gym.spaces.Discrete(self.num_transitions)

        self.seen_place_idxs = list(range(self._num_places))
        self.flag =0
        self.np_random = None
        self.seed()
    
    def set_max_time(self, max_time):
        self.max_time = max_time

    def get_m_0_m_target_delay(self,init_random = False):
        if self.m_0 is None or self.m_target_0 is None or self.delay is None:
            raise NotImplementedError
        if init_random :
            max_number =  20
            probability_max = np.random.uniform(0.5 ,1)
            number_range_max = int(max_number *probability_max*probability_max)
            test1 = np.random.randint(0, number_range_max)
            test2 = np.random.randint(0, number_range_max)
            test3 = np.random.randint(0, number_range_max)
            if self.flag :
                test2=test1
                test3=test1
                self.flag=0
            else:
                self.flag=1
            if test1==0 and test2 ==0 and test3 ==0:
                test1 = 1
            self.m_0[0]=test1
            self.m_0[11]=test2
            self.m_0[22]=test3
            self.m_target_0[10]=test1
            self.m_target_0[21]=test2
            self.m_target_0[32]=test3 
        print(self.m_0[0],self.m_0[11],self.m_0[22])
        return self.m_0, self.m_target_0, self.delay
    
    def cost_fn(
        self, 
        m, 
        steps, 
        transitions
    ):
        raise NotImplementedError
    
    def reward_fn(
        self, 
        step, 
        action
    ):
        
        return -self.cost_fn(self.m, np.array([step]), action)[0]

    def reward_fn_new(
        self,
        m,
        step,
        action
    ):
        return -self.cost_fn_new(m, np.array([step]), action)[0]

    def cost_fn_new(self, m, timesteps, transitions):
        return timesteps
    

    def set_sub_goal(self,sub_goal):
        pass
    
    def reset(self,init_random = False):
        m_0, m_target_0, delay = self.get_m_0_m_target_delay(init_random)
        self.m = m_0.copy()
        self.m_target = m_target_0.copy()
        self.delay = delay.copy()
        self.last_m = None
        self.last_act = None

        if self.C_stack is None:
            self.C_stack = np.zeros((4,) + self.C_pre.shape)
            self.C_stack[0][self.delay != 0] = self.C_pre[self.delay != 0]
            self.C_stack[1][self.delay != 0] = self.C_post[self.delay != 0]
            self.C_stack[2][self.delay == 0] = self.C_pre[self.delay == 0]
            self.C_stack[3][self.delay == 0] = self.C_post[self.delay == 0] 
            self.C_t_stack = self.C_stack.transpose([0, 2, 1]).copy()

        self.time = 0
        self.num_steps = 0
        self.out_of_time = False if self.max_time is None else self.time >= self.max_time
        self.achieved = np.all(self.m >= self.m_target)
        self.deadlock = not (np.expand_dims(self.m, 1) >= self.C_pre).all(0).any()

        obs_T = np.empty((4, self.num_places), dtype=np.float32)
        obs_T[:] = self.m, self.m_target, self.x, self.delay
        return obs_T.T

    def step(self, action):
        obs_T = np.empty((4, self.num_places), dtype=np.float32)
        reward = 0
        self.last_m = self.m.copy()
        if np.all(self.m >= self.C_pre[:, action]):
            step = np.max((self.C_pre[:, action] >= 1) * (self.delay - self.x))
            self.x = np.minimum(self.x + step, self.delay)
            self.m = self.m + (self.C_post - self.C_pre)[:, action]
            self.x *= (self.m > 0)
            self.x *= (self.C_post[:, action] == 0)
            self.time += step
            self.num_steps += 1
            self.out_of_time = False if self.max_time is None else self.time >= self.max_time
            self.achieved = np.all(self.m >= self.m_target)
            self.deadlock = not (np.expand_dims(self.m, 1) >= self.C_pre).all(0).any()
            reward = self.reward_fn(step, action)
        self.last_act = action
        obs_T[:] = self.m, self.m_target, self.x, self.delay
        if self.achieved:
            info = {}
        elif self.out_of_time:
            info = {"TimeLimit.truncated": True}
        else:
            info = {}

        '''tmp = self.m[self.m_target > 0].copy()
        self.m[self.m_target > 0] -= tmp
        self.m_target[self.m_target > 0] -= tmp'''
        """ if (self.deadlock):
            print(self.m)
            print('deadlock')
        if (self.out_of_time):
            print('out_of_time') """
        """ if self.achieved :
            reward += 50  """
        return obs_T.T, reward, self.achieved or self.deadlock or self.out_of_time, info
    def seed(self, seed=None):
        self.np_random, seed = gym.utils.seeding.np_random(seed)
        return [seed]
    
    def render(self, mode='human'):
        print("================================= time:", int(self.time), "=================================")
        if self.last_act is not None:
            if self.transition_names:
                print("After firing " + self.transition_names[self.last_act])
            else:
                print("After firing t" + str(self.last_act))
        print("place name          |num_tokens           |time experienced           |delay")
        print("========================================" + "=" * len(str(int(self.time))) + "==================================")
        for i in range(self.m.shape[0]):
            if self.m[i] > 0:
                print(
                    ("p" + str(i) if self.place_names is None else self.place_names[i]).ljust(20) + "|",
                    str(self.m[i].item()).ljust(20) + "|",
                    str(self.x[i].item()).ljust(26) + "|",
                    str(self.delay[i].item())
                )
        print("========================================" + "=" * len(str(int(self.time))) + "==================================\n")
    
    def get_enable_transitions(self, m):
        return (m[:,None] >= self.C_pre).all(0).nonzero()[0]
    
    def get_next_state(self, m, x, action):
        obs_T = np.empty((4, self.num_places), dtype=np.float32)
        reward = 0
        if np.all(m >= self.C_pre[:, action]):
            step = np.max((self.C_pre[:, action] >= 1) * (self.delay - x))
            x = np.minimum(x + step, self.delay)
            m = m + self.C_Matrix[:, action]
            x *= (m > 0)
            x *= (self.C_post[:, action] == 0)
            reward = self.reward_fn_new(m, step, action)
        obs_T[:] = m, self.m_target, x, self.delay
        return obs_T.T, reward
    def get_nexts(
        self, 
        m, 
        x, 
        transitions
    ):
        next_ms = np.expand_dims(m, 1) + (self.C_post - self.C_pre)[:, transitions]
        timesteps = np.max((self.C_pre[:, transitions] >= 1) * np.expand_dims(self.delay - x, 1), 0)
        next_xs = np.minimum(np.expand_dims(x, 1) + np.expand_dims(timesteps, 0), np.expand_dims(self.delay, 1)) * \
                  (next_ms > 0) * (self.C_post[:, transitions] == 0)
        costs = self.cost_fn(m, timesteps, transitions)
        return next_ms.T, next_xs.T,costs,timesteps
    def search_get_nexts(
        self, 
        m, 
        x, 
        transitions
    ):
        next_ms = m[:,None] + self.C_Matrix[:, transitions]
        timesteps = np.max((self.C_pre[:, transitions] >= 1) * (self.delay-x)[:,None], 0)
        next_xs = np.minimum(x[:,None] + timesteps[None,:], self.delay[:,None]) * \
                  (next_ms > 0) * (self.C_post[:, transitions] == 0)
        
        return next_ms.T, next_xs.T, timesteps
    def add_place(self, place_name, in_transition_names, out_transition_names, num_tokens):
        self.idx_of_place_named[place_name] = len(self.place_names)
        self.place_names.append(place_name)

        self.C_pre = np.r_[self.C_pre, np.zeros((1, self.num_transitions), dtype=np.float32)]
        self.C_pre[-1, [self.idx_of_transition_named[transition_name] for transition_name in out_transition_names]] = 1
        self.C_post = np.r_[self.C_post, np.zeros((1, self.num_transitions), dtype=np.float32)]
        self.C_post[-1, [self.idx_of_transition_named[transition_name] for transition_name in in_transition_names]] = 1

        self._num_places, self._num_transitions = self.C_pre.shape

        self.m_0 = np.r_[self.m_0, float(num_tokens)]
        self.m_target_0 = np.r_[self.m_target_0, 0.0]
        self.delay = np.r_[self.delay, 0.0]
        self.x = np.zeros(self.num_places, dtype=np.float32)

        low = np.zeros((self.num_places, 4), dtype=np.float32)
        high = np.ones((self.num_places, 4), dtype=np.float32) * np.finfo(np.float32).max
        self.observation_space = gym.spaces.Box(low, high, dtype=np.float32)
        self.action_space = gym.spaces.Discrete(self.num_transitions)

    @property
    def num_places(self):
        return self._num_places

    @property
    def num_transitions(self):
        return self._num_transitions

    @classmethod
    def load(cls, path):
        path = Path(path)
        C_pre = np.loadtxt(str(path / "C_pre.csv"), dtype=int, delimiter=',')
        C_post = np.loadtxt(str(path / "C_post.csv"), dtype=int, delimiter=',')
        places_info = pd.read_csv(path / "places_info.csv", index_col=0)
        place_names = places_info["place_name"].tolist()
        m_0 = places_info["m_0"].values
        m_target = places_info["m_target"].values
        delay = places_info["delay"].values
        return cls(
            C_post=C_post, C_pre=C_pre,
            place_names=place_names, 
            delay=delay,
            m_0=m_0, m_target=m_target
        )
    
    @classmethod
    def timed_petri_net_input(cls,path):
        C_pre = np.loadtxt(str(path / "c.pre.txt"),dtype = 'int16')
        C_post = np.loadtxt(str(path / "c.post.txt"),dtype = 'int16')
        place_names = np.loadtxt(str(path / "place_names.txt"),dtype = 'int16')
        m_0 = np.loadtxt(str(path / "m0.txt"),dtype = 'int16')
        m_target = np.loadtxt(str(path / "m_target.txt"),dtype = 'int16')
        delay = np.round(np.loadtxt(str(path / "delay.txt"), dtype='float'), 1)
        transition_names = np.loadtxt(str(path / "transition_names.txt"),dtype = 'int16')
        return cls(
            C_post=C_post, C_pre=C_pre,
            place_names=place_names, 
            delay=delay,
            m_0=m_0, m_target=m_target,
            transition_names = transition_names
        )
