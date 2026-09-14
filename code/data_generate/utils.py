import numpy as np


def helper(
    place_names, 
    transition_names, 
    delay_of_place_named,
    post_place_names_of_transition_named, 
    pre_place_names_of_transition_named
):

    idx_of_place_named = {}
    idx_of_transition_named = {}

    for i, place_name in enumerate(place_names):
        idx_of_place_named[place_name] = i

    for i, transition_name in enumerate(transition_names):
        idx_of_transition_named[transition_name] = i

    delay = np.zeros(len(place_names), int)
    for place_name, delay_ in delay_of_place_named.items():
        delay[idx_of_place_named[place_name]] = delay_

    num_places = len(place_names)
    num_transitions = len(transition_names)
    C_post = np.zeros([num_places, num_transitions], int)
    for transition_name, post_place_names in post_place_names_of_transition_named.items():
        for post_place_name in post_place_names:
            C_post[idx_of_place_named[post_place_name], idx_of_transition_named[transition_name]] = 1

    C_pre = np.zeros([num_places, num_transitions], int)
    for transition_name, pre_place_names in pre_place_names_of_transition_named.items():
        for pre_place_name in pre_place_names:
            C_pre[idx_of_place_named[pre_place_name], idx_of_transition_named[transition_name]] = 1

    return idx_of_place_named, C_pre, C_post, delay
