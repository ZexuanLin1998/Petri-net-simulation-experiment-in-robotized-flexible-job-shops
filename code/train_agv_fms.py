import torch
import torch.nn as nn
import os
import time
import logger.logger as log
from torch.utils.data.dataloader import DataLoader
from models import PNCN
from supervised_learning.train import train

class Config:

    seed = 90

    num_classes = 2
    in_channel = 4 
    num_pnc_layers = 5
    hidden_channel = 64
    expand_ratio = 0.25

    batch_size = 512
    val_batch_size = 512
    test_batch_size = 512

    epoch = 5000

    do_train = True
    do_test = False

    do_log_print_to_screen = True
    do_log_save_to_file = True
    do_figure_save = False
    do_train_visualized = False

    visualized_begin = 0  

    train_val_ratio = [0.9, 0.1]                

    weight_decay = 1e-4    
    lr_range = [1e-3]               

    max_patience = 8192                   

    loss_fn = nn.SmoothL1Loss(reduction='sum')  


    pretrained_model_path = None
    device = "cuda:0"                     

    model_save_path = "./data/model/supervised_learning/"  
    figure_save_path = "./figure/vl/"
    log_save_path = "./log/vl/"

    model_name = ["model_","model_test"]
    cur_time = time.strftime("%Y_%m_%d_%H_%M_%S", time.localtime())
    model_name = model_name
    model_save_path = model_save_path + cur_time +'/'
    dirs = ["./data/train_data/test/train_data_000-666_optimal/dataset",
            "./data/train_data/test/train_data/dataset",
            "./data/train_data/test/train_data_777_optimal/dataset",
            ]
    test_dirs = ["./data/train_data/test/train_data_777_optimal/dataset",
                 ]        
    os.makedirs(model_save_path, exist_ok=True)
    os.makedirs(figure_save_path, exist_ok=True)
    if do_train and (do_log_save_to_file or do_train_visualized):
        log_save_path = log_save_path + cur_time + '_111'+'/'
        os.makedirs(log_save_path, exist_ok=True)

    def criterion(self, outputs = None, labels =None):
        diff = torch.abs(outputs - labels)
        return (diff / (torch.abs(labels) + 1e-1)).sum()
class Data:
    def __init__(self, config):
        self.config = config
        self.train_C_t_stacks = []
        self.train_C_stacks = []
        self.train_C_pre = []
        self.val_C_t_stacks = []
        self.val_C_stacks = []
        self.val_C_pre = []
        self.test_C_t_stacks = []
        self.test_C_stacks = []
        self.test_C_pre = []
        self.loaders = {
            "train": [],
            "val": [],
            "test": []
        }

    def get_train_val_test_data(self):
        datasets = [torch.load(dir_) for dir_ in self.config.dirs]
        test_datasets = [torch.load(dir_) for dir_ in self.config.test_dirs]
        sizes = [len(dataset) for dataset in datasets]

        logger.info(f"data_number:{sum(sizes)}")
        train_set_sizes = [int(size * self.config.train_val_ratio[0]) for size in sizes]
        val_set_sizes = [int(size * self.config.train_val_ratio[1]) for size in sizes]
        
        for i, dataset in enumerate(datasets):
            train_set, val_set, test_set = torch.utils.data.random_split(
                dataset,
                [
                train_set_sizes[i], 
                val_set_sizes[i], 
                len(dataset) - train_set_sizes[i] - val_set_sizes[i]
                ], 
                None
            )

            self.loaders["train"].append(DataLoader(
                train_set, 
                batch_size=self.config.batch_size, 
                shuffle=True, 
                pin_memory=False
            ))
            self.loaders["val"].append(DataLoader(
                val_set, 
                batch_size=self.config.val_batch_size, 
                shuffle=False, 
                pin_memory=False
            ))
            self.loaders["test"].append(DataLoader(
                test_set, 
                batch_size=self.config.test_batch_size, 
                shuffle=False, 
                pin_memory=False
            ))
            self.train_C_t_stacks.append(dataset.C_t_stack)
            self.train_C_stacks.append(dataset.C_stack)
            self.train_C_pre.append(dataset.C_pre)

        for i, test_dataset in enumerate(test_datasets):
            _, _, test_set = torch.utils.data.random_split(
                test_dataset,
                [
                0, 
                0, 
                len(test_dataset)
                ], 
                None
            )

            self.loaders["test"].append(DataLoader(
                test_set, 
                batch_size=self.config.test_batch_size, 
                shuffle=False, 
                num_workers=0, 
                pin_memory=False
            ))
            self.train_C_t_stacks.append(test_dataset.C_t_stack)
            self.train_C_stacks.append(test_dataset.C_stack)
            self.train_C_pre.append(test_dataset.C_pre)

        self.val_C_t_stacks = self.train_C_t_stacks
        self.val_C_stacks = self.train_C_stacks
        self.val_C_pre = self.train_C_pre
        self.test_C_t_stacks = self.train_C_t_stacks
        self.test_C_stacks = self.train_C_stacks
        self.test_C_pre = self.train_C_pre

def get_parameter_number(net):
    total_num = sum(p.numel() for p in net.parameters())
    trainable_num = sum(p.numel() for p in net.parameters() if p.requires_grad)
    return {'Total': total_num, 'Trainable': trainable_num}
import cProfile
if __name__ == "__main__":

    config = Config() 
    torch.manual_seed(config.seed)
    torch.set_printoptions(profile="full")
    logger = log.load_logger(config)   
    data_gainer = Data(config)
    model = PNCN(
        num_classes = config.num_classes,
        in_channel = config.in_channel,
        num_pnc_layers = config.num_pnc_layers,
        hidden_channel = config.hidden_channel, 
        expand_ratio = config.expand_ratio,
    )              
    pretrained_model = torch.load(config.pretrained_model_path, map_location="cpu") if config.pretrained_model_path else model                                                                                                                                                                                                                                                                                
    try:
        data_gainer.get_train_val_test_data()
        logger.info(f"model_parameter_number:{get_parameter_number(pretrained_model)}")
        train(
            model = pretrained_model,
            config = config,
            data_gainer = data_gainer,
            logger = logger
        )
    except Exception:
        logger.error("Run Error", exc_info=True)