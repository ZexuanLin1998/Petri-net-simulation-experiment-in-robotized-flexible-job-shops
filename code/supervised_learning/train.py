import torch
import torch.optim as optim
import pandas as pd
from pathlib import Path
from itertools import zip_longest
import numpy as np
from torch.optim.lr_scheduler import CosineAnnealingLR ,ExponentialLR



def output_and_label_print(outputs,labels):
    print_time = 0        
    for output,label in zip(outputs,labels):
        print_time +=1
        out = torch.where(output<1)
        print('outputs:',output[out].cpu().numpy(),label[out].cpu().numpy())
        if print_time>10:
            print_time = 0
            break

def train(
    model, 
    config,
    data_gainer,
    logger
): 
    model.to(config.device)
    min_val_criterion = float("inf")
    min_test_criterion = float("inf")
    current_epoch = 0
    optimizer = None
    best_state_dict = None
    if config.do_train_visualized:
        import visdom
        vis = visdom.Visdom(env='train_model2')

    for lr in config.lr_range:

        patience = config.max_patience

        if optimizer:
            for param_group in optimizer.param_groups:
                param_group['lr'] = lr
            scheduler = CosineAnnealingLR(optimizer, T_max =  200)
            model.load_state_dict(best_state_dict)
            """ logger.info(
                    f"state_weight:{state_weight[0]}"
                    f"action_weight:{action_weight[0]}") """
        else:
            optimizer = optim.Adam(lr=lr, params=model.parameters(), eps=1e-8 ,weight_decay=config.weight_decay)
            
            scheduler = CosineAnnealingLR(optimizer, T_max =  1000)
        for epoch in range(current_epoch,config.epoch):
            logger.info(f"Epoch {epoch}/{config.epoch}")

            train_criterion = 0.0
            total_num_valid_preds = 1e-7
            num_updates = 0
            model.train()
            for datas in zip_longest(*data_gainer.loaders["train"]):
                optimizer.zero_grad()
                num_valid_preds = 0
                loss = torch.tensor(0.0).to(config.device)
                for idx, data in enumerate(datas):
                    inputs, labels = data if data else next(iter(data_gainer.loaders["train"][idx]))
                    inputs, labels = inputs.to(config.device), labels.to(config.device)
                    outputs,_,_= model(x=inputs, C_t_stack=data_gainer.train_C_t_stacks[idx].to(config.device), 
                                                        C_stack=data_gainer.train_C_stacks[idx].to(config.device),
                                                        C_pre = data_gainer.train_C_pre[idx].to(config.device))
                    outputs = outputs.squeeze()
                    enable_mask = (labels != 1).float()

                    outputs = torch.where(enable_mask.logical_not(), labels, outputs)
                    num_valid_preds += enable_mask.sum().item()
                    loss += config.loss_fn(outputs, labels)
                    train_criterion += (config.criterion(outputs,labels)).item()              
                total_num_valid_preds += num_valid_preds
                loss /= num_valid_preds 
                loss.backward()
                optimizer.step()
                scheduler.step()
                num_updates += 1
                """ print(f"lr:{optimizer.param_groups[0]['lr']},"
                            f"train_criterion:{train_criterion / total_num_valid_preds*100:6f}%") """
            avg_train_criterion = train_criterion / total_num_valid_preds
            val_criterion = 0.0
            num_valid_preds = 1e-7
            model.eval()
            with torch.no_grad():
                for datas in zip_longest(*data_gainer.loaders["val"]):
                    for idx, data in enumerate(datas):
                        if data is None:
                            continue
                        inputs, labels = data
                        inputs, labels = inputs.to(config.device), labels.to(config.device)
                        outputs,state_weight,action_weight = model(x=inputs, C_t_stack=data_gainer.val_C_t_stacks[idx].to(config.device),
                                                             C_stack=data_gainer.val_C_stacks[idx].to(config.device),
                                                             C_pre = data_gainer.val_C_pre[idx].to(config.device))
                        outputs=outputs.squeeze()

                        enable_mask = (labels != 1).float()
                        outputs = torch.where(enable_mask.logical_not(), labels, outputs)
                        num_valid_preds += enable_mask.sum()
                        val_criterion += config.criterion(outputs, labels)
                avg_val_criterion = (val_criterion / num_valid_preds).item()
                
                if avg_val_criterion < min_val_criterion:
                    patience = config.max_patience
                    if config.model_save_path:
                        torch.save(model, config.model_save_path + config.model_name[0]) 
                    min_val_criterion = avg_val_criterion
                    best_state_dict = model.state_dict()
                else:
                    patience -= num_updates
                    if  patience<0:
                        current_epoch = epoch
                        break 
                
            if data_gainer.loaders["test"]:
                test_criterion = 0.0
                num_test_preds = 1e-7
                model.eval()
                with torch.no_grad():
                  for datas in zip_longest(*data_gainer.loaders["test"]):
                    for idx, data in enumerate(datas):
                        if data is None:
                            continue
                        inputs, labels = data
                        inputs, labels = inputs.to(config.device), labels.to(config.device)
                        outputs,state_weight,action_weight = model(x=inputs, C_t_stack=data_gainer.val_C_t_stacks[idx].to(config.device),
                                                             C_stack=data_gainer.val_C_stacks[idx].to(config.device),
                                                             C_pre = data_gainer.val_C_pre[idx].to(config.device))
                        outputs=outputs.squeeze()

                        enable_mask = (labels != 1).float()
                        outputs = torch.where(enable_mask.logical_not(), labels, outputs)
                        num_test_preds += enable_mask.sum()
                        test_criterion += config.criterion(outputs, labels)
                  avg_test_criterion = (test_criterion / num_test_preds).item()   
                if avg_test_criterion < min_test_criterion:
                    patience = config.max_patience
                    if config.model_save_path:
                        torch.save(model, config.model_save_path + config.model_name[1])
                    min_test_criterion = avg_test_criterion
                    best_state_dict = model.state_dict()
                else:
                    patience -= num_updates
                    if  patience<0:
                        current_epoch = epoch
                        break
            logger.info(f"min_test_criterion:{min_test_criterion*100:6f}%,"
                            f"test_criterion:{avg_test_criterion*100:6f}%")    
            if config.do_train_visualized:
                    loss_dict = {'avg_val_criterion(%)': avg_val_criterion * 100,
                                 'avg_train_criterion(%)': avg_train_criterion * 100,
                                 'avg_test_criterion(%)': avg_test_criterion * 100,
                                 }
                    for name, value in loss_dict.items():
                        vis.line(X=np.array([epoch]), Y=np.array([value]), win='Epoch_Loss',
                                 update='append' if epoch > config.visualized_begin else None,
                                 name=name, opts=dict(showlegend=True,xlabel = 'Epoch',ytype = 'log',ylabel = 'MAPE'))  
            logger.info(f"lr:{optimizer.param_groups[0]['lr']},"
                            f"avg_train_criterion:{avg_train_criterion*100:6f}%," 
                            f"avg_val_criterion:{avg_val_criterion*100:6f}%,"
                            f"best_val_criterion:{min_val_criterion*100:6f}%,"
                            f"patience:{patience}")      
            print(optimizer.param_groups[0]['lr'])
        """ logger.info(
                    f"state_weight:{state_weight[0]}"
                    f"action_weight:{action_weight[0]}") """
        output_and_label_print(outputs,labels)
        if data_gainer.loaders["test"]:
            test_criterion = 0.0
            num_test_preds = 1e-7
            model.eval()
            with torch.no_grad():
                for datas in zip_longest(*data_gainer.loaders["test"]):
                    for idx, data in enumerate(datas):
                        if data is None:
                            continue
                        inputs, labels = data
                        inputs, labels = inputs.to(config.device), labels.to(config.device)
                        outputs,state_weight,action_weight = model(x=inputs, C_t_stack=data_gainer.val_C_t_stacks[idx].to(config.device),
                                                             C_stack=data_gainer.val_C_stacks[idx].to(config.device),
                                                             C_pre = data_gainer.val_C_pre[idx].to(config.device))
                        outputs=outputs.squeeze()

                        enable_mask = (labels != 1).float()
                        outputs = torch.where(enable_mask.logical_not(), labels, outputs)
                        num_test_preds += enable_mask.sum()
                        test_criterion += config.criterion(outputs, labels)
                avg_test_criterion = (test_criterion / num_test_preds).item()   
                logger.info(f"lr:{optimizer.param_groups[0]['lr']},"
                            f"test_criterion:{avg_test_criterion*100:6f}%")     
"""     if data_gainer.loaders["test"]:
            train_log = train_log.append(
                {
                    "lr": None, 
                    "avg_train_criterion": None, 
                    "avg_val_criterion": None,
                    "best_val_criterion": None,
                    "patience": None,
                    "avg_test_criterion": test(
                        model, 
                        data_gainer.loaders["test"], data_gainer.test_C_t_stacks, data_gainer.test_C_stacks,
                        config.criterion, 
                        config.device
                    ),
                }, ignore_index=True
            )

    if config.model_save_path:
        train_log.to_csv(config.model_save_path / "log.csv") """


def test(
    model, 
    test_loaders, test_C_t_stacks, test_C_stacks,
    criterion, 
    device
):
    test_criterion = 0.0
    num_valid_preds = 1e-7
    with torch.no_grad():
        for datas in zip_longest(*test_loaders):
            for idx, data in enumerate(datas):
                if data is None:
                    continue
                inputs, labels = data
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(x=inputs, C_t_stack=test_C_t_stacks[idx].to(device), C_stack=test_C_stacks[idx].to(device)).squeeze()
                enable_mask = (labels != 1)
                outputs = torch.where(enable_mask.logical_not(), labels, outputs)
                num_valid_preds += enable_mask.sum()
                test_criterion += criterion(outputs, labels)

        avg_test_criterion = (test_criterion / num_valid_preds).item()
        return avg_test_criterion
