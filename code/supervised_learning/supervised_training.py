import torch
from torch import optim, nn
from torch.utils.data import Dataset, DataLoader


class MyData(Dataset):
    def __init__(self, data_set, label_set):
        self.data_set = data_set
        self.label_set = label_set

    def __getitem__(self, idx):
        return self.data_set[idx], self.label_set[idx]

    def __len__(self):
        return len(self.data_set)


def train(
        model, data_set, label_set,
        batch_size, learning_rate, max_patience,
        path, device, loss_fn=nn.MSELoss()
):
    model.to(device)
    loss_fn.to(device)
    train_data = MyData(data_set=data_set, label_set=label_set)
    data_loader = DataLoader(dataset=train_data, batch_size=batch_size, shuffle=True, num_workers=0, drop_last=False)
    epoch = 0
    best_loss = float("inf")
    for lr in learning_rate:
        optimizer = optim.Adam(lr=lr, params=model.parameters(), weight_decay=1e-4)
        patience = max_patience
        a = 3000
        while a > 0:
            print("-------------------------第 {} 轮有监督训练开始-------------------------".format(epoch + 1))
            model.train()
            total_loss = 0.0
            total_step = len(data_loader)
            step = 0
            for datas in data_loader:
                data, label = datas
                data, label = data.to(device), label.to(device)

                predicted_q_values = model(data).gather(1, label[:, 0].view(len(label[:, 0]), -1).type(torch.long))
                target_q_values = label[:, 1].view(len(label[:, 1]), -1)
                loss = loss_fn(predicted_q_values, target_q_values)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                total_loss += loss.item()
                step += 1
                if step % 100 == 0:
                    print('step:{}/{}, loss:{}'.format(step, total_step, round(loss.item(), 3)), end="\r")

            epoch += 1
            a -= 1
            avg_loss = total_loss / step
            print("平均loss值为：{}, learning_rate:{}, patience:{}".format(round(avg_loss, 3), lr, patience))
            if a % 5 == 0:
                print("saving model ...")
                torch.save(model, path / "supervised_model")
    print("*****有监督训练结束*****")


