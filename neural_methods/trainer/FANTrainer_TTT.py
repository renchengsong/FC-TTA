"""Trainer for FANet-rPPG with FC-TTA."""
import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random
from tqdm import tqdm
import matplotlib.pyplot as plt
from evaluation.post_process import calculate_hr
from evaluation.metrics import calculate_metrics, _reform_data_from_dict
from neural_methods.model.FAN import FAN
from neural_methods.trainer.BaseTrainer import BaseTrainer
from neural_methods.loss.TorchLossComputer import Hybrid_Loss

from TTT_net.loss import FRL, FCL
from TTT_net.loss2 import ExtraFreqLoss, TAL
from TTT_net.net_LFA import Net as LFA
from TTT_net.net_negative import Net as negNet
from TTT_net.net_ratio import Net as Ratio
from TTT_net.post_process import Filter, Smoother

from evaluation.post_process import *
from scipy.signal import welch
from TTT_net.net_PFA import PeakFrequencyAmplifier
from TTT_net.check_and_replace import check_replace


class FANTrainer(BaseTrainer):

    def __init__(self, config, data_loader):
        super().__init__()
        self.device = torch.device(config.DEVICE)
        self.max_epoch_num = config.TRAIN.EPOCHS
        self.model_dir = config.MODEL.MODEL_DIR
        self.model_file_name = config.TRAIN.MODEL_FILE_NAME
        self.batch_size = config.TRAIN.BATCH_SIZE
        self.num_of_gpu = config.NUM_OF_GPU_TRAIN
        self.chunk_len = config.TRAIN.DATA.PREPROCESS.CHUNK_LENGTH
        self.config = config
        self.min_valid_loss = None
        self.best_epoch = 0
        self.diff_flag = 0

        self.criterion1 = nn.MSELoss()
        self.criterion2 = FRL(Fs=30, min_hr=40, max_hr=180)
        self.criterion3 = FCL(Fs=30, high_pass=2.5, low_pass=0.4)
        self.criterion4 = ExtraFreqLoss(Fs=30)
        self.criterion5 = TAL()

        self.LFA = LFA(base_filter=8, video_length=80, in_channels=3, out_channels=3)
        self.negNet = negNet()
        self.Ratio = Ratio(video_length=80, num_negative=4)
        self.filter = Filter(fs=30, lowcut=0.75, highcut=2.5, filter_type='bandpass')
        self.filter_train = Filter(fs=30, lowcut=0.5, highcut=3, filter_type='bandpass')
        self.smoother = Smoother(window_size=30)
        self.num_negative = 2
        self.video_length = 80
        self.test_lr = 1.2894292327313014e-09
        self.test_epoch = 1
        self.check_replace = check_replace

        self.PFA = PeakFrequencyAmplifier(n_fft=160, fps=30.0, hidden=64).to(self.config.DEVICE)

        if config.TRAIN.DATA.PREPROCESS.LABEL_TYPE == "DiffNormalized":
            self.diff_flag = 1
        if config.TOOLBOX_MODE == "train_and_test":
            self.model = FAN().to(self.device)
            self.model = torch.nn.DataParallel(self.model, device_ids=list(range(config.NUM_OF_GPU_TRAIN)))
            self.num_train_batches = len(data_loader["train"])
            self.criterion = Hybrid_Loss()
            self.optimizer = optim.AdamW(
                self.model.parameters(), lr=config.TRAIN.LR, weight_decay=0)
            # See more details on the OneCycleLR scheduler here: https://pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.OneCycleLR.html
            self.scheduler = torch.optim.lr_scheduler.OneCycleLR(
                self.optimizer, max_lr=config.TRAIN.LR, epochs=config.TRAIN.EPOCHS, steps_per_epoch=self.num_train_batches)
        elif config.TOOLBOX_MODE == "only_test":
            self.model = FAN().to(self.device)
            self.model = torch.nn.DataParallel(self.model, device_ids=list(range(config.NUM_OF_GPU_TRAIN)))
        else:
            raise ValueError("EfficientPhys trainer initialized in incorrect toolbox mode!")

    def train(self, data_loader):
        """Training routine for model"""
        if data_loader["train"] is None:
            raise ValueError("No data for train")

        for epoch in range(self.max_epoch_num):
            print('')
            print(f"====Training Epoch: {epoch}====")
            self.model.train()
            print(f"model：{self.model.module.__class__.__name__}")

            tbar = tqdm(data_loader["train"], ncols=80)
            for idx, batch in enumerate(tbar):
                tbar.set_description("Train epoch %s" % epoch)
                data, labels = batch[0].float(), batch[1].float()
                N, D, C, H, W = data.shape
                if self.config.TRAIN.AUG :
                    data,labels = self.data_augmentation(data,labels)

                data = data.to(self.device)
                labels = labels.to(self.device)

                self.optimizer.zero_grad()
                pred_ppg = self.model(data)
                pred_ppg = (pred_ppg-torch.mean(pred_ppg, axis=-1).view(-1, 1))/torch.std(pred_ppg, axis=-1).view(-1, 1)    # normalize

                loss = 0.0
                for ib in range(N):
                    loss = loss + self.criterion(pred_ppg[ib], labels[ib], epoch , self.config.TRAIN.DATA.FS , self.diff_flag)
                loss = loss / N
                loss.backward()
                self.optimizer.step()
                self.scheduler.step()
                tbar.set_postfix(loss=loss.item())
            self.save_model(epoch)
            if not self.config.TEST.USE_LAST_EPOCH: 
                valid_loss = self.valid(data_loader)
                print('validation loss: ', valid_loss)
                if self.min_valid_loss is None:
                    self.min_valid_loss = valid_loss
                    self.best_epoch = epoch
                    print("Update best model! Best epoch: {}".format(self.best_epoch))
                elif (valid_loss < self.min_valid_loss):
                    self.min_valid_loss = valid_loss
                    self.best_epoch = epoch
                    print("Update best model! Best epoch: {}".format(self.best_epoch))
        if not self.config.TEST.USE_LAST_EPOCH: 
            print("best trained epoch: {}, min_val_loss: {}".format(self.best_epoch, self.min_valid_loss))


    def valid(self, data_loader):
        """ Model evaluation on the validation dataset."""
        if data_loader["valid"] is None:
            raise ValueError("No data for valid")
        print('')
        print("===Validating===")
        valid_loss = []
        self.model.eval()
        valid_step = 0
        with torch.no_grad():
            vbar = tqdm(data_loader["valid"], ncols=80)
            for valid_idx, valid_batch in enumerate(vbar):
                vbar.set_description("Validation")
                data_valid, labels_valid = valid_batch[0].to(self.device), valid_batch[1].to(self.device)
                N, D, C, H, W = data_valid.shape    # ***
                pred_ppg_valid = self.model(data_valid)
                pred_ppg_valid = (pred_ppg_valid-torch.mean(pred_ppg_valid, axis=-1).view(-1, 1))/torch.std(pred_ppg_valid, axis=-1).view(-1, 1)    # normalize
                for ib in range(N):     # ***
                    loss = self.criterion(pred_ppg_valid[ib], labels_valid[ib], self.config.TRAIN.EPOCHS , self.config.VALID.DATA.FS , self.diff_flag)
                    valid_loss.append(loss.item())
                    valid_step += 1
                    vbar.set_postfix(loss=loss.item())
        return np.mean(np.asarray(valid_loss))

    def test(self, data_loader):
        """ Model evaluation on the testing dataset."""
        if data_loader["test"] is None:
            raise ValueError("No data for test")

        print('')
        print("===Testing===")
        # print("Configured DEVICE:", self.config.DEVICE)
        if self.config.TOOLBOX_MODE == "only_test":
            if not os.path.exists(self.config.INFERENCE.MODEL_PATH):
                raise ValueError("Inference model path error! Please check INFERENCE.MODEL_PATH in your yaml.")
            self.model.load_state_dict(torch.load(self.config.INFERENCE.MODEL_PATH))
            print("Testing uses pretrained model!")
        else:
            if self.config.TEST.USE_LAST_EPOCH:
                last_epoch_model_path = os.path.join(
                    self.model_dir, self.model_file_name + '_Epoch' + str(self.max_epoch_num - 1) + '.pth')
                print("Testing uses last epoch as non-pretrained model!")
                print(last_epoch_model_path)
                self.model.load_state_dict(torch.load(last_epoch_model_path))
            else:
                best_model_path = os.path.join(
                    self.model_dir, self.model_file_name + '_Epoch' + str(self.best_epoch) + '.pth')
                print("Testing uses best epoch selected using model selection as non-pretrained model!")
                print(best_model_path)
                self.model.load_state_dict(torch.load(best_model_path))

        self.model = self.model.to(self.config.DEVICE)

        initial_weights = {}
        for name, param in self.PFA.named_parameters():
            initial_weights[name] = param.clone()
        test_optimizer = torch.optim.AdamW(self.PFA.parameters(), lr=self.test_lr, weight_decay=0)
        test_scheduler = torch.optim.lr_scheduler.StepLR(test_optimizer, step_size=1, gamma=0.1)

        predictions = dict()
        labels = dict()
        predictions_train = dict()

        for param in self.model.parameters():
            param.requires_grad = False
        for param in self.PFA.parameters():
            param.requires_grad = True

        print(f"model：{self.model.module.__class__.__name__}")
        for idx, test_batch in enumerate(data_loader["test"]):
            print(f"Testing train batch {idx}", end=", ")
            input, labels_test = test_batch[0].float(), test_batch[1].float()
            batch_size = test_batch[0].shape[0]
            chunk_len = self.chunk_len
            N, D, C, H, W = input.shape

            if D % 2 != 0:
                raise ValueError("The time dimension D should be even to ensure it can be evenly divided into two segments.")
            split_point = D // 2
            positive1, positive2 = input[:, :split_point, :, :, :], input[:, split_point:, :, :, :]
            input = input.to(self.config.DEVICE).float()
            positive1 = positive1.to(self.config.DEVICE).float()
            positive2 = positive2.to(self.config.DEVICE).float()
            self.LFA = self.LFA.to(self.config.DEVICE)
            self.negNet = self.negNet.to(self.config.DEVICE)
            pred_rppg_train1 = self.model(input)
            pred_rppg_train = self.PFA(pred_rppg_train1)
            pred_rppg_train = (pred_rppg_train - torch.mean(pred_rppg_train, axis=-1).view(-1, 1)) / torch.std(pred_rppg_train, axis=-1).view(-1, 1)

            for epoch in range(self.test_epoch):
                print(f"Testing train batch {idx} epoch {epoch}")
                self.model.eval()
                self.PFA.train()
                self.LFA.eval()
                neg_rppgarr, negative_arr, neg_rppgarr2 = [], [], []
                pos_rppg11, pos_rppg22 = self.model(positive1), self.model(positive2)
                pos_rppg1, pos_rppg2 = self.PFA(pos_rppg11), self.PFA(pos_rppg22)
                pos_rppg1, pos_rppg2 = self.filter.apply(pos_rppg1), self.filter.apply(pos_rppg2)
                labels_test = self.filter.apply(labels_test)
                pos_rppg1 = (pos_rppg1 - torch.mean(pos_rppg1, axis=-1).view(-1, 1)) / torch.std(pos_rppg1,axis=-1).view(-1, 1)
                pos_rppg2 = (pos_rppg2 - torch.mean(pos_rppg2, axis=-1).view(-1, 1)) / torch.std(pos_rppg2,axis=-1).view(-1, 1)
                labels_test = (labels_test - torch.mean(labels_test, axis=-1).view(-1, 1)) / torch.std(labels_test,axis=-1).view(-1,1)

                ratio_array = self.Ratio.generate_ratio_array()
                for i in range(self.num_negative):
                    expanded_ratio = ratio_array[:, i].unsqueeze(1).repeat(1,self.video_length)
                    if batch_size != expanded_ratio.size(0):
                        if batch_size > expanded_ratio.size(0):
                            repeat_factor = (batch_size + expanded_ratio.size(0) - 1) // expanded_ratio.size(0)
                            expanded_ratio = expanded_ratio.repeat(repeat_factor, 1)[:batch_size]
                        else:
                            expanded_ratio = expanded_ratio[:batch_size]

                    expanded_ratio = expanded_ratio.to(self.config.DEVICE).float()
                    negative = self.LFA(positive1, expanded_ratio)
                    negative = negative.to(self.config.DEVICE).float()

                    neg_rppg1 = self.model(negative)
                    neg_rppg = self.PFA(neg_rppg1)
                    neg_rppg = self.filter.apply(neg_rppg)
                    neg_rppg = (neg_rppg - torch.mean(neg_rppg, axis=-1).view(-1, 1)) / torch.std(neg_rppg,axis=-1).view(-1,1)  # normalize

                    neg_rppgarr.append(neg_rppg)
                    negative_arr.append(negative)

                ratio_array = ratio_array.T
                ratio_array = ratio_array[:pos_rppg1.shape[0], :]

                loss = 0.0
                l_rec = self.mse_loss(positive1, negative_arr)
                l_frl = self.criterion2(neg_rppgarr, pos_rppg1, pos_rppg2, ratio_array)
                l_fcl = self.criterion3(neg_rppgarr, pos_rppg1, pos_rppg2)
                lb, ls = self.criterion4(pos_rppg1, pos_rppg2)
                loss = l_rec + l_frl + l_fcl + lb + ls

                test_optimizer.zero_grad()
                loss.backward()
                test_optimizer.step()
                test_scheduler.step()
                print(f"loss = {loss.item():.4f}")

            labels_test = labels_test.view(-1, 1)   # [B * chunk_len, 1]
            pred_rppg_train = pred_rppg_train.view(-1, 1)

            print(f"Testing test {idx}")
            self.model.eval()
            with torch.no_grad():
                chunk_len = self.chunk_len
                pred_ppg_test = self.model(input)
                pred_ppg_test = self.PFA(pred_ppg_test)
                pred_ppg_test = self.filter.apply(pred_ppg_test)
                pred_ppg_test = (pred_ppg_test - torch.mean(pred_ppg_test, axis=-1).view(-1, 1)) / torch.std(pred_ppg_test, axis=-1).view(-1, 1)
                pred_ppg_test = pred_ppg_test.view(-1, 1)

                for ib in range(batch_size):
                    subj_index = test_batch[2][ib]
                    sort_index = int(test_batch[3][ib])
                    if subj_index not in predictions.keys():
                        predictions[subj_index] = dict()
                        labels[subj_index] = dict()
                        predictions_train[subj_index] = dict()
                    predictions[subj_index][sort_index] = pred_ppg_test[ib * chunk_len:(ib + 1) * chunk_len]
                    predictions_train[subj_index][sort_index] = pred_rppg_train[ib * chunk_len:(ib + 1) * chunk_len].detach().cpu().clone()
                    labels[subj_index][sort_index] = labels_test[ib * chunk_len:(ib + 1) * chunk_len]

            print(' ')
        calculate_metrics(predictions, labels, self.config)

    def mse_loss(self, input, negative_arr):
        l_mse = 0
        for i in range(len(negative_arr)):
            l_mse_negative = self.criterion1(input, negative_arr[i])
            l_mse += l_mse_negative
        return l_mse / len(negative_arr)

    def save_model(self, index):
        if not os.path.exists(self.model_dir):
            os.makedirs(self.model_dir)
        model_path = os.path.join(
            self.model_dir, self.model_file_name + '_Epoch' + str(index) + '.pth')
        torch.save(self.model.state_dict(), model_path)
        print('Saved Model Path: ', model_path)


    def data_augmentation(self,data,labels):
        N, D, C, H, W = data.shape
        data_aug = np.zeros((N, D, C, H, W))
        labels_aug = np.zeros((N, D))
        for idx in range(N):
            gt_hr_fft, _  = calculate_hr(labels[idx], labels[idx] , diff_flag = self.diff_flag , fs=self.config.VALID.DATA.FS)
            rand1 = random.random()
            rand2 = random.random()
            rand3 = random.randint(0, D//2-1)
            if rand1 < 0.5 :
                if gt_hr_fft > 90 :
                    for tt in range(rand3,rand3+D):
                        if tt%2 == 0:
                            data_aug[idx,tt-rand3,:,:,:] = data[idx,tt//2,:,:,:]
                            labels_aug[idx,tt-rand3] = labels[idx,tt//2]                    
                        else:
                            data_aug[idx,tt-rand3,:,:,:] = data[idx,tt//2,:,:,:]/2 + data[idx,tt//2+1,:,:,:]/2
                            labels_aug[idx,tt-rand3] = labels[idx,tt//2]/2 + labels[idx,tt//2+1]/2
                elif gt_hr_fft < 75 :
                    for tt in range(D):
                        if tt < D/2 :
                            data_aug[idx,tt,:,:,:] = data[idx,tt*2,:,:,:]
                            labels_aug[idx,tt] = labels[idx,tt*2] 
                        else :                                    
                            data_aug[idx,tt,:,:,:] = data_aug[idx,tt-D//2,:,:,:]
                            labels_aug[idx,tt] = labels_aug[idx,tt-D//2] 
                else :
                    data_aug[idx] = data[idx]
                    labels_aug[idx] = labels[idx]                                          
            else :
                data_aug[idx] = data[idx]
                labels_aug[idx] = labels[idx]
        data_aug = torch.tensor(data_aug).float()
        labels_aug = torch.tensor(labels_aug).float()
        if rand2 < 0.5:
            data_aug = torch.flip(data_aug, dims=[4])
        data = data_aug
        labels = labels_aug
        return data,labels