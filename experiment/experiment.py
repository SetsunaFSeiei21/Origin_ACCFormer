from typing import Tuple, List
import matplotlib.pyplot as plt
import torch
import logging
import tqdm
from sklearn.model_selection import KFold
from data.get_data import *
from src.helper import *
from src.Data import Data
import os
from typing import List

class Experiment:
    
    def __init__(self, design_data_path: str, target_data_path:str, device: torch.device, logger: logging.Logger):
        self.design_data_path = design_data_path
        self.target_data_path = target_data_path
        self.device = device
        self.logger = logger
        
    def train_model(self, model: torch.nn.Module, criterion_mse: torch.nn.Module, criterion_mae: torch.nn.Module,
                    num_epochs: int, k_folds: int, batch_size: int, lr: float, weight_decay: float, lr_decay_step: int, alpha: float, **kwargs) -> Tuple[List[float], List[float], List[float], List[float]]:
        mean_r2_best = 0
        kf = KFold(n_splits=k_folds, shuffle=True, random_state=42)
        if 'pretrain' in os.path.basename(self.design_data_path):
            design_data, target_data = get_circuit_source_data(self.design_data_path, self.target_data_path)
            print("Loading source data")
        else:
            design_data, target_data = get_circuit_target_data(self.design_data_path, self.target_data_path)
            print("Loading target data")
        design_data, target_data = clean_data(design_data, target_data)
        clean_logger = get_logger("clean_data.log")
        design_data, target_data = Data.eliminate_outliers(design_data, target_data, clean_logger)
        if '5t_opamp' in self.design_data_path:
            device_description = get_device_description(0)
        elif 'two_stage_opamp' in self.design_data_path:
            device_description = get_device_description(1)
        feature_tensor = Data.feature_engineering(design_data, device_description, mode=1)
        target_tensor = torch.tensor(target_data.values, dtype=torch.float32)
        all_train_loss = []
        all_val_loss = []
        r2_lst = []
        all_parameter_loss_lst = []
        for val, (train_indices, test_indices) in enumerate(kf.split(design_data.values)):
            if 'pretrain_' in os.path.basename(self.design_data_path):
                model._init_weights()
            elif 'target_' in os.path.basename(self.design_data_path):
                model = load_model_weight(kwargs['model_name'], model, kwargs['circuit_name'], kwargs['model_params'])
                if kwargs['model_name'].startswith('ANN') or kwargs['model_name'].startswith('ResANN'):
                    model.freeze_layer(kwargs['model_params']['freeze_direction'], kwargs['model_params']['freeze_layers'])
                elif 'Multihead_Attention_Model' in kwargs['model_name'] or 'MhA_ANN' in kwargs['model_name']:
                    model.freeze_layer()
            optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
            scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=lr_decay_step)
            self.logger.info(f"Fold {val+1}/{k_folds}")
            train_loader, val_loader = Data.get_dataloader(feature_tensor, target_tensor, train_indices, test_indices, batch_size)
            phbar = tqdm.tqdm(range(num_epochs), desc="Epochs")
            train_loss = []
            val_loss = []
            for epoch in phbar:
                model.train()
                running_train_loss = 0.0
                train_samples = 0
                for x_batch, y_batch in train_loader:
                    x_batch = x_batch.to(self.device)
                    y_batch = y_batch.to(self.device)
                    optimizer.zero_grad()
                    outputs = model(x_batch)
                    loss = alpha * criterion_mse(outputs, y_batch) + (1 - alpha) * criterion_mae(outputs, y_batch)
                    loss.backward()
                    optimizer.step()
                    running_train_loss += loss.item() * x_batch.size(0)
                    train_samples += x_batch.size(0)
                scheduler.step()
                epoch_train_loss = running_train_loss / train_samples
                train_loss.append(epoch_train_loss)
                model.eval()
                running_val_loss = 0.0
                val_samples = 0
                with torch.no_grad():
                    for x_batch, y_batch in val_loader:
                        x_batch = x_batch.to(self.device)
                        y_batch = y_batch.to(self.device)
                        outputs = model(x_batch)
                        loss = alpha * criterion_mse(outputs, y_batch) + (1 - alpha) * criterion_mae(outputs, y_batch)
                        running_val_loss += loss.item() * x_batch.size(0)
                        val_samples += x_batch.size(0)
                epoch_val_loss = running_val_loss / val_samples
                val_loss.append(epoch_val_loss)
                phbar.set_postfix({"Train Loss": epoch_train_loss, "Val Loss": epoch_val_loss})
            self.logger.info(f"GREEN:Fold: {val+1}, Epoch: [{epoch+1}/{num_epochs}], Train Loss: {epoch_train_loss:.4f}, Val Loss: {epoch_val_loss:.4f}")
            all_train_loss.append(train_loss)
            all_val_loss.append(val_loss)
            r2, all_parameter_loss = self.get_report_message(model, val_loader, alpha)
            if 'pretrain_' in os.path.basename(self.design_data_path):
                if np.array(r2).mean() > mean_r2_best:
                    print("Saving pre-trained model weights...")
                    mean_r2_best = np.array(r2).mean()
                    model_name = kwargs['model_name']
                    model_params = kwargs['model_params']
                    circuit_name = kwargs['circuit_name']
                    if model_name == 'ANN_base' or model_name == 'ResANN_base':
                        torch.save(model.state_dict(), f'./model_weight/{model_name}_{circuit_name}_{str(model_params['hidden_dim'])}.pth')
                    elif model_name == 'ANN_embedding' or model_name == 'ResANN_embedding':
                        torch.save(model.state_dict(), f'./model_weight/{model_name}_{circuit_name}_{str(model_params['hidden_dim'])}_{model_params['embedding_dim']}.pth')
                    elif model_name == 'Multihead_Attention_Model':
                        torch.save(model.state_dict(), f'./model_weight/{model_name}_{circuit_name}_{str(model_params['num_heads'])}_{str(model_params['merge_hidden_dim'])}_{model_params['output_hidden_dim']}.pth')
                    elif model_name == 'MhA_ANN' or model_name == 'MSA_ANN':
                        torch.save(model.state_dict(), f'./model_weight/{model_name}_{circuit_name}_{str(model_params['num_heads'])}_{str(model_params['merge_hidden_dim'])}_{model_params['output_hidden_dim']}_\
{model_params['feature_engineering_dim']}.pth')
            r2_lst.append(r2)
            all_parameter_loss_lst.append(all_parameter_loss)
            self.logger.info(f"GREEN:Fold: {val+1}, slewrate_pos R2: {r2[0]:.4f}, dc_gain R2: {r2[1]:.4f}, ugf R2: {r2[2]:.4f}, phase_margin R2: {r2[3]:.4f}, cmrr R2: {r2[4]:.4f}")
        return all_train_loss, all_val_loss, r2_lst, all_parameter_loss_lst

    def get_report_message(self, model: torch.nn.Module, val_loader: torch.utils.data.DataLoader, alpha: float) -> Tuple[List[float], List[float]]:
        model.eval()
        all_y_batch = []
        all_y_pred = []
        with torch.no_grad():
            for x_batch, y_batch in val_loader:
                x_batch = x_batch.to(self.device)
                y_pred = model(x_batch)
                all_y_batch.extend(y_batch.tolist())
                all_y_pred.extend(y_pred.tolist())
        r2 = self.calculate_r2(all_y_batch, all_y_pred)
        all_parameter_loss_lst = self.get_all_parameter_all_loss(all_y_batch, all_y_pred, alpha)
        return r2, all_parameter_loss_lst
        
    def calculate_r2(self, all_y_batch: List[float], all_y_pred: List[float]) -> List[float]:
        all_y_batch = torch.tensor(all_y_batch, dtype=torch.float32)
        all_y_pred = torch.tensor(all_y_pred, dtype=torch.float32)
        y_mean = all_y_batch.mean(dim=0)
        sst = ((all_y_batch - y_mean) ** 2).sum(dim=0)
        ssr = ((all_y_pred - all_y_batch) ** 2).sum(dim=0)
        r2 = 1 - ssr / sst
        return r2.tolist()
    
    def get_all_parameter_all_loss(self, all_y_batch: List[float], all_y_pred: List[float], alpha: float) -> List[float]:
        all_y_batch = torch.tensor(all_y_batch, dtype=torch.float32)
        all_y_pred = torch.tensor(all_y_pred, dtype=torch.float32)
        criterion_mse = torch.nn.MSELoss()
        criterion_mae = torch.nn.L1Loss()
        final_all_parameter_loss_lst = []
        for i in range(all_y_batch.shape[1]):
            mse_loss = criterion_mse(all_y_pred[:, i], all_y_batch[:, i])
            mae_loss = criterion_mae(all_y_pred[:, i], all_y_batch[:, i])
            all_parameter_loss = alpha * mse_loss + (1 - alpha) * mae_loss
            final_all_parameter_loss_lst.append(all_parameter_loss.item())
        return final_all_parameter_loss_lst