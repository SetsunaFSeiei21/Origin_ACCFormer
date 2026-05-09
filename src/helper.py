import torch
from matplotlib import pyplot as plt
import logging
from colorama import Fore, Style, init
import os
import yaml
import random
import numpy as np
from glob import glob
from typing import List, Tuple, Dict
import pandas as pd
from model.ANN import ANN
from model.ResANN import ResANN
from model.ANN_embedding import ANN_embedding
from model.ResANN_embedding import ResANN_embedding
from model.Multihead_Attention_Model import Multihead_Attention_Model
from model.MhA_ANN import MhA_ANN
from model.MSA_ANN import MSA_ANN
from src.circuit_description import CircuitDescription

init(autoreset=True)

def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    else:
        return torch.device("cpu")
    
class ColorFormatter:
    
    FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    
    FORMATS = {
        logging.DEBUG: Fore.CYAN + FORMAT + Style.RESET_ALL,
        logging.INFO: Fore.GREEN + FORMAT + Style.RESET_ALL,
        logging.WARNING: Fore.YELLOW + FORMAT + Style.RESET_ALL,
        logging.ERROR: Fore.RED + FORMAT + Style.RESET_ALL,
        logging.CRITICAL: Fore.MAGENTA + FORMAT + Style.RESET_ALL
    }
    
    def format(self, record: logging.LogRecord) -> str:
        """
        格式化日志记录，根据日志级别添加颜色。
        """
        if record.levelno == logging.INFO and ':' in record.msg:
            color, message = record.msg.split(':', 1)
            color_attr = getattr(Fore, color.upper(), Fore.WHITE)
            record.msg = message.strip()
            log_fmt = color_attr + self.FORMAT + Style.RESET_ALL
        else:
            log_fmt = self.FORMATS.get(record.levelno, self.FORMAT)
        
        formatter = logging.Formatter(log_fmt)
        return formatter.format(record)
    
def get_logger(output: str) -> logging.Logger:
    """
    创建并配置一个日志器（logger）对象，用于记录应用程序的运行时信息。
    
    参数:
    - output (str): 日志输出的目标文件路径。
    
    返回:
    - logging.Logger: 配置好的日志器对象。
    """
    
    logger = logging.getLogger(output)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    
    if logger.handlers:
        logger.handlers.clear()
    
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(ColorFormatter())
    logger.addHandler(console_handler)
    
    file_handler = logging.FileHandler(output)
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(ColorFormatter())
    logger.addHandler(file_handler)
    
    return logger

def get_device_description(choose: int) -> dict:
    if choose == 0:
        device_description = {
            "X1" : {
                "device_type": "nmos",
                "design_variable": ["w1", "l1"]
            },
            "X2" : {
                "device_type": "nmos",
                "design_variable": ["w1", "l1"]
            },
            "X3" : {
                "device_type": "pmos",
                "design_variable": ["w2", "l2"]
            },
            "X4" : {
                "device_type": "pmos",
                "design_variable": ["w2", "l2"]
            },
            "X5" : {
                "device_type": "nmos",
                "design_variable": ["w3", "l3"]
            },
            "X6" : {
                "device_type": "nmos",
                "design_variable": ["w3", "l3"]
            },
        }
    elif choose == 1:
        device_description = {
            "X1" : {
                "device_type": "nmos",
                "design_variable": ["w1", "l1"]
            },
            "X2": {
                "device_type": "nmos",
                "design_variable": ["w1", "l1"]
            },
            "X3": {
                "device_type": "pmos",
                "design_variable": ["w2", "l2"]
            },
            "X4": {
                "device_type": "pmos",
                "design_variable": ["w2", "l2"]
            },
            "X5": {
                "device_type": "nmos",
                "design_variable": ["w3", "l3"]
            },
            "X6": {
                "device_type": "pmos",
                "design_variable": ["w4", "l4"]
            },
            "X7": {
                "device_type": "nmos",
                "design_variable": ["w5", "l5"]
            },
            "X8": {
                "device_type": "nmos",
                "design_variable": ["w3", "l3"]
            },
        }
    else:
        raise ValueError("choose must be 0 or 1")
    
    return device_description
    
def delete_log_files(file_path: str) -> None:
    try:
        file_path = os.path.dirname(file_path)
        for file in os.listdir(file_path):
            if file.endswith(".log"):
                os.remove(os.path.join(file_path, file))
    except FileNotFoundError:
        print(f"File {file_path} not found.")
        
def load_config(config_path: str) -> Dict[str, any]:
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        return config
    except FileNotFoundError:
        raise FileNotFoundError(f"Config file {config_path} not found.")
    except yaml.YAMLError as e:
        raise yaml.YAMLError(f"Grammar error in config file {config_path}: {e}")
    
def set_seed(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
def clean_log_file(file_path: str) -> None:
    dir_path = os.path.dirname(file_path)
    log_file_lst = glob(os.path.join(dir_path, "*.log"))
    if len(log_file_lst) == 0:
        return
    for log_file in log_file_lst:
        os.remove(log_file)
        
def round_half_up(n, decimals=0):
    multiplier = 10 ** decimals
    return round(n * multiplier + 1e-10) / multiplier

def calculate_report_message(all_parameter_loss_lst: List[List[float]], r2_lst: List[List[float]]) -> Tuple[List[float], List[float]]:
    all_parameter_loss_np = np.array(all_parameter_loss_lst)
    r2_np = np.array(r2_lst)
    mean_parameter_loss, std_parameter_loss = np.mean(all_parameter_loss_np, axis=0), np.std(all_parameter_loss_np, axis=0)
    mean_r2, std_r2 = np.mean(r2_np, axis=0), np.std(r2_np, axis=0)
    parameter_message = mean_parameter_loss.tolist() + std_parameter_loss.tolist() 
    r2_message = mean_r2.tolist() + std_r2.tolist()
    
    return parameter_message, r2_message

def plot_loss_curve(which_node: str, all_train_loss: List[List[float]], all_val_loss: List[List[float]], num_epochs: int, k_folds: int) -> None:
    x_label = [(i + 1) for i in range(num_epochs)]
    fig, ax = plt.subplots(figsize = (10, 8))
    all_train_loss_np = np.array(all_train_loss)
    all_val_loss_np = np.array(all_val_loss)
    all_train_loss_mean, all_train_loss_std = np.mean(all_train_loss_np, axis=0), np.std(all_train_loss_np, axis=0)
    all_val_loss_mean, all_val_loss_std = np.mean(all_val_loss_np, axis=0), np.std(all_val_loss_np, axis=0)
    ax.plot(x_label, all_train_loss_mean, color='red', label=f'{which_node} Train Loss Mean')
    ax.plot(x_label, all_train_loss_mean + all_train_loss_std, color = 'lightcoral', linestyle='--', alpha=0.5, label=f'{which_node} Train loss mean + std')
    ax.plot(x_label, all_train_loss_mean - all_train_loss_std, color = 'lightcoral', linestyle='--', alpha=0.5, label=f'{which_node} Train loss mean - std')
    ax.plot(x_label, all_val_loss_mean, color='blue', label=f'{which_node} Val Loss Mean')
    ax.plot(x_label, all_val_loss_mean + all_val_loss_std, color = 'lightblue', linestyle='--', alpha=0.5, label=f'{which_node} Val loss mean + std')
    ax.plot(x_label, all_val_loss_mean - all_val_loss_std, color = 'lightblue', linestyle='--', alpha=0.5, label=f'{which_node} Val loss mean - std')
    ax.fill_between(x_label, all_train_loss_mean - all_train_loss_std, all_train_loss_mean + all_train_loss_std, color = 'red', alpha=0.2)
    ax.fill_between(x_label, all_val_loss_mean - all_val_loss_std, all_val_loss_mean + all_val_loss_std, color = 'blue', alpha=0.2)
    ax.set_xlabel('Epochs')
    ax.set_ylabel('Loss')
    ax.set_title(f'{which_node} {k_folds}_Fold Loss Curves')
    ax.legend()
    plt.show()
    
def write_experiment_result(model_name: str, which_node: str, 
                            parameter_message: List[float], r2_message: List[float], all_train_loss: List[List[str]], all_val_loss: List[List[str]], **kwargs) -> None:
    if which_node == 'source':
        file_name = f'./results/{model_name}_{which_node}.xlsx'
    elif which_node == 'target':
        if 'ANN_base' in model_name or 'ResANN_base' in model_name or 'ANN_embedding' in model_name or 'ResANN_embedding' in model_name or 'MSA_ANN' in model_name:
            direction = kwargs['freeze_direction']
            layer_num = kwargs['freeze_layers']
            file_name = './results/' + model_name + '_' + which_node + f'_{direction}_{layer_num}.xlsx'
        elif 'Multihead_Attention_Model' in model_name or 'MhA_ANN' in model_name:
            file_name = f'./results/{model_name}_{which_node}.xlsx'
    else:
        raise ValueError("which_node must be source or target")
    dict1 = {}
    train_fold_name_lst = [f'train_fold_{i + 1}' for i in range(len(all_train_loss))]
    val_fold_name_lst = [f'val_fold_{i + 1}' for i in range(len(all_val_loss))]
    for train_index, train_fold_name in enumerate(train_fold_name_lst):
        dict1[train_fold_name] = all_train_loss[train_index]
        dict1[val_fold_name_lst[train_index]] = all_val_loss[train_index]
    df1 = pd.DataFrame(dict1)
    df2 = pd.DataFrame({
        'parameter_message': parameter_message,
        'r2_message': r2_message,
    })
    with pd.ExcelWriter(file_name) as writer:
        df1.to_excel(writer, index=False, sheet_name='loss')
        df2.to_excel(writer, index=False, sheet_name='parameter_loss_and_r2')
        
def get_model(model_name: str, model_params: Dict[str, int], device: torch.device, **kwargs) -> torch.nn.Module:
    
    circuit_name = kwargs['circuit_name']
    circuit_netlist, device_message = CircuitDescription.get_circuit_description(circuit_name)
    if model_name == 'ANN_base':
        model = ANN(
            input_dim=model_params['input_dim'],
            hidden_dim=model_params['hidden_dim'],
            output_dim=model_params['output_dim'],
            dropout=model_params['dropout'],
            num_hidden_layers=model_params['num_hidden_layers']).to(device)
    elif model_name == 'ResANN_base':
        model = ResANN(
            input_dim=model_params['input_dim'],
            hidden_dim=model_params['hidden_dim'],
            output_dim=model_params['output_dim'],
            dropout=model_params['dropout'],
            num_res_blocks=model_params['num_res_blocks']
        ).to(device)
    elif model_name == 'ANN_embedding':
        model = ANN_embedding(
            feature_engineering_dim=model_params['feature_engineering_dim'],
            embedding_dim=model_params['embedding_dim'],
            hidden_dim=model_params['hidden_dim'],
            output_dim=model_params['output_dim'],
            dropout=model_params['dropout'],
            num_hidden_layers=model_params['num_hidden_layers'],
            device=device,
            device_message=device_message,
        )
    elif model_name == 'ResANN_embedding':
        model = ResANN_embedding(
            feature_engineering_dim = model_params['feature_engineering_dim'],
            embedding_dim = model_params['embedding_dim'],
            hidden_dim = model_params['hidden_dim'],
            output_dim = model_params['output_dim'],
            dropout = model_params['dropout'],
            num_res_blocks = model_params['num_res_blocks'],
            device = device,
            device_message = device_message
        )
    elif model_name == 'Multihead_Attention_Model':
        model = Multihead_Attention_Model(
            feature_engineering_dim=model_params['feature_engineering_dim'],
            embedding_dim=model_params['embedding_dim'],
            merge_hidden_dim=model_params['merge_hidden_dim'],
            merge_output_dim=model_params['merge_output_dim'],
            merge_num_res_blocks=model_params['merge_num_res_blocks'],
            mhsa_num_heads=model_params['num_heads'],
            mhsa_circuit_connection=circuit_netlist.default_factory(),
            num_mhsa_blocks=model_params['num_mhsa_blocks'],
            cmh_num_heads=model_params['num_heads'],
            parameter_num=model_params['parameter_num'],
            output_hidden_dim=model_params['output_hidden_dim'],
            output_output_dim=model_params['output_output_dim'],
            output_num_res_blocks=model_params['output_num_res_blocks'],
            dropout=model_params['dropout'],
            device=device,
            device_message=device_message
        )
    elif model_name == 'MhA_ANN':
        model = MhA_ANN(
            feature_engineering_dim=model_params['feature_engineering_dim'],
            embedding_dim=model_params['embedding_dim'],
            merge_hidden_dim=model_params['merge_hidden_dim'],
            merge_output_dim=model_params['merge_output_dim'],
            merge_num_hidden_layers=model_params['merge_num_hidden_layers'],
            mhsa_num_heads=model_params['num_heads'],
            mhsa_circuit_connection=circuit_netlist.default_factory(),
            num_mhsa_blocks=model_params['num_mhsa_blocks'],
            cmh_num_heads=model_params['num_heads'],
            parameter_num=model_params['parameter_num'],
            output_hidden_dim=model_params['output_hidden_dim'],
            output_output_dim=model_params['output_output_dim'],
            output_num_hidden_layers=model_params['output_num_hidden_layers'],
            dropout=model_params['dropout'],
            device=device,
            device_message=device_message
        )
    elif model_name == 'MSA_ANN':
        model = MSA_ANN(
            feature_engineering_dim=model_params['feature_engineering_dim'],
            embedding_dim=model_params['embedding_dim'],
            merge_hidden_dim=model_params['merge_hidden_dim'],
            merge_output_dim=model_params['merge_output_dim'],
            merge_num_res_blocks=model_params['merge_num_res_blocks'],
            mhsa_num_heads=model_params['num_heads'],
            mhsa_circuit_connection=circuit_netlist.default_factory(),
            num_mhsa_blocks=model_params['num_mhsa_blocks'],
            ann_hidden_dim=model_params['output_hidden_dim'],
            ann_output_dim=model_params['output_output_dim'],
            ann_num_hidden_layers=model_params['output_num_res_blocks'],
            dropout=model_params['dropout'],
            device=device,
            device_message=device_message
        )
    else:
        raise ValueError(f"{model_name} is not supported")
                
    return model

def load_model_weight(model_name: str, model: torch.nn.Module, circuit_name: str, model_params: Dict[str, int]) -> torch.nn.Module:
    if model_name == 'ANN_base':
        try:
            model.load_state_dict(torch.load(f'./model_weight/{model_name}_{circuit_name}_{str(model_params['hidden_dim'])}.pth', weights_only=True))
        except:
            raise FileNotFoundError(f"{model_name + '_' + circuit_name + '_' + str(model_params['hidden_dim'])}.pth weight file not found")
    elif model_name == 'ResANN_base':
        try:
            model.load_state_dict(torch.load(f'./model_weight/{model_name}_{circuit_name}_{str(model_params['hidden_dim'])}.pth', weights_only=True))
        except:
            raise FileNotFoundError(f"{model_name + '_' + circuit_name + '_' + str(model_params['hidden_dim'])}.pth weight file not found")
    elif model_name == 'ANN_embedding' or model_name == 'ResANN_embedding':
        try:
            model.load_state_dict(torch.load(f'./model_weight/{model_name}_{circuit_name}_{str(model_params['hidden_dim'])}_{model_params['embedding_dim']}.pth', weights_only=True))
        except:
            raise FileNotFoundError(f"{model_name + '_' + circuit_name + '_' + str(model_params['hidden_dim']) + '_' + str(model_params['embedding_dim'])}.pth weight file not found")
    elif model_name == 'Multihead_Attention_Model':
        try:
            model.load_state_dict(torch.load(f'./model_weight/{model_name}_{circuit_name}_{str(model_params['num_heads'])}_{str(model_params['merge_hidden_dim'])}_{str(model_params['output_hidden_dim'])}.pth', weights_only=True))
        except:
            raise FileNotFoundError(f"{model_name + '_' + circuit_name + '_' + str(model_params['num_heads']) + '_' + str(model_params['merge_hidden_dim']) + '_' + str(model_params['output_hidden_dim'])}.pth weight file not found")
    elif model_name == 'MhA_ANN' or model_name == 'MSA_ANN':
        try:
            model.load_state_dict(torch.load(f'./model_weight/{model_name}_{circuit_name}_{str(model_params['num_heads'])}_{str(model_params['merge_hidden_dim'])}_{str(model_params['output_hidden_dim'])}_{model_params['feature_engineering_dim']}.pth', weights_only=True))
        except:
            raise FileNotFoundError(f"{model_name + '_' + circuit_name + '_' + str(model_params['num_heads']) + '_' + str(model_params['merge_hidden_dim']) + '_' + str(model_params['output_hidden_dim']) + '_' + str(model_params['feature_engineering_dim'])}.pth weight file not found")
    else:
        raise ValueError(f"{model_name} is not supported")
    
    return model