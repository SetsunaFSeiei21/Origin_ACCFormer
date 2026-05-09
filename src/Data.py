import pandas as pd
from typing import Tuple, List
import torch
import logging
from torch.utils.data import DataLoader, TensorDataset
from typing import Optional

class Data:
    
    EPS = 1e-8
    # FEATURE_NUMBER = 6
    FEATURE_NUMBER = 10
    IQR_MULTIPLIER = 3
    
    @staticmethod
    def eliminate_outliers(design_data: pd.DataFrame, target_data: pd.DataFrame, logger: Optional[logging.Logger] = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
        if logger is None:
            logger = logging.getLogger(__name__)
        logger.info("GREEN: 开始删除异常值")
        if not design_data.index.equals(target_data.index):
            logger.error("RED: design_data和target_data索引不一致！")
            raise ValueError("design_data和target_data索引必须一致")
        delete_outliers_indices = []
        for column in target_data.columns:
            outliers = Data.detect_outliers(target_data[column])
            logger.info(f"GREEN: 列{column} 异常值索引个数为：{len(outliers)}，异常值索引为：{outliers}")
            delete_outliers_indices.extend(outliers)
        delete_outliers_indices = list(set(delete_outliers_indices))
        logger.info(f"GREEN: 总异常值索引个数为：{len(delete_outliers_indices)}，总异常值索引为：{delete_outliers_indices}")
        design_data = design_data.drop(index=delete_outliers_indices)
        target_data = target_data.drop(index=delete_outliers_indices)
        return design_data, target_data
        
    @staticmethod
    def detect_outliers(data: pd.Series) -> List[int]:
        q1 = data.quantile(0.25)
        q3 = data.quantile(0.75)
        iqr = q3 - q1
        lower_bound = q1 - Data.IQR_MULTIPLIER * iqr
        upper_bound = q3 + Data.IQR_MULTIPLIER * iqr
        outliers = data[(data < lower_bound) | (data > upper_bound)]
        return outliers.index.tolist()
    
    @staticmethod
    def feature_engineering(source_dataframe: pd.DataFrame, device_description: dict, mode: int) -> torch.Tensor:
        input_label = list(source_dataframe.columns)
        w_lst = [label for label in input_label if label.startswith("w")]
        l_lst = [label for label in input_label if label.startswith("l")]
        other_lst = [label for label in input_label if not label.startswith("w") and not label.startswith("l")]
        w_lst.sort(key=lambda x: int(''.join(filter(str.isdigit, x))))
        l_lst.sort(key=lambda x: int(''.join(filter(str.isdigit, x))))
        if mode == 0:
            feature_tensors = torch.zeros(size = (source_dataframe.shape[0], Data.FEATURE_NUMBER * len(w_lst) + len(other_lst)))
            for i in range(len(w_lst)):
                w_name = w_lst[i]
                l_name = l_lst[i]
                index = int(''.join(filter(str.isdigit, w_name))) - 1
                feature_tensors[:, index * Data.FEATURE_NUMBER : (index + 1) * Data.FEATURE_NUMBER] = torch.cat((
                    torch.tensor(source_dataframe[w_name].values.reshape(-1,1)),
                    torch.tensor(source_dataframe[l_name].values.reshape(-1,1)),
                    torch.tensor(source_dataframe[w_name].values.reshape(-1,1) / source_dataframe[l_name].values.reshape(-1,1)),
                    torch.tensor(source_dataframe[w_name].values.reshape(-1,1) * source_dataframe[l_name].values.reshape(-1,1)),
                    torch.tensor(1 / (source_dataframe[w_name].values.reshape(-1,1) * source_dataframe[l_name].values.reshape(-1,1))),
                    torch.tensor(1 / (source_dataframe[l_name].values.reshape(-1,1))),
                    # 6 -> 10特征数量
                    torch.tensor(source_dataframe[w_name].values.reshape(-1,1) * source_dataframe[w_name].values.reshape(-1,1)),
                    torch.tensor(source_dataframe[l_name].values.reshape(-1,1) * source_dataframe[l_name].values.reshape(-1,1)),
                    torch.tensor(1 / (source_dataframe[w_name].values.reshape(-1,1) * source_dataframe[l_name].values.reshape(-1,1) * source_dataframe[l_name].values.reshape(-1,1))),
                    torch.tensor(1 / source_dataframe[w_name].values.reshape(-1,1))
                ), dim=1)
                for index, other_feature in enumerate(other_lst):
                    feature_tensors[:, Data.FEATURE_NUMBER * len(w_lst) + index] = torch.tensor(source_dataframe[other_feature].values)
            return feature_tensors
        elif mode == 1:
            feature_tensor = torch.zeros(size = (source_dataframe.shape[0], Data.FEATURE_NUMBER * (len(device_description)) + len(other_lst)))
            for index, device in enumerate(device_description):
                w_name = device_description[device]['design_variable'][0]
                l_name = device_description[device]['design_variable'][1]
                feature_tensor[:, index * Data.FEATURE_NUMBER : (index + 1) * Data.FEATURE_NUMBER] = torch.cat((
                    torch.tensor(source_dataframe[w_name].values.reshape(-1,1)),
                    torch.tensor(source_dataframe[l_name].values.reshape(-1,1)),
                    torch.tensor(source_dataframe[w_name].values.reshape(-1,1) / source_dataframe[l_name].values.reshape(-1,1)),
                    torch.tensor(source_dataframe[w_name].values.reshape(-1,1) * source_dataframe[l_name].values.reshape(-1,1)),
                    torch.tensor(1 / (source_dataframe[w_name].values.reshape(-1,1) * source_dataframe[l_name].values.reshape(-1,1))),
                    torch.tensor(1 / (source_dataframe[l_name].values.reshape(-1,1))),
                    # 6 -> 10特征数量
                    torch.tensor(source_dataframe[w_name].values.reshape(-1,1) * source_dataframe[w_name].values.reshape(-1,1)),
                    torch.tensor(source_dataframe[l_name].values.reshape(-1,1) * source_dataframe[l_name].values.reshape(-1,1)),
                    torch.tensor(1 / (source_dataframe[w_name].values.reshape(-1,1) * source_dataframe[l_name].values.reshape(-1,1) * source_dataframe[l_name].values.reshape(-1,1))),
                    torch.tensor(1 / source_dataframe[w_name].values.reshape(-1,1))
                ), dim=1)
            for index, other_feature in enumerate(other_lst):
                feature_tensor[:, Data.FEATURE_NUMBER * (len(device_description)) + index] = torch.tensor(source_dataframe[other_feature].values)
            return feature_tensor
        else:
            raise ValueError("mode must be 0 or 1")
    
    @staticmethod
    def get_dataloader(x_data: torch.Tensor, y_data: torch.Tensor, 
                       train_indices: List[int], test_indices: List[int],
                       batch_size: int) -> Tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader]:
        # if x_data.shape[1] == 83 and torch.min(x_data[:,-3]) < 1e-3:
        #     print("deal")
        #     x_data[:,-3] = x_data[:,-3] * 1e13
        train_x_data = x_data[train_indices]
        train_y_data = y_data[train_indices]
        norm_train_x_data, norm_x_stats = Data.normalize(train_x_data)
        norm_train_y_data, norm_y_stats = Data.normalize(train_y_data)
        test_x_data = x_data[test_indices]
        test_y_data = y_data[test_indices]
        norm_test_x_data = (test_x_data - norm_x_stats["mean"]) / norm_x_stats["std"]
        norm_test_y_data = (test_y_data - norm_y_stats["mean"]) / norm_y_stats["std"]
        # print("1")
        # print(torch.max(test_x_data[:, -3]), torch.min(test_x_data[:, -3]))
        # print("2")
        # print(torch.max(norm_test_x_data[:, -3]), torch.min(norm_test_x_data[:, -3]))
        train_dataset = TensorDataset(norm_train_x_data, norm_train_y_data)
        # print(f"train_x_data mean:{norm_x_stats['mean']}, std:{norm_x_stats['std']}")
        test_dataset = TensorDataset(norm_test_x_data, norm_test_y_data)
        train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        test_dataloader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
        return train_dataloader, test_dataloader
        
    @staticmethod
    def normalize(source_tensor: torch.Tensor) -> Tuple[torch.Tensor, dict]:
        mean_source_tensor, std_source_tensor = source_tensor.mean(dim=0), source_tensor.std(dim=0) + Data.EPS
        normalized_source_tensor = (source_tensor - mean_source_tensor) / std_source_tensor
        return normalized_source_tensor, {"mean": mean_source_tensor, "std": std_source_tensor}