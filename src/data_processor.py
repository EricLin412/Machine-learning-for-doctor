import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.impute import SimpleImputer
import streamlit as st

class DataProcessor:
    """数据处理类"""
    
    def __init__(self):
        self.scalers = {
            'standard': StandardScaler(),
            'minmax': MinMaxScaler(),
            'robust': RobustScaler()
        }
        self.imputers = {
            'mean': SimpleImputer(strategy='mean'),
            'median': SimpleImputer(strategy='median'),
            'most_frequent': SimpleImputer(strategy='most_frequent')
        }
        self.target_threshold = None
        
    def process_data(self, data, target_column=None, scaling_method='standard', impute_strategy='mean'):
        """处理数据"""
        processed_data = data.copy()
        
        # 分离目标变量
        if target_column:
            target = processed_data[target_column]
            features = processed_data.drop(columns=[target_column])
        else:
            features = processed_data
        
        # 处理缺失值
        if impute_strategy != "不处理":
            features = self._handle_missing_values(features, strategy=impute_strategy)
        
        # 数据标准化
        if scaling_method != "不处理":
            features = self._scale_data(features, method=scaling_method)
        
        # 重新组合数据
        if target_column:
            processed_data = pd.concat([features, target], axis=1)
        else:
            processed_data = features
        
        return processed_data
    
    def _handle_missing_values(self, data, strategy='mean'):
        """处理缺失值"""
        if strategy not in self.imputers:
            raise ValueError(f"不支持的缺失值处理方法: {strategy}")
        
        imputer = self.imputers[strategy]
        numeric_cols = data.select_dtypes(include=['float64', 'int64']).columns
        
        if len(numeric_cols) > 0:
            data[numeric_cols] = pd.DataFrame(
                imputer.fit_transform(data[numeric_cols]),
                columns=numeric_cols,
                index=data.index
            )
        
        return data
    
    def _scale_data(self, data, method='standard'):
        """数据标准化"""
        if method not in self.scalers:
            raise ValueError(f"不支持的标准化方法: {method}")
        
        scaler = self.scalers[method]
        numeric_cols = data.select_dtypes(include=['float64', 'int64']).columns
        
        if len(numeric_cols) > 0:
            data[numeric_cols] = pd.DataFrame(
                scaler.fit_transform(data[numeric_cols]),
                columns=numeric_cols,
                index=data.index
            )
        
        return data
    
    def convert_to_binary(self, series, method='median'):
        """将连续变量转换为二分类变量"""
        if method == 'median':
            self.target_threshold = series.median()
        elif method == 'mean':
            self.target_threshold = series.mean()
        else:
            self.target_threshold = float(method)
        
        # 转换为二分类
        y_binary = (series > self.target_threshold).astype(int)
        
        # 检查类别分布
        unique_classes = np.unique(y_binary)
        if len(unique_classes) < 2:
            st.warning("目标变量只有一个类别，无法进行分类任务。请检查数据。")
            return None  # 返回 None 以指示错误
        
        positive_ratio = y_binary.mean()
        if positive_ratio > 0.9:  # 如果正样本比例过高
            st.warning(f"警告：正样本比例过高 ({positive_ratio:.2%})，可能需要调整阈值")
        elif positive_ratio < 0.1:  # 如果负样本比例过高
            st.warning(f"警告：正样本比例过低 ({positive_ratio:.2%})，可能需要调整阈值")
            
        return y_binary
    
    def split_features_target(self, df, target_column):
        """分离特征和目标变量"""
        X = df.drop(columns=[target_column])
        y = df[target_column]
        return X, y
    
    def get_feature_importance(self, df):
        """计算特征之间的相关性"""
        numeric_columns = df.select_dtypes(include=[np.number]).columns
        correlation_matrix = df[numeric_columns].corr()
        return correlation_matrix
    
    def impute_missing_values(self, data, strategy='mean'):
        """处理缺失值"""
        imputer = SimpleImputer(strategy=strategy)
        return imputer.fit_transform(data.values.reshape(-1, 1)).ravel() 