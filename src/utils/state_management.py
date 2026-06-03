import streamlit as st
from src.data_processor import DataProcessor
from src.feature_selector import FeatureSelector
from src.model_trainer import ModelTrainer

def initialize_session_state():
    """初始化所有需要的session state变量"""
    # 登录相关
    if 'logged_in' not in st.session_state:
        st.session_state.logged_in = False
    if 'username' not in st.session_state:
        st.session_state.username = None
        
    # 数据相关
    if 'data' not in st.session_state:
        st.session_state.data = None
    if 'processed_data' not in st.session_state:
        st.session_state.processed_data = None
    if 'engineered_data' not in st.session_state:
        st.session_state.engineered_data = None
    
    # 特征和目标变量
    if 'X' not in st.session_state:
        st.session_state.X = None
    if 'y' not in st.session_state:
        st.session_state.y = None
    if 'feature_columns' not in st.session_state:
        st.session_state.feature_columns = None
    if 'target_column' not in st.session_state:
        st.session_state.target_column = None
    
    # 模型相关
    if 'model' not in st.session_state:
        st.session_state.model = None
    if 'model_results' not in st.session_state:
        st.session_state.model_results = None
    
    # 处理器和选择器
    if 'feature_selector' not in st.session_state:
        st.session_state.feature_selector = FeatureSelector()
    if 'data_processor' not in st.session_state:
        st.session_state.data_processor = DataProcessor()
    if 'model_trainer' not in st.session_state:
        st.session_state.model_trainer = ModelTrainer()
    
    # 状态标志
    if 'data_uploaded' not in st.session_state:
        st.session_state.data_uploaded = False
    if 'data_processed' not in st.session_state:
        st.session_state.data_processed = False
    if 'features_engineered' not in st.session_state:
        st.session_state.features_engineered = False
    if 'features_selected' not in st.session_state:
        st.session_state.features_selected = False
    if 'model_trained' not in st.session_state:
        st.session_state.model_trained = False

def reset_state():
    """重置所有状态"""
    for key in list(st.session_state.keys()):
        del st.session_state[key]
    initialize_session_state()

def update_state(key, value):
    """更新状态值"""
    st.session_state[key] = value

def get_state(key, default=None):
    """获取状态值"""
    return st.session_state.get(key, default)