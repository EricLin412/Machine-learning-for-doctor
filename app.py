import streamlit as st
import rpy2.robjects as robjects
from rpy2.robjects import pandas2ri
from rpy2.robjects.conversion import localconverter
import threading

# 初始化rpy2转换规则并确保线程安全
pandas2ri.activate()
converter = robjects.default_converter + pandas2ri.converter

# 确保在主线程中设置全局转换规则
if threading.current_thread() is threading.main_thread():
    robjects.conversion.set_conversion(converter)

from src.pages import (
    login,
    data_upload,
    data_processing,
    feature_engineering,
    feature_selection,
    model_training,
    fpca
)
from src.utils.state_management import initialize_session_state

def main():
    st.set_page_config(
        page_title="CLx智慧科研平台",
        page_icon="📊",
        layout="wide"
    )
    
    # 初始化session state
    initialize_session_state()
    
    # 检查用户是否已登录
    if not st.session_state.get('logged_in', False):
        # 显示登录页面
        login.render()
    else:
        # 显示主界面
        st.title(f"CLx智慧科研平台")
        
        # 添加退出登录按钮
        if st.sidebar.button("退出登录"):
            # 清除登录状态
            st.session_state.logged_in = False
            if 'logged_user' in st.session_state:
                del st.session_state.logged_user
            st.experimental_rerun()
        
        # 创建主功能选择
        main_tab1, main_tab2 = st.tabs([
            "📊 函数型主成分分析",
            "🧠 机器学习"
        ])
        
        # 函数型主成分分析功能
        with main_tab1:
            fpca.render()
        
        # 机器学习功能
        with main_tab2:
            # 创建机器学习子标签页
            tab1, tab2, tab3, tab4, tab5 = st.tabs([
                "📂 数据上传",
                "🔄 数据处理",
                "⚙️ 特征工程",
                "🎯 特征选择",
                "🤖 模型训练"
            ])
        
            # 渲染机器学习各个页面
            with tab1:
                data_upload.render()
            
            with tab2:
                data_processing.render()
            
            with tab3:
                feature_engineering.render()
            
            with tab4:
                feature_selection.render()
            
            with tab5:
                model_training.render()

if __name__ == "__main__":
    main()