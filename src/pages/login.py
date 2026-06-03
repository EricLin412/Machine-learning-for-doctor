import streamlit as st
import time
import os
import base64

def get_image_base64(image_path):
    """将图片转换为base64编码"""
    with open(image_path, "rb") as img_file:
        return base64.b64encode(img_file.read()).decode('utf-8')

def render():
    """渲染登录页面"""
    # 设置页面背景和样式
    st.markdown("""
    <style>
    body {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        background-attachment: fixed;
        background-size: cover;
    }
    </style>
    """, unsafe_allow_html=True)
    
    # 加载外部CSS文件
    css_file = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'assets', 'css', 'style.css')
    with open(css_file, 'r', encoding='utf-8') as f:
        st.markdown(f'<style>{f.read()}</style>', unsafe_allow_html=True)
    
    # 添加FontAwesome图标支持
    st.markdown("""
    <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.0.0-beta3/css/all.min.css">
    """, unsafe_allow_html=True)
    
    # 创建两列布局
    col1, col2 = st.columns([1, 1])
    
    # 左侧平台信息
    with col1:
        # 使用PNG图片作为logo
        logo_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'assets', 'images', 'logo.png')
        st.markdown(f"""
        <div class="platform-info">
            <div class="platform-logo"><img src="data:image/png;base64,{get_image_base64(logo_path)}" alt="CLx Logo"></div>
            <div class="platform-subtitle">智能数据分析 · 高效特征工程 · 精准模型训练</div>
        </div>
        """, unsafe_allow_html=True)
        
        # 添加一些科技感的图标
        st.markdown("""
        <div style="width: 100%;">
            <div class="tech-icons">
                <i class="fas fa-chart-line tech-icon"></i>
                <i class="fas fa-brain tech-icon"></i>
                <i class="fas fa-database tech-icon"></i>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        # 添加平台特点
        st.markdown("""
        <div style="margin: 3rem 0 0 2rem; padding: 1.5rem; background: rgba(255, 255, 255, 0.7); border-radius: 12px; box-shadow: 0 4px 6px rgba(0, 0, 0, 0.05);">
            <div style="display: flex; align-items: flex-start; margin-bottom: 2rem;">
                <div style="background: #EEF2FF; padding: 1rem; border-radius: 50%; margin-right: 1.5rem;">
                    <i class="fas fa-rocket" style="font-size: 1.8rem; color: #3B82F6;"></i>
                </div>
                <div style="flex: 1;">
                    <h3 style="margin: 0; color: #1E3A8A; font-size: 1.4rem; font-weight: 600;">高效数据处理</h3>
                    <p style="margin: 0.8rem 0 0 0; color: #4B5563; line-height: 1.6;">快速导入、清洗和转换各类科研数据</p>
                </div>
            </div>
            <div style="display: flex; align-items: flex-start; margin-bottom: 2rem;">
                <div style="background: #EEF2FF; padding: 1rem; border-radius: 50%; margin-right: 1.5rem;">
                    <i class="fas fa-lightbulb" style="font-size: 1.8rem; color: #3B82F6;"></i>
                </div>
                <div style="flex: 1;">
                    <h3 style="margin: 0; color: #1E3A8A; font-size: 1.4rem; font-weight: 600;">智能特征工程</h3>
                    <p style="margin: 0.8rem 0 0 0; color: #4B5563; line-height: 1.6;">自动化特征提取与优化选择</p>
                </div>
            </div>
            <div style="display: flex; align-items: flex-start;">
                <div style="background: #EEF2FF; padding: 1rem; border-radius: 50%; margin-right: 1.5rem;">
                    <i class="fas fa-cogs" style="font-size: 1.8rem; color: #3B82F6;"></i>
                </div>
                <div style="flex: 1;">
                    <h3 style="margin: 0; color: #1E3A8A; font-size: 1.4rem; font-weight: 600;">精准模型训练</h3>
                    <p style="margin: 0.8rem 0 0 0; color: #4B5563; line-height: 1.6;">多种机器学习算法支持与评估</p>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    # 右侧登录表单
    with col2:
        st.markdown('<div class="login-container">', unsafe_allow_html=True)

        st.markdown('<h2 class="login-header">用户登录</h2>', unsafe_allow_html=True)
        
        # 登录表单
        st.markdown('<div class="login-form">', unsafe_allow_html=True)
        
        # 用户名输入框带图标
        st.markdown('<div style="position: relative;">', unsafe_allow_html=True)
        st.markdown('<i class="fas fa-user" style="position: absolute; left: 10px; top: 50%; transform: translateY(-50%); color: #6B7280; z-index: 1;"></i>', unsafe_allow_html=True)
        username = st.text_input("用户名", key="username", placeholder="请输入用户名")
        st.markdown('</div>', unsafe_allow_html=True)
        
        # 密码输入框带图标
        st.markdown('<div style="position: relative;">', unsafe_allow_html=True)
        st.markdown('<i class="fas fa-lock" style="position: absolute; left: 10px; top: 50%; transform: translateY(-50%); color: #6B7280; z-index: 1;"></i>', unsafe_allow_html=True)
        password = st.text_input("密码", type="password", key="password", placeholder="请输入密码")
        st.markdown('</div>', unsafe_allow_html=True)
        
        # 记住我选项和忘记密码链接在同一行
        col_a, col_b = st.columns(2)
        with col_a:
            remember_me = st.checkbox("记住我", key="remember_me")
        with col_b:
            st.markdown('<div style="text-align: right; padding-top: 0.5rem;"><a href="#">忘记密码？</a></div>', unsafe_allow_html=True)
        
        # 登录按钮
        if st.button("登 录", key="login_button"):
            if username and password:  # 简单验证非空
                # 这里可以添加实际的用户验证逻辑
                # 用户验证逻辑
                valid_credentials = {
                    "admin": "admin",
                    "zxxy": "zxxy123"
                }
                if username in valid_credentials and password == valid_credentials[username]:
                    with st.spinner("登录中..."):
                        time.sleep(1)  # 模拟登录过程
                    # 显示欢迎信息
                    if username == "zxxy":
                        st.success("欢迎您，中信湘雅的用户")
                    else:
                        st.success("登录成功！")
                    time.sleep(2)  # 显示欢迎信息2秒
                    # 设置登录状态
                    st.session_state.logged_in = True
                    st.session_state.logged_user = username
                    # 重新加载页面以显示主界面
                    st.experimental_rerun()
                else:
                    st.error("用户名或密码错误！")
            else:
                st.warning("请输入用户名和密码！")
        
        # 分隔线
        st.markdown('<hr style="margin: 1.5rem 0; border: 0; border-top: 1px solid #E5E7EB;">', unsafe_allow_html=True)
        
        # 其他登录方式
        st.markdown('''
        <div style="text-align: center;">
            <div style="margin-bottom: 1rem; color: #6B7280;">其他登录方式</div>
            <div style="display: flex; justify-content: center; align-items: center; gap: 2rem;">
                <a href="#" style="color: #3B82F6; font-size: 1.5rem;"><i class="fab fa-weixin"></i></a>
                <a href="#" style="color: #3B82F6; font-size: 1.5rem;"><i class="fab fa-qq"></i></a>
                <a href="#" style="color: #3B82F6; font-size: 1.5rem;"><i class="fas fa-mobile-alt"></i></a>
            </div>
        </div>
        ''', unsafe_allow_html=True)
        
        st.markdown('</div>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

def check_login_status():
    """检查用户是否已登录"""
    return st.session_state.get('logged_in', False)