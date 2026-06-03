import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np
from scipy.stats import gaussian_kde
# 在文件开头导入部分添加
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']  # 设置 Matplotlib 默认字体
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

def create_confusion_matrix_plot(cm, title="混淆矩阵"):
    """创建混淆矩阵可视化"""
    cm_df = pd.DataFrame(
        cm,
        index=['实际负例', '实际正例'],
        columns=['预测负例', '预测正例']
    )
    
    fig = px.imshow(
        cm_df,
        title=title,
        color_continuous_scale='RdBu'
    )
    
    # 添加数值标注
    for i in range(len(cm)):
        for j in range(len(cm[i])):
            fig.add_annotation(
                x=j,
                y=i,
                text=str(int(cm[i, j])),
                showarrow=False,
                font=dict(color="white", size=14)
            )
    
    fig.update_layout(
        xaxis_title="预测类别",
        yaxis_title="实际类别",
        font=dict(family="Microsoft YaHei"),  # 设置 Plotly 字体
    )
    
    return fig

def create_roc_curve_plot(fpr, tpr, auc_score):
    """创建ROC曲线可视化"""
    roc_df = pd.DataFrame({
        'FPR': fpr,
        'TPR': tpr
    })
    
    fig = px.line(
        roc_df, 
        x='FPR', 
        y='TPR',
        title=f'ROC曲线 (AUC = {auc_score:.4f})'
    )
    
    fig.add_trace(
        px.line(
            pd.DataFrame({'x': [0, 1], 'y': [0, 1]}),
            x='x', 
            y='y'
        ).data[0]
    )
    
    fig.update_layout(
        showlegend=False,
        xaxis_title="假正例率",
        yaxis_title="真正例率",
        xaxis=dict(range=[0, 1]),
        yaxis=dict(range=[0, 1]),
        font=dict(family="Microsoft YaHei"),  # 设置 Plotly 字体
    )
    
    return fig

def create_distribution_plot(data, plot_type, settings):
    """创建数据分布可视化"""
    if plot_type == "直方图":
        fig = px.histogram(
            data,
            nbins=settings['n_bins'],
            opacity=settings['opacity'],
            color_discrete_sequence=getattr(px.colors.sequential, settings['color_theme']),
            title=f"{data.name}的分布直方图"
        )
        
        # 添加核密度估计曲线
        kde = gaussian_kde(data.dropna())
        x_range = np.linspace(data.min(), data.max(), 200)
        y_kde = kde(x_range)
        
        # 归一化KDE以匹配直方图高度
        hist, bin_edges = np.histogram(data.dropna(), bins=settings['n_bins'])
        scaling_factor = max(hist) / max(y_kde)
        y_kde = y_kde * scaling_factor
        
        fig.add_scatter(
            x=x_range,
            y=y_kde,
            mode='lines',
            name='密度曲线',
            line=dict(color='red', width=2)
        )
        
    else:  # 密度图
        fig = px.density_contour(
            data.to_frame(),
            x=data.name,
            color_discrete_sequence=getattr(px.colors.sequential, settings['color_theme']),
            title=f"{data.name}的密度图"
        )
    
    # 更新图形布局
    fig.update_layout(
        width=settings['plot_width'],
        height=settings['plot_height'],
        showlegend=True,
        plot_bgcolor='white',
        title_x=0.5,
        font=dict(family="Microsoft YaHei"),  # 设置 Plotly 字体
    )
    
    # 更新坐标轴
    fig.update_xaxes(
        title_text=data.name,
        gridcolor='lightgray',
        showgrid=settings['show_grid']
    )
    fig.update_yaxes(
        title_text='频数' if plot_type == "直方图" else '密度',
        gridcolor='lightgray',
        showgrid=settings['show_grid']
    )
    
    return fig

def create_feature_importance_plot(importance_scores, feature_names, title="特征重要性"):
    """创建特征重要性可视化"""
    importance_df = pd.DataFrame({
        '特征': feature_names,
        '重要性': importance_scores
    }).sort_values('重要性', ascending=True)
    
    fig = px.bar(
        importance_df,
        x='重要性',
        y='特征',
        orientation='h',
        title=title
    )
    
    fig.update_layout(
        plot_bgcolor='white',
        showlegend=False,
        title_x=0.5,
        yaxis={'categoryorder': 'total ascending'},
        font=dict(family="Microsoft YaHei"),  # 设置 Plotly 字体
    )
    
    return fig

def create_correlation_heatmap(data, colorscale='RdBu', show_values=False):
    """创建相关性热力图"""
    corr_matrix = data.corr()
    
    fig = px.imshow(
        corr_matrix,
        color_continuous_scale=colorscale,
        aspect='auto'
    )
    
    if show_values:
        for i in range(len(corr_matrix.columns)):
            for j in range(len(corr_matrix.index)):
                fig.add_annotation(
                    x=i,
                    y=j,
                    text=f"{corr_matrix.iloc[i, j]:.2f}",
                    showarrow=False,
                    font=dict(size=8)
                )
    
    fig.update_layout(
        title="特征相关性热力图",
        title_x=0.5,
        width=800,
        height=800,
        font=dict(family="Microsoft YaHei"),  # 设置 Plotly 字体
    )
    
    return fig 

# PDC主成分分析可视化函数
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

def create_scree_plot(pca):
    """
    创建PCA碎石图，显示各主成分的解释方差比例
    
    参数:
        pca: 已拟合的PCA对象
    
    返回:
        matplotlib图形对象
    """
    explained_variance = pca.explained_variance_ratio_ * 100
    n_components = len(explained_variance)
    
    # 计算累积解释方差
    cumulative_variance = np.cumsum(explained_variance)
    
    fig, ax1 = plt.subplots(figsize=(10, 6))
    
    # 绘制条形图 - 各主成分解释方差
    ax1.bar(range(1, n_components + 1), explained_variance, alpha=0.7, color='steelblue',
            label='单个主成分解释方差')
    ax1.set_xlabel('主成分')
    ax1.set_ylabel('解释方差比例 (%)')
    ax1.set_xticks(range(1, n_components + 1))
    
    # 创建第二个Y轴 - 累积解释方差
    ax2 = ax1.twinx()
    ax2.plot(range(1, n_components + 1), cumulative_variance, 'ro-', linewidth=2, label='累积解释方差')
    ax2.set_ylabel('累积解释方差比例 (%)')
    ax2.set_ylim([0, 105])
    
    # 添加图例
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left')
    
    plt.title('PCA碎石图')
    plt.grid(alpha=0.3)
    plt.tight_layout()
    
    return fig

def create_loading_plot(pca, feature_names, pc_indices=[0, 1]):
    """
    创建PCA载荷图，显示各特征在选定主成分上的载荷
    
    参数:
        pca: 已拟合的PCA对象
        feature_names: 特征名称列表
        pc_indices: 要绘制的主成分索引，默认为[0, 1]表示PC1和PC2
    
    返回:
        matplotlib图形对象
    """
    loadings = pca.components_.T
    
    # 获取指定主成分的载荷
    pc_x_loadings = loadings[:, pc_indices[0]]
    pc_y_loadings = loadings[:, pc_indices[1]]
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # 绘制散点图
    ax.scatter(pc_x_loadings, pc_y_loadings, alpha=0.7)
    
    # 添加特征标签
    for i, feature in enumerate(feature_names):
        ax.annotate(feature, (pc_x_loadings[i], pc_y_loadings[i]), 
                   xytext=(5, 5), textcoords='offset points')
    
    # 添加坐标轴和参考线
    ax.axhline(y=0, color='k', linestyle='-', alpha=0.3)
    ax.axvline(x=0, color='k', linestyle='-', alpha=0.3)
    
    # 添加单位圆
    circle = plt.Circle((0, 0), 1, fill=False, color='gray', linestyle='--')
    ax.add_patch(circle)
    
    # 设置轴标签和标题
    ax.set_xlabel(f'PC{pc_indices[0]+1} 载荷')
    ax.set_ylabel(f'PC{pc_indices[1]+1} 载荷')
    ax.set_title('PCA载荷图')
    
    # 设置轴范围为正方形
    max_val = max(abs(loadings[:, pc_indices].min()), abs(loadings[:, pc_indices].max())) * 1.1
    ax.set_xlim(-max_val, max_val)
    ax.set_ylim(-max_val, max_val)
    
    ax.grid(alpha=0.3)
    plt.tight_layout()
    
    return fig

def create_biplot(pca, X, feature_names, pc_indices=[0, 1], scale=1):
    """
    创建PCA双标图，同时显示样本点和特征载荷
    
    参数:
        pca: 已拟合的PCA对象
        X: 原始数据矩阵（已标准化）
        feature_names: 特征名称列表
        pc_indices: 要绘制的主成分索引，默认为[0, 1]表示PC1和PC2
        scale: 载荷向量的缩放因子
    
    返回:
        matplotlib图形对象
    """
    # 获取主成分得分
    scores = pca.transform(X)
    
    # 获取载荷
    loadings = pca.components_.T * scale
    
    # 创建图形
    fig, ax = plt.subplots(figsize=(12, 10))
    
    # 绘制样本点
    ax.scatter(scores[:, pc_indices[0]], scores[:, pc_indices[1]], 
              alpha=0.5, color='steelblue', label='样本')
    
    # 绘制载荷向量
    for i, feature in enumerate(feature_names):
        ax.arrow(0, 0, loadings[i, pc_indices[0]], loadings[i, pc_indices[1]], 
                color='r', alpha=0.7, head_width=0.1)
        ax.text(loadings[i, pc_indices[0]] * 1.1, loadings[i, pc_indices[1]] * 1.1, 
               feature, color='r', ha='center', va='center')
    
    # 添加坐标轴和参考线
    ax.axhline(y=0, color='k', linestyle='-', alpha=0.3)
    ax.axvline(x=0, color='k', linestyle='-', alpha=0.3)
    
    # 设置轴标签和标题
    explained_var = pca.explained_variance_ratio_[pc_indices] * 100
    ax.set_xlabel(f'PC{pc_indices[0]+1} ({explained_var[0]:.2f}%)')
    ax.set_ylabel(f'PC{pc_indices[1]+1} ({explained_var[1]:.2f}%)')
    ax.set_title('PCA双标图')
    
    # 设置轴范围
    max_score = max(abs(scores[:, pc_indices].min()), abs(scores[:, pc_indices].max())) * 1.1
    ax.set_xlim(-max_score, max_score)
    ax.set_ylim(-max_score, max_score)
    
    ax.grid(alpha=0.3)
    plt.tight_layout()
    
    return fig