import numpy as np
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVC, SVR
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix
)
from sklearn.model_selection import cross_validate

class ModelTrainer:
    """统一的模型训练器类，支持分类和回归任务"""
    
    def __init__(self):
        self.model = None
        self.model_type = None
        self.model_mapping = {
            # 分类器
            "逻辑回归": LogisticRegression,
            "随机森林分类器": RandomForestClassifier,
            "梯度提升分类器": GradientBoostingClassifier,
            "支持向量机分类器": SVC,
            # 回归器
            "线性回归": LinearRegression,
            "岭回归": Ridge,
            "Lasso回归": Lasso,
            "随机森林回归器": RandomForestRegressor,
            "梯度提升回归器": GradientBoostingRegressor,
            "支持向量机回归器": SVR
        }
    
    def train(self, X_train, y_train, model_type="逻辑回归", params=None):
        """训练模型
        
        参数:
            X_train: 训练特征
            y_train: 训练标签
            model_type: 模型类型
            params: 模型参数
        """
        if model_type not in self.model_mapping:
            raise ValueError(f"不支持的模型类型: {model_type}")
        
        # 获取模型类
        model_class = self.model_mapping[model_type]
        
        # 处理模型参数
        model_params = self._get_model_params(model_type, params)
        
        # 创建并训练模型
        self.model = model_class(**model_params)
        self.model.fit(X_train, y_train)
        self.model_type = model_type
        
        return self.model
    
    def predict(self, X):
        """模型预测"""
        if self.model is None:
            raise ValueError("模型尚未训练")
        return self.model.predict(X)
    
    def predict_proba(self, X):
        """预测概率"""
        if self.model is None:
            raise ValueError("模型尚未训练")
        if hasattr(self.model, 'predict_proba'):
            return self.model.predict_proba(X)
        return None
    
    def evaluate(self, X, y):
        """评估模型性能"""
        if self.model is None:
            raise ValueError("模型尚未训练")
        
        # 获取预测结果
        y_pred = self.predict(X)
        y_pred_proba = self.predict_proba(X)
        
        # 计算各种评估指标
        metrics = {
            'Accuracy': accuracy_score(y, y_pred),
            'Precision': precision_score(y, y_pred, average='binary'),
            'Recall': recall_score(y, y_pred, average='binary'),
            'F1': f1_score(y, y_pred, average='binary')
        }
        
        # 如果模型支持概率预测，计算AUC
        if y_pred_proba is not None:
            metrics['AUC'] = roc_auc_score(y, y_pred_proba[:, 1])
        
        return metrics
    
    def cross_validate(self, X, y, model_type="逻辑回归", cv=5, params=None):
        """交叉验证
        
        参数:
            X: 特征数据
            y: 标签数据
            model_type: 模型类型
            cv: 交叉验证折数
            params: 模型参数字典
        """
        if model_type not in self.model_mapping:
            raise ValueError(f"不支持的模型类型: {model_type}")
        
        # 获取模型类和参数
        model_class = self.model_mapping[model_type]
        model_params = self._get_model_params(model_type, params)
        
        # 创建模型
        model = model_class(**model_params)
        
        # 定义评估指标
        scoring = {
            'accuracy': 'accuracy',
            'precision': 'precision',
            'recall': 'recall',
            'f1': 'f1',
            'roc_auc': 'roc_auc'
        }
        
        # 执行交叉验证
        from sklearn.model_selection import KFold
        kf = KFold(n_splits=cv, shuffle=True, random_state=42)
        
        # 初始化存储每一折的数据
        cv_results = {
            'train_accuracy': [], 'test_accuracy': [],
            'train_precision': [], 'test_precision': [],
            'train_recall': [], 'test_recall': [],
            'train_f1': [], 'test_f1': [],
            'train_roc_auc': [], 'test_roc_auc': [],
            'estimator': [], 'test_X': [], 'test_y': []
        }
        
        # 用于跟踪最佳模型
        best_score = -1
        best_estimator = None
        
        # 对每一折进行训练和评估
        for train_idx, test_idx in kf.split(X):
            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
            
            # 训练模型
            estimator = model_class(**model_params)
            estimator.fit(X_train, y_train)
            
            # 获取预测结果
            y_train_pred = estimator.predict(X_train)
            y_test_pred = estimator.predict(X_test)
            y_train_proba = estimator.predict_proba(X_train)[:, 1]
            y_test_proba = estimator.predict_proba(X_test)[:, 1]
            
            # 计算并存储评估指标
            cv_results['train_accuracy'].append(accuracy_score(y_train, y_train_pred))
            cv_results['test_accuracy'].append(accuracy_score(y_test, y_test_pred))
            cv_results['train_precision'].append(precision_score(y_train, y_train_pred))
            cv_results['test_precision'].append(precision_score(y_test, y_test_pred))
            cv_results['train_recall'].append(recall_score(y_train, y_train_pred))
            cv_results['test_recall'].append(recall_score(y_test, y_test_pred))
            cv_results['train_f1'].append(f1_score(y_train, y_train_pred))
            cv_results['test_f1'].append(f1_score(y_test, y_test_pred))
            cv_results['train_roc_auc'].append(roc_auc_score(y_train, y_train_proba))
            cv_results['test_roc_auc'].append(roc_auc_score(y_test, y_test_proba))
            
            # 跟踪最佳模型（基于测试集F1分数）
            current_score = cv_results['test_f1'][-1]
            if current_score > best_score:
                best_score = current_score
                best_estimator = estimator
            
            # 存储模型和测试数据
            cv_results['estimator'].append(estimator)
            cv_results['test_X'].append(X_test)
            cv_results['test_y'].append(y_test)
        
        # 将列表转换为numpy数组
        for key in cv_results:
            if key not in ['estimator', 'test_X', 'test_y']:
                cv_results[key] = np.array(cv_results[key])
        
        # 保存最佳模型到实例属性
        if best_estimator is not None:
            self.model = best_estimator
        
        return cv_results
    
    def _get_model_params(self, model_type, params):
        """获取模型参数"""
        default_params = {
            "逻辑回归": {
                'random_state': 42,
                'max_iter': 1000
            },
            "随机森林分类器": {
                'random_state': 42,
                'n_estimators': 100,
                'max_depth': 5
            },
            "梯度提升分类器": {
                'random_state': 42,
                'n_estimators': 100,
                'max_depth': 5
            },
            "支持向量机分类器": {
                'random_state': 42,
                'probability': True
            }
        }
        
        # 获取默认参数
        model_params = default_params[model_type].copy()
        
        # 更新用户指定的参数
        if params:
            for key, value in params.items():
                if key in ['n_estimators', 'max_depth', 'C']:
                    model_params[key] = value
        
        return model_params
    
    @property
    def feature_importances_(self):
        """获取特征重要性"""
        if self.model is None:
            return None
        
        if hasattr(self.model, 'feature_importances_'):
            return self.model.feature_importances_
        elif hasattr(self.model, 'coef_'):
            return np.abs(self.model.coef_[0])
        
        return None