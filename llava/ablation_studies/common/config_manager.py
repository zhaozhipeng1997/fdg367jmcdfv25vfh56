"""
消融实验配置管理
负责加载、合并和验证实验配置
"""

import os
import yaml
from typing import Dict, Any, Optional


class AblationConfig:
    """消融实验配置管理类"""

    def __init__(self, config_path: Optional[str] = None):
        """
        初始化配置管理器

        Parameters
        ----------
        config_path : str, optional
            配置文件路径，如果为None则创建默认配置
        """
        self.config_path = config_path
        self.config = self.load_config(config_path) if config_path else self.get_default_config()
        self.validate_config()

    @staticmethod
    def get_default_config() -> Dict[str, Any]:
        """获取默认配置"""
        return {
            'experiment': {
                'name': 'default_ablation',
                'model': 'llava_7b',
                'test_samples': 100,
                'output': {
                    'results_dir': './results',
                    'format': 'text',
                    'save_raw_data': False
                }
            }
        }

    def load_config(self, config_path: str) -> Dict[str, Any]:
        """
        加载配置文件

        Parameters
        ----------
        config_path : str
            配置文件路径

        Returns
        -------
        dict
            配置字典
        """
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"Config file not found: {config_path}")

        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)

        # 如果配置中包含基础配置，则合并
        if 'base_config' in config:
            base_config = self.load_base_config(config['base_config'], config_path)
            # 合并配置，实验配置覆盖基础配置
            config = self.merge_configs(base_config, config)

        return config

    def load_base_config(self, base_config_rel_path: str, current_config_path: str) -> Dict[str, Any]:
        """
        加载基础配置

        Parameters
        ----------
        base_config_rel_path : str
            基础配置相对路径
        current_config_path : str
            当前配置文件路径

        Returns
        -------
        dict
            基础配置字典
        """
        # 构建绝对路径
        current_dir = os.path.dirname(current_config_path)
        base_config_path = os.path.join(current_dir, base_config_rel_path)

        if not os.path.exists(base_config_path):
            # 尝试从项目根目录加载
            project_root = os.path.dirname(os.path.dirname(os.path.dirname(current_dir)))
            base_config_path = os.path.join(project_root, base_config_rel_path)

        if not os.path.exists(base_config_path):
            raise FileNotFoundError(f"Base config file not found: {base_config_rel_path}")

        with open(base_config_path, 'r') as f:
            return yaml.safe_load(f)

    def merge_configs(self, base_config: Dict[str, Any], experiment_config: Dict[str, Any]) -> Dict[str, Any]:
        """
        合并基础配置和实验配置

        Parameters
        ----------
        base_config : dict
            基础配置
        experiment_config : dict
            实验配置

        Returns
        -------
        dict
            合并后的配置
        """
        # 深度合并字典
        def deep_merge(base, override):
            if not isinstance(base, dict) or not isinstance(override, dict):
                return override

            merged = base.copy()
            for key, value in override.items():
                if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
                    merged[key] = deep_merge(merged[key], value)
                else:
                    merged[key] = value
            return merged

        return deep_merge(base_config, experiment_config)

    def validate_config(self):
        """验证配置的完整性和有效性"""
        required_fields = ['experiment']

        for field in required_fields:
            if field not in self.config:
                raise ValueError(f"Missing required field in config: {field}")

        # 验证实验配置
        experiment_config = self.config['experiment']
        required_experiment_fields = ['name', 'model', 'test_samples']

        for field in required_experiment_fields:
            if field not in experiment_config:
                raise ValueError(f"Missing required field in experiment config: {field}")

        # 验证测试样本数量
        test_samples = experiment_config['test_samples']
        if not isinstance(test_samples, int) or test_samples <= 0:
            raise ValueError(f"Invalid test_samples value: {test_samples}. Must be positive integer.")

        # 验证模型名称
        model_name = experiment_config['model']
        valid_models = ['llava_7b', 'llava_13b', 'llava_next_7b', 'llava_next_13b']
        if model_name not in valid_models:
            print(f"Warning: Model '{model_name}' may not be supported. Valid models: {valid_models}")

    def get_experiment_name(self) -> str:
        """获取实验名称"""
        return self.config['experiment']['name']

    def get_model_name(self) -> str:
        """获取模型名称"""
        return self.config['experiment']['model']

    def get_test_samples(self) -> int:
        """获取测试样本数量"""
        return self.config['experiment']['test_samples']

    def get_output_dir(self) -> str:
        """获取输出目录"""
        output_config = self.config['experiment'].get('output', {})
        results_dir = output_config.get('results_dir', './results')

        # 如果是相对路径，转换为相对于配置文件的绝对路径
        if not os.path.isabs(results_dir) and self.config_path:
            config_dir = os.path.dirname(self.config_path)
            results_dir = os.path.join(config_dir, results_dir)

        return results_dir

    def get_output_format(self) -> str:
        """获取输出格式"""
        output_config = self.config['experiment'].get('output', {})
        return output_config.get('format', 'text')

    def should_save_raw_data(self) -> bool:
        """是否保存原始数据"""
        output_config = self.config['experiment'].get('output', {})
        return output_config.get('save_raw_data', False)

    def get_experiment_params(self, section: str = None) -> Dict[str, Any]:
        """
        获取实验参数

        Parameters
        ----------
        section : str, optional
            参数部分名称，如果为None则返回所有参数

        Returns
        -------
        dict
            实验参数
        """
        if section:
            return self.config['experiment'].get(section, {})
        return self.config['experiment']

    def get_layer_sampling_config(self, sampling_type: str = None) -> Dict[str, Any]:
        """
        获取层采样配置

        Parameters
        ----------
        sampling_type : str, optional
            采样类型（'dense'或'sparse'），如果为None则返回所有配置

        Returns
        -------
        dict
            层采样配置
        """
        layer_config = self.config['experiment'].get('layer_sampling', {})

        if sampling_type:
            return layer_config.get(sampling_type, {})

        return layer_config

    def get_mediator_summary_methods(self) -> list:
        """获取中介变量汇总方法列表"""
        return self.config['experiment'].get('mediator_summary_methods', [])

    def get_bias_metrics(self) -> list:
        """获取偏见度量方法列表"""
        return self.config['experiment'].get('bias_metrics', [])

    def get_estimators(self) -> list:
        """获取估计器列表"""
        return self.config['experiment'].get('estimators', [])

    def get_consistency_tests(self) -> list:
        """获取一致性检验列表"""
        return self.config['experiment'].get('consistency_tests', [])

    def save_config(self, output_path: str):
        """
        保存配置到文件

        Parameters
        ----------
        output_path : str
            输出文件路径
        """
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        with open(output_path, 'w') as f:
            yaml.dump(self.config, f, default_flow_style=False, indent=2)

        print(f"Config saved to: {output_path}")

    def update_config(self, updates: Dict[str, Any]):
        """
        更新配置

        Parameters
        ----------
        updates : dict
            配置更新
        """
        def deep_update(base, update):
            for key, value in update.items():
                if key in base and isinstance(base[key], dict) and isinstance(value, dict):
                    deep_update(base[key], value)
                else:
                    base[key] = value

        deep_update(self.config, updates)
        self.validate_config()

    def __str__(self) -> str:
        """返回配置的字符串表示"""
        import json
        return json.dumps(self.config, indent=2, default=str)