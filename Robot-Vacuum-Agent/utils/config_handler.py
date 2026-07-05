"""
yaml配置文件
"""
import sys
import os
sys.path.insert(0, '/home/zike678/wsl_project/RAG与AI Agent/Agent项目')
import yaml
from utils.path_tool import get_abs_path


# 加载rag相关配置文件
def load_rag_config(
        config_path:str = get_abs_path("config/rag.yml"),
        encoding:str = 'utf-8'
        ):
    with open(config_path,'r',encoding=encoding) as f:
        return yaml.load(f,Loader=yaml.FullLoader)
    
# 加载chroma相关配置文件
def load_chroma_config(
        config_path:str = get_abs_path("config/chroma.yml"),
        encoding:str = 'utf-8'
        ):
    with open(config_path,'r',encoding=encoding) as f:
        return yaml.load(f,Loader=yaml.FullLoader)
    
# 加载prompts相关配置文件
def load_prompts_config(
        config_path:str = get_abs_path("config/prompts.yml"),
        encoding:str = 'utf-8'
        ):
    with open(config_path,'r',encoding=encoding) as f:
        return yaml.load(f,Loader=yaml.FullLoader)
    
# 加载agent相关配置文件
def load_agent_config(
        config_path:str = get_abs_path("config/agent.yml"),
        encoding:str = 'utf-8'
        ):
    with open(config_path,'r',encoding=encoding) as f:
        return yaml.load(f,Loader=yaml.FullLoader)
    
    
# 生成对应的配置文件对象 便于直接调用
rag_conf = load_rag_config()
chroma_conf = load_chroma_config()
prompts_conf = load_prompts_config()
agent_conf = load_agent_config()