"""
日志工具
"""

from utils.path_tool import get_abs_path
from datetime import datetime
import logging
import os


# 日志保存的根目录
LOG_ROOT = get_abs_path("logs")

# 确保日志的目录存在
os.makedirs(LOG_ROOT,exist_ok=True)

# 日志的格式配置
DEFAULT_LOG_FORMAT = logging.Formatter(
   '%(asctime)s - %(name)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s'
)


def get_logger(
        name:str = 'agent',
        console_level:int = logging.INFO,       #控制台日志默认级别
        file_level:int = logging.DEBUG,         #文件日志默认级别
        log_file = None
) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)          #设置默认级别

    # 避免重复添加Handler
    if logger.handlers:
        return logger
    
    # 控制台Handler
    # 会在控制台显示日志
    console_handler = logging.StreamHandler()
    console_handler.setLevel(console_level)             #日志级别
    console_handler.setFormatter(DEFAULT_LOG_FORMAT)    #设置日志格式

    # 添加Handler
    logger.addHandler(console_handler)

    # 文件Handler
    if not log_file:            #日志文件的存放绝对路径
        log_file = os.path.join(LOG_ROOT, f"{name}_{datetime.now().strftime("%Y%m%d")}.log")

    
    file_handler = logging.FileHandler(log_file,encoding='utf-8')
    file_handler.setLevel(file_level)
    file_handler.setFormatter(DEFAULT_LOG_FORMAT)

    # 添加Handler
    logger.addHandler(file_handler)

    return logger

# 快捷获取日志管理器
logger = get_logger()