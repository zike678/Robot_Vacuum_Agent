"""
中间件
"""
import sys
import os
sys.path.insert(0, '/home/zike678/wsl_project/RAG与AI Agent/Agent项目')
from typing import Callable
from langchain_core.messages import ToolMessage
from langchain.agents.middleware import wrap_tool_call
from langchain.tools.tool_node import ToolCallRequest
from langgraph.types import Command
from utils.logger_handler import logger
from langchain.agents.middleware import before_model,dynamic_prompt,ModelRequest
from langchain.agents import AgentState
from utils.prompt_loader import load_report_prompts,load_system_prompts
from langgraph.runtime import Runtime


# 打印执行日志
@wrap_tool_call
def monitor_tool(
    request:ToolCallRequest,                                        #请求的数据封装(入参)
    handler:Callable[[ToolCallRequest],ToolMessage | Command],      #执行的函数本身(函数)

) -> ToolMessage | Command:         #工具执行的监控
    logger.info(f"[tool monitor]执行工具: {request.tool_call['name']}")
    logger.info(f"[tool monitor]传入参数: {request.tool_call['args']}")

    try:
        result = handler(request)         #函数调用并传参

        logger.info(f"[tool monitor]工具{request.tool_call['name']}调用成功")
        
        # runtime标记的注入 表示需要生成报告
        if request.tool_call['name'] == 'file_context_for_report':
            request.runtime.context['report'] = True

        return result
    except Exception as e:
        logger.error(f"[tool monitor]工具{request.tool_call['name']}调用失败,原因: {str(e)}")
        raise e
    

@before_model
def log_before_model(
    state:AgentState,       #整个Agent智能体的状态记录
    runtime:Runtime         #记录了整个执行过程中的上下文信息
):          #在模型执行前输出日志
    logger.info(f"[log_before_model]即将调用模型,带有{len(state['messages'])}条消息")

    #打印消息本身的最新的内容和类型
    logger.debug(f"[log_before_model]{type(state['messages'][-1]).__name__} | {state['messages'][-1].content.strip()}")

    return None


@dynamic_prompt         #每一次在生成提示词之前调用此函数
def report_prompt_switch(request:ModelRequest):     #动态切换报告提示词
    # 判断runtime标记是否为真
    is_report = request.runtime.context.get('report',False)
    
    if is_report:           #需要生成报告,返回报告生成提示词内容
        return load_report_prompts()
    
    return load_system_prompts()