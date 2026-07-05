"""
总结服务类: 用户提问,搜索参考资料,将提问和参考资料提交给模型,让模型总结概括回复
"""
import sys
import os
sys.path.insert(0, '/home/zike678/wsl_project/RAG与AI Agent/Agent项目')
from rag.vector_store import VectorStoreService
from utils.prompt_loader import load_rag_prompts
from langchain_core.prompts import PromptTemplate
from model.factory import chat_model
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document


# 在将提示词提交给模型前打印提示词
def print_prompt(prompt):
    print("="*20)
    print(prompt.to_string())
    print("="*20)
    return prompt


class RagSummarizeService(object):
    def __init__(self):
        self.vector_store=VectorStoreService()                      #向量存储
        self.retriever=self.vector_store.get_retriever()            #向量检索器
        self.prompt_text=load_rag_prompts()                         #提示词文本
        self.prompt_template=PromptTemplate.from_template(          #提示词模版
            self.prompt_text
        ) 
        self.model=chat_model                                       #模型
        self.chain=self.__init__chain()                             #RAG执行链


    def __init__chain(self):
        chain = self.prompt_template | print_prompt | self.model | StrOutputParser()
        return chain
    

    # 检索向量库,获取参考资料
    def retriever_docs(self,query:str) -> list[Document]:
        return self.retriever.invoke(query)
    

    def rag_summarize(self,query:str) -> str:
        # 调用[retriever_docs]获取参考资料
        context_docs = self.retriever_docs(query)

        context = ""
        counter = 0
        for doc in context_docs:
            counter += 1
            context += f"[参考资料{counter}]: 参考资料: {doc.page_content} | 参考元数据: {doc.metadata}\n"
        
        return self.chain.invoke(
            {
                'input':query,      #用户输入
                'context':context   #参考资料
            }
        )

    # --------------------------------------------------------------- #
    # 知识库入库                                                      #
    # --------------------------------------------------------------- #

    def ingest_documents(self, documents: list, metadata: dict):
        """
        将文档加入向量库
        :param documents: langchain Document 列表
        :param metadata: 每份文档共享的额外元数据
        """
        for doc in documents:
            doc.metadata.update(metadata)
        self.vector_store.vector_store.add_documents(documents)