"""
向量存储类
"""

import sys
import os
sys.path.insert(0, '/home/zike678/wsl_project/RAG与AI Agent/Agent项目')
from langchain_chroma import Chroma
from utils.config_handler import chroma_conf
from model.factory import embed_model
from langchain_text_splitters import RecursiveCharacterTextSplitter
from utils.file_handler import txt_loader,pdf_loader,listdir_with_allowed_type,get_file_md5_hex
from utils.path_tool import get_abs_path
from utils.logger_handler import logger
from langchain_core.documents import Document


class VectorStoreService:
    def __init__(self):
        # 向量数据库对象
        self.vector_store = Chroma(
            collection_name=chroma_conf['collection_name'],
            embedding_function=embed_model,
            persist_directory=chroma_conf['persist_directory']
        )

        # 文本分割器对象
        self.spliter = RecursiveCharacterTextSplitter(
            chunk_size=chroma_conf['chunk_size'],
            chunk_overlap=chroma_conf['chunk_overlap'],         #相邻文本段间的重叠字符数,可以最大限度保证语义完整性
            separators=chroma_conf['separators']
        )

    # 检索器对象
    def get_retriever(self):
        return self.vector_store.as_retriever(
            search_kwargs={
                'k':chroma_conf['k']
            }
        )
    
    def load_document(self):
        """
        从数据文件夹内读取数据文件,转为向量存入向量库
        过程中要计算文件的md5去重
        :return: None
        """
        
        # 检查md5是否已经存在于md5.txt
        def check_md5_hex(md5_for_check:str):
            if not os.path.exists(get_abs_path(chroma_conf['md5_hex_store'])):
                open(get_abs_path(chroma_conf['md5_hex_store']),'w',encoding='utf-8').close()
                return False            #文件不存在
            
            with open(chroma_conf['md5_hex_store'],'r',encoding='utf-8') as f:
                for line in f.readlines():
                    line = line.strip()
                    if line == md5_for_check:
                        return True         #md5处理过
                return False                #该md5没被处理过
            

        # 将未被存储的md5存储到md5.txt中
        def save_md5(md5_for_check:str):
            with open(chroma_conf['md5_hex_store'],'a',encoding='utf-8') as f:
                f.write(md5_for_check + "\n")


        # 获取可处理文件(.txt或.pdf)的内容
        def get_file_documents(read_path:str):
            if read_path.endswith('txt'):
                return txt_loader(read_path)
            if read_path.endswith('pdf'):
                return pdf_loader(read_path)
        
            return []
        
        # 获取文件夹中的可处理文件的绝对路径的字符串列表
        allowed_files_path:list[str] = listdir_with_allowed_type(
            get_abs_path(chroma_conf['data_path']),
            tuple(chroma_conf['allowed_knowledge_file_type'])
        )

        for path in allowed_files_path:
            # 遍历文件夹中的可处理文件并生成相对应的md5值
            md5_hex = get_file_md5_hex(path)


            if check_md5_hex(md5_hex):
                logger.info(f"[加载知识库]{path}内容已存在知识库,跳过")
                continue


            # 将文件存入知识库
            try:
                # 获取可处理文件中的内容
                documents:list[Document] = get_file_documents(path)

                # 是否为空
                if not documents:
                    logger.warning(f"[加载知识库]{path}内没有有效文本内容,跳过")
                    continue

                # 使用文本分割器分割文本
                split_document:list[Document] = self.spliter.split_documents(documents)

                if not split_document:
                    logger.warning(f"[加载知识库]{path}分片后没有有效文本内容,跳过")
                    continue

                # 将内容存入向量库中
                self.vector_store.add_documents(split_document)

                # 记录已处理好的文件的md5,避免重复加载
                save_md5(md5_hex)

                logger.info(f"[加载知识库]{path}内容加载成功")

            except Exception as e:
                # exc_info为True会记录详细的报错堆栈,为False仅记录报错信息本身
                logger.error(f"[加载知识库]{path}加载失败,{str(e)}",exc_info=True)
                continue