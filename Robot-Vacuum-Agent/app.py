import streamlit as st
from agent.react_agent import ReactAgent
import time


#标题
st.title("智扫通机器人智能客服")
st.divider()

# 避免重复创建ReactAgent对象
if 'agent' not in st.session_state:
    st.session_state['agent'] = ReactAgent()

# 保存历史记录
if 'message' not in st.session_state:
    st.session_state['message'] = []

for message in st.session_state['message']:
    st.chat_message(message['role']).write(message['content'])

# 用户输入提示词
prompt = st.chat_input()

if prompt:
    st.chat_message('user').write(prompt)
    st.session_state['message'].append(
        {
            'role':'user',
            'content':prompt
        }
    )

    response_messgaes = []

    with st.spinner("智能客服思考中..."):
        time.sleep(1)
        res_stream = st.session_state['agent'].execute_stream(prompt)

        def capture(generator,cache_list):

            for chunk in generator:
                cache_list.append(chunk)

                for char in chunk:
                    time.sleep(0.01)
                    yield char

        st.chat_message('assistant').write_stream(capture(res_stream,response_messgaes))
        st.session_state['message'].append(
            {
                'role':'assistant',
                'content':response_messgaes[-1]     #取最新的一条消息(最完整)
            }
        )
        st.rerun()