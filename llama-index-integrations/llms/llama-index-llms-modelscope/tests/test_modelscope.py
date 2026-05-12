"""
ModelScope LLM 集成的详细测试模块

这个测试模块覆盖了以下内容：
1. 工具函数的测试：消息格式转换、响应解析等
2. 模型功能测试：使用 mock 对象模拟 ModelScope pipeline
3. 环境变量支持测试：验证 DASHSCOPE_API_KEY 环境变量的处理
"""

import os
from unittest.mock import MagicMock, patch
from typing import Sequence

import pytest
from llama_index.core.base.llms.types import (
    ChatMessage,
    ChatResponse,
    CompletionResponse,
    MessageRole,
)

# 导入 ModelScope 集成的模块
from llama_index.llms.modelscope import ModelScopeLLM
from llama_index.llms.modelscope.utils import (
    chat_message_to_modelscope_messages,
    modelscope_message_to_chat_response,
    text_to_completion_response,
)


# ==========================================
# 工具函数测试
# ==========================================

def test_chat_message_to_modelscope_messages():
    """测试将 LlamaIndex ChatMessage 转换为 ModelScope 消息格式"""
    # 创建测试消息列表
    chat_messages = [
        ChatMessage(role=MessageRole.SYSTEM, content="You are a helpful assistant."),
        ChatMessage(role=MessageRole.USER, content="Hello, who are you?"),
        ChatMessage(role=MessageRole.ASSISTANT, content="I am an AI assistant."),
    ]

    # 调用转换函数
    result = chat_message_to_modelscope_messages(chat_messages)

    # 验证返回格式
    assert isinstance(result, dict)
    assert "messages" in result
    assert len(result["messages"]) == 3

    # 验证每条消息的格式
    assert result["messages"][0]["role"] == "system"
    assert result["messages"][0]["content"] == "You are a helpful assistant."

    assert result["messages"][1]["role"] == "user"
    assert result["messages"][1]["content"] == "Hello, who are you?"

    assert result["messages"][2]["role"] == "assistant"
    assert result["messages"][2]["content"] == "I am an AI assistant."


def test_chat_message_to_modelscope_messages_empty():
    """测试转换空消息列表"""
    result = chat_message_to_modelscope_messages([])
    assert result == {"messages": []}


def test_text_to_completion_response():
    """测试将 ModelScope 文本输出转换为 CompletionResponse"""
    # 模拟 ModelScope 的输出格式
    modelscope_output = {
        "text": "Hello! I'm an AI assistant developed by ModelScope.",
        "other_metadata": {"some_key": "some_value"}
    }

    # 调用转换函数
    response = text_to_completion_response(modelscope_output)

    # 验证返回类型和内容
    assert isinstance(response, CompletionResponse)
    assert response.text == "Hello! I'm an AI assistant developed by ModelScope."
    assert response.raw == modelscope_output


def test_modelscope_message_to_chat_response():
    """测试将 ModelScope 消息输出转换为 ChatResponse"""
    # 模拟 ModelScope 的消息输出格式
    modelscope_output = {
        "message": {
            "role": "assistant",
            "content": "I can help you with various tasks."
        },
        "usage": {"total_tokens": 50}
    }

    # 调用转换函数
    response = modelscope_message_to_chat_response(modelscope_output)

    # 验证返回类型和内容
    assert isinstance(response, ChatResponse)
    assert response.message.role == "assistant"
    assert response.message.content == "I can help you with various tasks."
    assert response.raw == modelscope_output


# ==========================================
# 环境变量测试 - DASHSCOPE_API_KEY
# ==========================================

class FakeApiKeyManager:
    """
    测试工具类：用于在测试期间管理 API 密钥环境变量
    临时设置一个假的 API 密钥，并在测试后恢复原始状态
    """

    def __init__(self):
        self.original_api_key = None

    def __enter__(self) -> None:
        # 保存原始 API 密钥
        self.original_api_key = os.environ.get("DASHSCOPE_API_KEY", "")

        # 设置用于测试的假 API 密钥
        os.environ["DASHSCOPE_API_KEY"] = "fake_key_for_testing"

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        # 恢复原始 API 密钥
        if self.original_api_key:
            os.environ["DASHSCOPE_API_KEY"] = self.original_api_key
        else:
            os.environ.pop("DASHSCOPE_API_KEY", None)


def test_dashscope_api_key_environment_variable():
    """测试 DASHSCOPE_API_KEY 环境变量的存在性"""
    with FakeApiKeyManager():
        # 验证环境变量已设置
        assert os.environ.get("DASHSCOPE_API_KEY") == "fake_key_for_testing"


def test_dashscope_api_key_not_set():
    """测试当 DASHSCOPE_API_KEY 环境变量未设置时的行为"""
    # 保存并临时删除环境变量
    original_key = os.environ.get("DASHSCOPE_API_KEY", "")
    if original_key:
        del os.environ["DASHSCOPE_API_KEY"]

    try:
        # 验证环境变量不存在
        assert os.environ.get("DASHSCOPE_API_KEY") is None
    finally:
        # 恢复原始环境变量
        if original_key:
            os.environ["DASHSCOPE_API_KEY"] = original_key


# ==========================================
# ModelScopeLLM 模型功能测试
# ==========================================

def mock_pipeline_builder(*args, **kwargs):
    """模拟 ModelScope pipeline 构建函数"""
    # 创建一个 mock pipeline 对象
    mock_pipeline = MagicMock()

    # 设置 complete 方法的返回值
    mock_pipeline.return_value = {"text": "This is a test response from ModelScope."}

    return mock_pipeline


def mock_pipeline_with_chat(*args, **kwargs):
    """模拟支持聊天功能的 ModelScope pipeline"""
    mock_pipeline = MagicMock()

    # 设置 chat 方法的返回值
    mock_pipeline.return_value = {
        "message": {
            "role": "assistant",
            "content": "Hello! I'm here to help you with anything."
        }
    }

    return mock_pipeline


@patch("llama_index.llms.modelscope.base.pipeline_builder", side_effect=mock_pipeline_builder)
def test_modelscope_llm_initialization(mock_pipeline):
    """测试 ModelScopeLLM 的初始化"""
    # 使用 mock pipeline 初始化模型
    llm = ModelScopeLLM(
        model_name="test-model",
        model_revision="master",
        task_name="chat"
    )

    # 验证 pipeline 构建函数被调用
    mock_pipeline.assert_called_once()

    # 验证模型属性
    assert llm.model_name == "test-model"
    assert llm.model_revision == "master"
    assert llm.task_name == "chat"


@patch("llama_index.llms.modelscope.base.pipeline_builder", side_effect=mock_pipeline_builder)
def test_modelscope_llm_class_name(mock_pipeline):
    """测试 ModelScopeLLM 的类名方法"""
    llm = ModelScopeLLM(model_name="test-model")
    assert llm.class_name() == "ModelScope_LLM"


@patch("llama_index.llms.modelscope.base.pipeline_builder", side_effect=mock_pipeline_builder)
def test_modelscope_llm_metadata(mock_pipeline):
    """测试 ModelScopeLLM 的元数据属性"""
    llm = ModelScopeLLM(
        model_name="test-model",
        context_window=8192,
        max_new_tokens=2048
    )

    metadata = llm.metadata

    # 验证元数据内容
    assert metadata.context_window == 8192
    assert metadata.num_output == 2048
    assert metadata.model_name == "test-model"
    assert metadata.is_chat_model is False


@patch("llama_index.llms.modelscope.base.pipeline_builder", side_effect=mock_pipeline_builder)
def test_modelscope_llm_complete(mock_pipeline):
    """测试 ModelScopeLLM 的 complete 方法"""
    llm = ModelScopeLLM(model_name="test-model")

    # 调用 complete 方法
    response = llm.complete("Hello, how are you?")

    # 验证响应
    assert isinstance(response, CompletionResponse)
    assert response.text == "This is a test response from ModelScope."
    assert response.raw == {"text": "This is a test response from ModelScope."}


@patch("llama_index.llms.modelscope.base.pipeline_builder", side_effect=mock_pipeline_builder)
def test_modelscope_llm_stream_complete(mock_pipeline):
    """测试 ModelScopeLLM 的 stream_complete 方法"""
    llm = ModelScopeLLM(model_name="test-model")

    # 调用 stream_complete 方法（返回一个生成器）
    response_gen = llm.stream_complete("Hello, how are you?")

    # 验证生成器的输出
    responses = list(response_gen)
    assert len(responses) == 1
    assert isinstance(responses[0], CompletionResponse)
    assert responses[0].text == "This is a test response from ModelScope."


@patch("llama_index.llms.modelscope.base.pipeline_builder", side_effect=mock_pipeline_with_chat)
def test_modelscope_llm_chat(mock_pipeline):
    """测试 ModelScopeLLM 的 chat 方法"""
    llm = ModelScopeLLM(model_name="test-model")

    # 准备聊天消息
    messages = [
        ChatMessage(role=MessageRole.USER, content="Hello, who are you?")
    ]

    # 调用 chat 方法
    response = llm.chat(messages)

    # 验证响应
    assert isinstance(response, ChatResponse)
    assert response.message.role == "assistant"
    assert response.message.content == "Hello! I'm here to help you with anything."


@patch("llama_index.llms.modelscope.base.pipeline_builder", side_effect=mock_pipeline_with_chat)
def test_modelscope_llm_stream_chat(mock_pipeline):
    """测试 ModelScopeLLM 的 stream_chat 方法"""
    llm = ModelScopeLLM(model_name="test-model")

    # 准备聊天消息
    messages = [
        ChatMessage(role=MessageRole.USER, content="Hello, who are you?")
    ]

    # 调用 stream_chat 方法（返回一个生成器）
    response_gen = llm.stream_chat(messages)

    # 验证生成器的输出
    responses = list(response_gen)
    assert len(responses) == 1
    assert isinstance(responses[0], ChatResponse)
    assert responses[0].message.role == "assistant"
    assert responses[0].message.content == "Hello! I'm here to help you with anything."


@patch("llama_index.llms.modelscope.base.pipeline_builder", side_effect=mock_pipeline_builder)
def test_modelscope_llm_custom_pipeline(mock_pipeline):
    """测试使用自定义 pipeline 初始化 ModelScopeLLM"""
    # 创建自定义 mock pipeline
    custom_pipeline = MagicMock()
    custom_pipeline.return_value = {"text": "Custom pipeline response"}

    # 使用自定义 pipeline 初始化
    llm = ModelScopeLLM(model=custom_pipeline)

    # 验证 pipeline 构建函数没有被调用（因为我们提供了自定义 pipeline）
    mock_pipeline.assert_not_called()

    # 验证使用自定义 pipeline
    response = llm.complete("Test prompt")
    assert response.text == "Custom pipeline response"


@patch("llama_index.llms.modelscope.base.pipeline_builder", side_effect=mock_pipeline_builder)
def test_modelscope_llm_with_dashscope_api_key(mock_pipeline):
    """
    测试在设置 DASHSCOPE_API_KEY 环境变量时初始化 ModelScopeLLM

    注意：虽然 ModelScope 本地模型通常不需要 API key，但这个测试确保
    环境变量的存在不会影响模型的初始化，并且为未来可能的 API 集成做准备。
    """
    with FakeApiKeyManager():
        # 验证环境变量已设置
        assert os.environ.get("DASHSCOPE_API_KEY") == "fake_key_for_testing"

        # 初始化模型
        llm = ModelScopeLLM(model_name="test-model")

        # 验证模型正常初始化
        assert llm is not None
        assert llm.model_name == "test-model"
