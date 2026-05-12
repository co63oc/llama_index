# 测试 ModelScopeLLM 类是否正确继承自 BaseLLM 基类
from llama_index.core.base.llms.base import BaseLLM
from llama_index.llms.modelscope import ModelScopeLLM


def test_llm_class():
    # 获取 ModelScopeLLM 类的所有基类名称
    names_of_base_classes = [b.__name__ for b in ModelScopeLLM.__mro__]
    # 验证 BaseLLM 是 ModelScopeLLM 的基类之一
    assert BaseLLM.__name__ in names_of_base_classes
