from google.adk.models.lite_llm import LiteLlm
from google.adk.models.registry import LLMRegistry


class DeepSeekLiteLlm(LiteLlm):
    @classmethod
    def supported_models(cls):
        return ["deepseek/.*"]


LLMRegistry.register(DeepSeekLiteLlm)
