#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
llm_providers.py — 多厂商LLM与Embedding API统一接口
=====================================================

支持的LLM厂商（均通过云端API访问，无需本地部署）:
    - DeepSeek     (OpenAI兼容格式)
    - Kimi/Moonshot (OpenAI兼容格式)
    - Qwen/通义千问  (OpenAI兼容格式)
    - Doubao/豆包    (OpenAI兼容格式)
    - OpenAI        (原生格式)
    - Claude        (Anthropic原生格式，需单独适配)
    - 硅基流动 SiliconFlow (OpenAI兼容格式)
    - 智谱 Zhipu/GLM  (OpenAI兼容格式)

支持的Embedding厂商（用于文本向量化）:
    - 本地 sentence-transformers（默认，轻量级，无需API）
    - 硅基流动 SiliconFlow Embedding API
    - 智谱 Zhipu Embedding API
    - OpenAI Embedding API
    
依赖:
    pip install requests
    # 如使用本地embedding:
    pip install sentence-transformers
    # 如使用Claude:
    pip install anthropic
"""
import copy
import os
import json
import time
import requests
from pathlib import Path
from typing import Optional


# ============================================================
# 厂商注册表
# ============================================================

# 每个厂商的基础配置：base_url、默认模型、API格式
PROVIDER_REGISTRY = {
    # ---------- LLM 厂商 ----------
    "deepseek": {
        "base_url": "https://api.deepseek.com/v1",
        "default_model": "deepseek-chat",
        "api_format": "openai_compatible",
        "env_key": "DEEPSEEK_API_KEY",
        "note": "DeepSeek（深度求索）"
    },
    "kimi": {
        "base_url": "https://api.moonshot.cn/v1",
        "default_model": "moonshot-v1-8k",
        "api_format": "openai_compatible",
        "env_key": "MOONSHOT_API_KEY",
        "note": "Kimi / Moonshot（月之暗面）"
    },
    "qwen": {
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "default_model": "qwen-plus",
        "api_format": "openai_compatible",
        "env_key": "DASHSCOPE_API_KEY",
        "note": "通义千问 Qwen（阿里云百炼）"
    },
    "doubao": {
        "base_url": "https://ark.cn-beijing.volces.com/api/v3",
        "default_model": "",  # 豆包需要用户提供endpoint ID作为model
        "api_format": "openai_compatible",
        "env_key": "ARK_API_KEY",
        "note": "豆包 Doubao（火山引擎方舟），model字段填写您的推理接入点ID"
    },
    "openai": {
        "base_url": "https://api.openai.com/v1",
        "default_model": "gpt-4o-mini",
        "api_format": "openai_compatible",
        "env_key": "OPENAI_API_KEY",
        "note": "OpenAI"
    },
    "claude": {
        "base_url": "https://api.anthropic.com",
        "default_model": "claude-sonnet-4-20250514",
        "api_format": "anthropic",
        "env_key": "ANTHROPIC_API_KEY",
        "note": "Claude（Anthropic），API格式与其他厂商不同"
    },
    "siliconflow": {
        "base_url": "https://api.siliconflow.cn/v1",
        "default_model": "deepseek-ai/DeepSeek-V3",
        "api_format": "openai_compatible",
        "env_key": "SILICONFLOW_API_KEY",
        "note": "硅基流动 SiliconFlow（聚合多种开源模型）"
    },
    "zhipu": {
        "base_url": "https://open.bigmodel.cn/api/paas/v4",
        "default_model": "glm-4-flash",
        "api_format": "openai_compatible",
        "env_key": "ZHIPU_API_KEY",
        "note": "智谱 Zhipu / ChatGLM"
    },

    # ---------- Embedding 厂商 ----------
    "local_embedding": {
        "base_url": "",
        "default_model": "paraphrase-multilingual-MiniLM-L12-v2",
        "api_format": "local",
        "env_key": "",
        "note": "本地 sentence-transformers（无需API密钥，约470MB模型文件，CPU可运行）"
    },
    "siliconflow_embedding": {
        "base_url": "https://api.siliconflow.cn/v1",
        "default_model": "BAAI/bge-m3",
        "api_format": "openai_compatible_embedding",
        "env_key": "SILICONFLOW_API_KEY",
        "note": "硅基流动 Embedding（BGE-M3，支持中英文，每次调用约0.001元）"
    },
    "zhipu_embedding": {
        "base_url": "https://open.bigmodel.cn/api/paas/v4",
        "default_model": "embedding-3",
        "api_format": "openai_compatible_embedding",
        "env_key": "ZHIPU_API_KEY",
        "note": "智谱 Embedding（支持中英文）"
    },
    "openai_embedding": {
        "base_url": "https://api.openai.com/v1",
        "default_model": "text-embedding-3-small",
        "api_format": "openai_compatible_embedding",
        "env_key": "OPENAI_API_KEY",
        "note": "OpenAI Embedding"
    },
}


# ============================================================
# 配置文件管理
# ============================================================

DEFAULT_CONFIG_PATH = os.path.join(Path.home(), ".evidence_kb", "config.json")

DEFAULT_CONFIG = {
    "_说明": "学术证据知识库系统配置文件。修改后立即生效，无需重启。",

    "llm": {
        "_说明": "LLM用于证据语义解释（可选功能）。provider填写厂商名，如deepseek、kimi等。",
        "provider": "deepseek",
        "model": "",
        "api_key": "",
        "temperature": 0.3,
        "max_tokens": 2000
    },

    "embedding": {
        "_说明_方案A": "本地embedding（推荐）：provider设为local_embedding，无需API密钥，轻薄本可运行。",
        "_说明_方案B": "云端embedding：provider设为siliconflow_embedding等，需要API密钥，无需下载模型。",
        "provider": "local_embedding",
        "model": "",
        "api_key": ""
    },

    "extraction": {
        "_说明": "证据-引文对提取相关开关。修改后立即生效。",
        "enable_llm_fallback": False,
        "repair_workers": 3,
        "low_confidence_threshold": 0.75,
        "low_confidence_rules": {
            "_说明": "每条规则的权重（0.0-1.0）。加权总分达到 low_confidence_threshold 即判为低置信度。旧版布尔值 True/False 仍兼容。",
            "min_sentence_length": 20,
            "check_leading_punctuation": 0.8,
            "check_non_sentence_start": 0.3,
            "check_unbalanced_brackets": 0.8,
            "check_abbreviation_tail": 0.9,
            "check_trailing_separator": 0.9
        }
    },

    "api_keys": {
        "_说明": "在此统一管理各厂商的API密钥。也可以通过环境变量设置（见各厂商的env_key）。",
        "deepseek": "",
        "kimi": "",
        "qwen": "",
        "doubao": "",
        "openai": "",
        "claude": "",
        "siliconflow": "",
        "zhipu": ""
    }
}


def _deep_merge_defaults(user_config: dict, default_config: dict) -> dict:
    """将默认配置递归补齐到用户配置中，保留用户已有值。"""
    merged = copy.deepcopy(default_config)
    for key, value in (user_config or {}).items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge_defaults(value, merged[key])
        else:
            merged[key] = value
    return merged


def load_config(config_path: str = DEFAULT_CONFIG_PATH) -> dict:
    """加载配置文件。如果不存在则返回默认配置；若字段缺失则自动补齐。"""
    if os.path.exists(config_path):
        with open(config_path, 'r', encoding='utf-8') as f:
            user_config = json.load(f)
        return _deep_merge_defaults(user_config, DEFAULT_CONFIG)
    return copy.deepcopy(DEFAULT_CONFIG)


def save_config(config: dict, config_path: str = DEFAULT_CONFIG_PATH):
    """保存配置文件"""
    os.makedirs(os.path.dirname(config_path), exist_ok=True)
    with open(config_path, 'w', encoding='utf-8') as f:
        json.dump(config, f, ensure_ascii=False, indent=2)


def get_api_key(config: dict, provider: str) -> str:
    """
    获取指定厂商的API密钥。
    优先级：config.json中的对应字段 > api_keys统一管理区 > 环境变量
    """
    provider_info = PROVIDER_REGISTRY.get(provider, {})
    
    # 1. 检查使用场景中的直接配置
    for section in ["llm", "embedding"]:
        if config.get(section, {}).get("provider") == provider:
            key = config[section].get("api_key", "")
            if key:
                return key
    
    # 2. 检查api_keys统一管理区
    # 处理embedding厂商共享主厂商密钥的情况（如siliconflow_embedding用siliconflow的key）
    base_provider = provider.replace("_embedding", "")
    key = config.get("api_keys", {}).get(base_provider, "")
    if key:
        return key
    
    # 3. 检查环境变量
    env_key = provider_info.get("env_key", "")
    if env_key:
        key = os.environ.get(env_key, "")
        if key:
            return key
    
    return ""


# ============================================================
# 统一LLM调用接口
# ============================================================

class LLMClient:
    """
    统一的LLM调用客户端。
    根据provider自动选择OpenAI兼容格式或Anthropic格式。
    """
    
    def __init__(self, config: dict):
        self.config = config
        llm_conf = config.get("llm", {})
        self.provider = llm_conf.get("provider", "deepseek")
        self.temperature = llm_conf.get("temperature", 0.3)
        self.max_tokens = llm_conf.get("max_tokens", 2000)
        
        provider_info = PROVIDER_REGISTRY.get(self.provider, {})
        self.base_url = provider_info.get("base_url", "")
        self.model = llm_conf.get("model") or provider_info.get("default_model", "")
        self.api_format = provider_info.get("api_format", "openai_compatible")
        self.api_key = get_api_key(config, self.provider)
    
    def is_configured(self) -> bool:
        """检查LLM是否已正确配置"""
        return bool(self.api_key and self.model)
    
    def chat(self, prompt: str, system_prompt: str = "", request_timeout: int = 120) -> str:
        """
        发送聊天请求，返回模型回复文本。
        
        参数:
            prompt: 用户消息
            system_prompt: 系统提示（可选）
            request_timeout: 单次请求读超时时间（秒）
        
        返回:
            模型回复的文本内容
        """
        if not self.is_configured():
            raise ValueError(
                f"LLM未配置。请在配置文件中设置 {self.provider} 的API密钥和模型。\n"
                f"配置文件路径: {DEFAULT_CONFIG_PATH}"
            )
        
        if self.api_format == "anthropic":
            return self._call_anthropic(prompt, system_prompt, request_timeout)
        else:
            return self._call_openai_compatible(prompt, system_prompt, request_timeout)


    def _call_openai_compatible(self, prompt: str, system_prompt: str, request_timeout: int = 120) -> str:
        """调用OpenAI兼容格式的API（适用于绝大多数国内厂商）"""
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}"
        }
        
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens
        }
        
        url = f"{self.base_url.rstrip('/')}/chat/completions"
        
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=(20, request_timeout))
            resp.raise_for_status()
            data = resp.json()
            return data["choices"][0]["message"]["content"]
        except Exception as e:
            if isinstance(e, RuntimeError):
                raise
            raise RuntimeError(f"[{self.provider}] API调用异常: {e}") from e
    
    def _call_anthropic(self, prompt: str, system_prompt: str, request_timeout: int = 120) -> str:
        """调用Anthropic Claude API"""
        headers = {
            "Content-Type": "application/json",
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01"
        }
        
        payload = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "messages": [{"role": "user", "content": prompt}]
        }
        if system_prompt:
            payload["system"] = system_prompt
        
        url = f"{self.base_url.rstrip('/')}/v1/messages"
        
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=(20, request_timeout))
            resp.raise_for_status()
            data = resp.json()
            # Anthropic的响应格式：content是一个列表
            return "".join(
                block["text"] for block in data["content"]
                if block["type"] == "text"
            )
        except Exception as e:
            if isinstance(e, RuntimeError):
                raise
            raise RuntimeError(f"[claude] API调用异常: {e}") from e


# ============================================================
# 统一Embedding接口
# ============================================================

class EmbeddingClient:
    """
    统一的文本嵌入客户端。
    支持本地 sentence-transformers 和 云端 API 两种模式。
    """
    
    def __init__(self, config: dict):
        self.config = config
        emb_conf = config.get("embedding", {})
        self.provider = emb_conf.get("provider", "local_embedding")
        
        provider_info = PROVIDER_REGISTRY.get(self.provider, {})
        self.base_url = provider_info.get("base_url", "")
        self.model = emb_conf.get("model") or provider_info.get("default_model", "")
        self.api_format = provider_info.get("api_format", "local")
        self.api_key = get_api_key(config, self.provider)
        
        self._local_model = None  # 延迟加载
    
    def get_chromadb_embedding_function(self):
        """
        返回ChromaDB可以直接使用的embedding_function对象。
        
        ChromaDB要求embedding_function实现 __call__(self, input) 方法，
        接受文本列表，返回嵌入向量列表。
        """
        if self.api_format == "local":
            return self._get_local_embedding_fn()
        else:
            return CloudEmbeddingFunction(
                base_url=self.base_url,
                model=self.model,
                api_key=self.api_key
            )
    
    def _get_local_embedding_fn(self):
        """获取本地sentence-transformers的ChromaDB嵌入函数"""
        try:
            from chromadb.utils import embedding_functions
            return embedding_functions.SentenceTransformerEmbeddingFunction(
                model_name=self.model
            )
        except ImportError:
            print("[错误] 本地embedding模式需要安装 sentence-transformers:")
            print("       pip install sentence-transformers")
            print("       或者在配置文件中切换为云端embedding厂商。")
            raise


class CloudEmbeddingFunction:
    """
    云端Embedding API的ChromaDB适配器。
    
    实现ChromaDB要求的 __call__ 接口，内部通过HTTP调用云端API。
    """
    
    def __init__(self, base_url: str, model: str, api_key: str):
        self.base_url = base_url
        self.model = model
        self.api_key = api_key
    
    def __call__(self, input: list[str]) -> list[list[float]]:
        """
        将文本列表转为嵌入向量列表。

        大多数云端embedding API兼容OpenAI的 /embeddings 接口格式。
        """
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}"
        }
        
        # 分批处理（API通常有单次请求文本数量限制）
        BATCH_SIZE = 20
        all_embeddings = []
        
        for i in range(0, len(input), BATCH_SIZE):
            batch = input[i:i + BATCH_SIZE]
            payload = {
                "model": self.model,
                "input": batch,
                "encoding_format": "float"
            }
            
            url = f"{self.base_url.rstrip('/')}/embeddings"
            
            try:
                resp = requests.post(url, headers=headers, json=payload, timeout=30)
                resp.raise_for_status()
                data = resp.json()
                
                # 按index排序确保顺序一致
                sorted_data = sorted(data["data"], key=lambda x: x["index"])
                batch_embeddings = [item["embedding"] for item in sorted_data]
                all_embeddings.extend(batch_embeddings)
                
            except Exception as e:
                raise RuntimeError(
                    f"云端Embedding API调用失败: {e}\n"
                    f"URL: {url}\n"
                    f"请检查API密钥和网络连接。"
                ) from e
            
            # 速率控制
            if i + BATCH_SIZE < len(input):
                time.sleep(0.1)
        
        return all_embeddings


# ============================================================
# 便捷函数
# ============================================================

def list_providers():
    """打印所有支持的厂商信息"""
    print("支持的LLM厂商:")
    print("-" * 60)
    for name, info in PROVIDER_REGISTRY.items():
        if "embedding" not in name and name != "local_embedding":
            print(f"  {name:20s}  {info['note']}")
            print(f"  {'':20s}  默认模型: {info['default_model']}")
            print(f"  {'':20s}  环境变量: {info['env_key']}")
            print()
    
    print("\n支持的Embedding厂商:")
    print("-" * 60)
    for name, info in PROVIDER_REGISTRY.items():
        if "embedding" in name or name == "local_embedding":
            print(f"  {name:25s}  {info['note']}")
            print(f"  {'':25s}  默认模型: {info['default_model']}")
            print()


def create_default_config(config_path: str = DEFAULT_CONFIG_PATH):
    """创建默认配置文件"""
    if os.path.exists(config_path):
        print(f"[警告] 配置文件已存在: {config_path}")
        print("       如需重置，请手动删除后重新运行。")
        return
    
    save_config(copy.deepcopy(DEFAULT_CONFIG), config_path)
    print(f"[信息] 已创建默认配置文件: {config_path}")
    print("       请编辑此文件，填入您的API密钥。")
