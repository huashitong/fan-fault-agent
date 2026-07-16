import json
import os
import urllib.error
import urllib.request


DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-v4-flash"


def _post_json(url, payload, api_key, timeout=60):
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def generate_deepseek_report(diagnosis, template_report):
    api_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        return {
            "report": template_report,
            "status": "skipped",
            "fallback": False,
            "error": "DEEPSEEK_API_KEY is not set.",
        }

    base_url = os.getenv("DEEPSEEK_BASE_URL", DEFAULT_BASE_URL).rstrip("/")
    model = os.getenv("DEEPSEEK_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL
    timeout = int(os.getenv("DEEPSEEK_TIMEOUT", "60"))

    prompt = {
        "diagnosis": diagnosis,
        "template_report": template_report,
        "task": "请基于诊断模型输出，生成一份中文轴承故障诊断报告。要求客观、可追溯，不要夸大模型结论；包含诊断结论、概率解释、可能原因、检查建议和复核建议。",
    }

    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": "你是工业设备故障诊断报告助手。你只根据输入的结构化诊断结果写报告，不臆造传感器数据。",
            },
            {
                "role": "user",
                "content": json.dumps(prompt, ensure_ascii=False),
            },
        ],
        "temperature": 0.2,
    }

    try:
        data = _post_json(f"{base_url}/chat/completions", payload, api_key, timeout=timeout)
        return {
            "report": data["choices"][0]["message"]["content"],
            "status": "success",
            "fallback": False,
            "error": None,
        }
    except (urllib.error.URLError, urllib.error.HTTPError, KeyError, IndexError, json.JSONDecodeError) as exc:
        return {
            "report": f"{template_report}\n\n> DeepSeek 报告生成失败，已回退模板报告。错误: {exc}\n",
            "status": "failed",
            "fallback": True,
            "error": str(exc),
        }
