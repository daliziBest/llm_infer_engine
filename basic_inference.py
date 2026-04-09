import argparse
from transformers import AutoModelForCausalLM, AutoTokenizer
import time
import torch
from flask import Flask, jsonify, request

# ============================================================
# Section 1: Inference Engine
# ============================================================
class Engine:
    """Loads a HuggingFace model and generates text autoregressively."""   # 文档字符串

    def __init__(self, model_name: str):
        print(f"Loading model: {model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        # model_name → 加载 config.json → 读取 architectures 字段 → 实例化对应模型类
        self.model = AutoModelForCausalLM.from_pretrained(        # dtype 存入model.parameters()做转换
            model_name, dtype=torch.float32
        )
        self.model.eval() # 关闭model训练相关层

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        config = self.model.config
        print(f"  Parameters: {sum(p.numel() for p in self.model.parameters()) / 1e9:.1f}B")  # p.numel() 获取张量元素个数
        print(f"  Layers: {config.num_hidden_layers}")
        print(f"  Hidden dim: {config.hidden_size}")
        print(f"  Vocab size: {config.vocab_size}")

    def _sample(self, logits: torch.Tensor, temperature: float = 0.7) -> int:
        """Pick one token from the logits distribution."""
        if temperature <= 0:
            return logits.argmax(dim=-1).item()     # item()张量转整数
        probs = torch.softmax(logits / temperature, dim=-1)
        return torch.multinomial(probs, 1).item()   # 按probs分布抽取1个样本

    # 禁用梯度追踪
    @torch.no_grad()
    def generate(self, prompt: str, max_tokens: int = 128, temperature: float = 0.7) -> dict:
        """Run prefill + decode loop. Returns generated text and timing stats."""

        t0 = time.perf_counter()

        # Tokenize: "What is 2+2?" -> tensor([[1, 1724, 338, ...]])
        input_ids = self.tokenizer.encode(prompt, return_tensors="pt") # 返回pytorch张量，可以直接输入model
        prompt_len = input_ids.shape[1]

        # ── PREFILL ─────────────────────────────────────────────
        # Feed ALL prompt tokens at once. The model computes attention
        # over the full prompt in one efficient matrix multiply.
        # This is compute-bound: the GPU/CPU is busy doing math.
        out = self.model(input_ids=input_ids, use_cache=True)  # 使用kv_cache
        past = out.past_key_values  # 获取kv_cache

        # Sample the first output token from the last position's logits
        next_token = self._sample(out.logits[0, -1, :], temperature)  # logits.shape = (batch_size, seq_len, vocab_size)
        prefill_ms = (time.perf_counter() - t0) * 1000

        tokens = [next_token]
        t1 = time.perf_counter()

        # ── DECODE ──────────────────────────────────────────────
        # Generate tokens one at a time. Each step:
        #   1. Feed ONLY the new token (not the whole history)
        #   2. Model reads the KV cache for all prior tokens
        #   3. Model outputs logits for the next token
        #   4. Sample and repeat
        #
        # This is memory-bound: the actual compute for 1 token is tiny,
        # but reading the full KV cache from memory is expensive.
        for _ in range(max_tokens - 1):
            if next_token == self.tokenizer.eos_token_id:
                break

            out = self.model(
                input_ids=torch.tensor([[next_token]]),
                past_key_values=past,
                use_cache=True,
            )
            past = out.past_key_values
            next_token = self._sample(out.logits[0, -1, :], temperature)
            tokens.append(next_token)

        decode_ms = (time.perf_counter() - t1) * 1000

        return {
            "response": self.tokenizer.decode(tokens, skip_special_tokens=True),  # 跳过所有特殊 token
            "num_tokens": len(tokens),
            "prompt_tokens": prompt_len,
            "prefill_time_ms": round(prefill_ms, 1),  # 保留1位小数，默认只保留整数
            "decode_time_ms": round(decode_ms, 1),
            "avg_token_time_ms": round(decode_ms / max(len(tokens) - 1, 1), 1),  # 排除首字符
        }

# ============================================================
# Section 2: Demo 
# ============================================================

def run_demo(engine: Engine):
    """Quick self-contained demo showing prefill + decode."""
    prompts = [
        "What is 2+2?",
        "The capital of France is",
        "Explain gravity in one sentence:",
    ]
    print("\n" + "=" * 60)  # 分隔线
    print("DEMO: Naive LLM Inference")
    print("=" * 60)

    for prompt in prompts:
        print(f"\nPrompt: {prompt!r}") # 如果 prompt 中包含换行符、制表符等特殊字符，!r 会将它们转义显示
               result = engine.generate(prompt, max_tokens=50, temperature=0.0)
        print(f"Output: {result['response']}")
        print(f"  Prefill: {result['prefill_time_ms']:.0f}ms ({result['prompt_tokens']} tokens)")
        print(f"  Decode:  {result['decode_time_ms']:.0f}ms ({result['num_tokens']} tokens, "
              f"{result['avg_token_time_ms']:.0f}ms/tok)")


# ============================================================
# Section 3: Flask HTTP Server
# ============================================================

# 用户浏览器/客户端  ──请求──>  Flask服务器  ──调用──>  LLM引擎  ──结果──>  Flask服务器  
# ──返回──>  用户浏览器/客户端

app = Flask(__name__) # 
engine = None

# 告诉 Flask：当有人访问 /health 路径时，执行下面的函数
@app.route("/health")
def health():
    return jsonify({"status": "ok"})  # 把 Python 字典转换成 JSON 字符串


@app.route("/generate", methods=["POST"])  # 仅 POST 请求
def generate_endpoint():
    data = request.get_json()  # JSON 数据转换成 Python 字典
    if not data or "prompt" not in data:
        return jsonify({"error": "Missing 'prompt'"}), 400

    result = engine.generate(
        data["prompt"],
        max_tokens=data.get("max_tokens", 128),
        temperature=data.get("temperature", 0.7),
    )
    return jsonify(result)






def main():
    global engine # 声明

    parser = argparse.ArgumentParser(description="Naive LLM Inference Server")
    parser.add_argument("--model", default="TinyLlama/TinyLlama-1.1B-Chat-v1.0") # 可选参数
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--demo", action="store_true", help="Run demo instead of server") # 如果命令行出现--demo，就把该变量设为true
    args = parser.parse_args()

    engine = Engine(args.model)

    if args.demo:
        run_demo(engine)
    else:
        print(f"\nServer starting on http://0.0.0.0:{args.port}")
        print("Try: curl -X POST http://localhost:5000/generate "      # -X POST 使用POST方法     
              '-H "Content-Type: application/json" '
              "-d '{\"prompt\": \"Hello\", \"max_tokens\": 20}'")
        app.run(host="0.0.0.0", port=args.port)


if __name__ == "__main__":
    main()