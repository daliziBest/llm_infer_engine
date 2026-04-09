# Running the Code

Demo mode (no server, just runs three prompts):
```
python 01_naive_inference.py --demo
```

Server mode:
```
python 01_naive_inference.py --port 5000

# In another terminal:
curl -X POST http://localhost:5000/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Hello", "max_tokens": 20, "temperature": 0.0}'
```

Expected output:
```
Loading model: TinyLlama/TinyLlama-1.1B-Chat-v1.0
  Parameters: 1.1B
  Layers: 22
  Hidden dim: 2048
  Vocab size: 32000

DEMO: Naive LLM Inference
Prompt: 'The capital of France is'
Output: Paris.
  Prefill: 110ms (6 tokens)
  Decode:  11818ms (50 tokens, 241ms/tok)
```

# benchmarks
