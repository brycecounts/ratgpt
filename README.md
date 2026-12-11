# ratGPT

A pointless theoretical project inspired by the soldier crab ball gate [1] and losing my kingdom to plague on CK3.

<img width="269" height="377" alt="crabphoto" src="https://github.com/user-attachments/assets/8677ed4c-61d4-4613-bad6-b7fa29e86d05" />


Instead of crabs, I use rats, hence: ratGPT. Simulated rat collisions implement bitwise AND gates. Weighted collision outcomes are accumulated into signed, quantized matrix products used by the attention and linear layers of a tiny autoregressive transformer, including approximate backward passes. Other operations use PyTorch. The animation replays selected operands from the actual computation.

Lesser pieces vibecoded.

```sh
pip install -r requirements.txt
python -m ratgpt
```

Choose the default corpus or upload a UTF-8 .txt or .md file, train, then enter a prompt. The toy tokenizer retains up to 256 corpus tokens. Matrix-wide quantization can couple later and earlier tokens during training despite the causal mask.

[Colab notebook](notebooks/ratgpt.ipynb)

## References

[1] Gunji, Y.-P., Nishiyama, Y., & Adamatzky, A. (2011). Robust Soldier Crab Ball Gate. *Complex Systems*, 20(2), 93–104. https://doi.org/10.25088/ComplexSystems.20.2.93
