# `tokenizer/` — tokenizer directory for `--tokenizer` (and the strata WebUI config)

Five files, ~4.6 MB total, taken from the production instance (`maya-ds.json` → `"tokenizer"`):

| File | Bytes | SHA-256 |
|---|---:|---|
| `vocab.json` | 2,730,577 | `2f0bf5b31f4aa191d5d0d78291927a4f28c9ceb498a5e345b97e926c4cb99c1a` |
| `merges.txt` | 1,504,833 | `547bace837acea98652eef5669c9b01cee1c73ad1d2a44d6fdce9e6a81c22147` |
| `token_type.json` | 387,840 | `0a61021438e5ce6041133495f18fc360a6587aea748b17d953f552d2119ba51e` |
| `chat_template.jinja` | 17,392 | `903df607cc3b40f00e3385cda730c66a2b542489754b9a9d9add88bc7b1a5f6f` |
| `tokenizer.json` | 80 | `5a47981b685b75154e29bfb0299584c9b3a4a28679585e86d524c34c065d037f` |

`tokenizer.json` is a small descriptor (not a Hugging Face tokenizer):

```json
{
 "pre": "deepseek3",
 "special_ids": {
  "bos": 0,
  "eos": 1,
  "pad": 1
 }
}
```

`chat_template.jinja` is the one shipped with the 1214 GGUF repository
(`ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF`); `vocab.json` / `merges.txt` /
`token_type.json` are the DeepSeek-V4.1 tokenizer tables. Use this directory
as-is (or verify the hashes) when starting Maya-Ds or the ported Strata WebUI.
