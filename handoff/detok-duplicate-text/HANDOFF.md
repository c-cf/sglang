# Handoff：detokenizer 在多 token step 時重複輸出文字

> 給在 GPU 機器上接手的 agent。這份文件和同目錄的檔案就是全部需要的資訊，不需要原始對話。

## 0. 你要做的事

在**真實的 sglang 伺服器（GPU）**上確認下面這個 bug，並確認修正有效：

1. 未修正版：用 `stream_interval` 2/3/4，以及推測解碼時，串流輸出會出現**重複的文字**；`stream_interval=1` 不會。
2. 套用 `fix.patch` 後：同樣的請求全部正確。
3. 依第 8 節的格式回報。**不要開 PR、不要 push 到上游**，交給使用者決定。

同目錄檔案：

| 檔案 | 用途 |
|---|---|
| `repro_client.py` | 對伺服器發請求並比對結果（有 `--self-test`） |
| `fix.patch` | 一行修正加上一個回歸測試，對 `python/sglang/srt/managers/` 和 `test/registered/unit/managers/` |
| `mock_server.py` | 不用 GPU 的假 `/generate`，內部用真的 `DetokenizeState`；只用來驗證客戶端本身 |

## 1. Bug 摘要

- **位置**：`python/sglang/srt/managers/incremental_detokenize.py`，`DetokenizeState.step()` 裡「UTF-8 還沒解完整」的分支（分析時在第 235 行）：
  ```python
  printable = find_printable_text(new_text)
  self.sent_offset = self.decoded_text_len + len(printable)   # <- 可能往回退
  return printable[pending:] if pending else printable
  ```
- **機制**：同一個尚未提交的窗口裡，若連續幾列都停在「字元只解了一半」：
  1. 第 1 列 `你` 加上半個 emoji：前一個字是中文，`find_printable_text` 回傳 `你`，送出 `你`。
  2. 第 2 列 `你😀` 加上半個 emoji：前一個字不是中文，改成「送到最後一個空白」，結果是 `""`，`sent_offset` 退回 0。
  3. 第 3 列字元解完整：`pending=0`，整段 `你😀😀` 重送，`你` 出現兩次。
- **觸發條件**：
  - 一列帶多個 token：推測解碼（一個 step 接受多個 token）或 `stream_interval > 1`（scheduler 一次送出所有未送 token，見 `output_streamer.py` 的 `output_ids_[send_token_offset:]`）。
  - 中文字後面緊接被 tokenizer 拆成 byte 的字元，再接一個同類字元：例如 🥹🫶🫡🥲🫠、膚色 emoji。Qwen3 與 DeepSeek 的 tokenizer 都會拆。
- **影響**：tokenizer manager 把每次的 delta 直接串接（`tokenizer_manager.py` 的 `state.append_text(delta_text)`），所以**最終回應文字也會重複**。
- **修正**：`sent_offset = max(sent_offset, decoded_text_len + len(printable))`，只能往前、不能往回退。

### 已在 CPU 上確認的事（commit `af723d2`，`c-cf/sglang` main，2026-12-01）

- 現有測試完全沒有涵蓋這個分支：對它做 4 個變異，4 個全部存活。
- 真實 Qwen3-0.6B 的輸出（使用者用 🥹🫶，模型跟著用）在模擬推測解碼（每 step 1–4 token）下，9 個回覆中有 6 個出錯，1800 種切法中有 333 種出錯；修正後 0。
- 回歸測試：修正前失敗（得到 `['你', '', '你😀😀']`），修正後通過；相關單元測試 118 個全過。另外 `test_soft_watchdog.py` 有 3 個錯誤，因為它需要啟動真正的 server，修正前後都一樣，與本修正無關。

### 尚未確認（這次要你做的）

- 真實 GPU 伺服器、真實推測解碼下的行為。
- `regex` 約束解碼加推測解碼能否同時使用（不行就不加 `--force-regex`）。

## 2. 規則

- **先讀 cookbook**（repo 規則 `.claude/rules/cookbook-first.md`）：
  - `docs/cookbook/autoregressive/Qwen/Qwen3.mdx`
  - `docs/cookbook/specbundle/specbundle_usage.mdx`（EAGLE3 指令出處）
  - 回報時寫出你和 cookbook 設定不同的地方，例如 `--tp`、沒有加 reasoning parser（本測試直接打 `/generate`，不需要）。
- 除了套用 `fix.patch`，不要修改其他程式碼。
- 伺服器保持預設的 `incremental_streaming_output=False`（客戶端兩種模式都支援，但預測值是用預設模式算的）。

## 3. 準備

以下所有指令都在 **repo 根目錄**執行。

```bash
git fetch origin claude/gifted-edison-vv0ty1
git checkout claude/gifted-edison-vv0ty1        # 基於 af723d2，含本目錄
pip install -e "python"                          # 依該機器的 sglang 安裝方式
python handoff/detok-duplicate-text/repro_client.py --self-test   # 應印出 self-test passed
```

如果要對上游確認：先比對 `sgl-project/sglang` 最新 `main` 的 `incremental_detokenize.py` 是否還是同一段程式碼，結果寫進回報。

## 4. 步驟 A：CPU 檢查（約 1 分鐘）

```bash
# 未修正：新測試還不存在，現有測試應全過
python test/registered/unit/managers/test_incremental_detokenize.py
```

新測試在步驟 D 套用 patch 後才會出現。若要先看到它在未修正的原始碼上失敗：

```bash
git apply --include='test/*' handoff/detok-duplicate-text/fix.patch     # 只加測試
python test/registered/unit/managers/test_incremental_detokenize.py     # 預期 TestPartialCharacterRows 失敗
git checkout test/registered/unit/managers/test_incremental_detokenize.py   # 還原，步驟 D 再整份套用
```

可選：沒有 GPU 時驗證客戶端本身：

```bash
python handoff/detok-duplicate-text/mock_server.py 38001 Qwen/Qwen3-0.6B &
python handoff/detok-duplicate-text/repro_client.py --base-url http://127.0.0.1:38001 \
  --tokenizer Qwen/Qwen3-0.6B --with-nonstream --out mock.json
# 預期 stream=True：k=1 0/24, k=2 6/24, k=3 8/24, k=4 4/24；stream=False 全 0
```

## 5. 步驟 B：GPU 重現，`stream_interval`（主要，結果可預測）

`stream_interval` 是每個請求的取樣參數，客戶端會自動換 1/2/3/4，不用重啟伺服器。

依顯卡選一個模型（同一套 Qwen3 tokenizer，預測值相同）：

```bash
# 80GB 單卡或多卡（tp 依卡數調整；cookbook 範例是 --tp 4）
python -m sglang.launch_server --model-path Qwen/Qwen3-30B-A3B-Instruct-2507 --port 30000
# 24GB 以上單卡
python -m sglang.launch_server --model-path Qwen/Qwen3-8B --port 30000
```

```bash
# B1：強制輸出完全等於目標句子，結果應與預測完全一致
python handoff/detok-duplicate-text/repro_client.py --base-url http://127.0.0.1:30000 \
  --tokenizer <上面的模型> --force-regex --with-nonstream --out B1_before.json
# B2：不強制，讓模型照抄（較接近真實情境）
python handoff/detok-duplicate-text/repro_client.py --base-url http://127.0.0.1:30000 \
  --tokenizer <上面的模型> --with-nonstream --out B2_before.json
```

**B1 預期（未修正）**，以 mock 伺服器和 CPU 模擬算出：

| | k=1 | k=2 | k=3 | k=4 | 非串流 |
|---|---|---|---|---|---|
| 不一致 / 24 | 0 | 6 | 8 | 4 | 0 |

錯誤樣式例如 `好可愛🫶🫶` 變成 `好可愛可愛🫶🫶`，`沒問題，謝謝你🥹🥹` 變成 `沒問題，謝謝你你🥹🥹`。`extra` 欄位就是多出來的文字。

B2 的數字會因模型照抄的程度而不同；看 summary 裡的 `echoed target in N/24`。

## 6. 步驟 C：GPU 重現，推測解碼

推測解碼本身就會產生多 token 的列，所以用 `stream_interval=1`。

```bash
# 主要：cookbook specbundle 的 EAGLE3 設定（--tp 依卡數）
SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1 python -m sglang.launch_server \
  --model Qwen/Qwen3-30B-A3B-Instruct-2507 \
  --speculative-algorithm EAGLE3 \
  --speculative-draft-model-path lmsys/SGLang-EAGLE3-Qwen3-30B-A3B-Instruct-2507-SpecForge-Nex \
  --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4 \
  --port 30000

python handoff/detok-duplicate-text/repro_client.py --base-url http://127.0.0.1:30000 \
  --tokenizer Qwen/Qwen3-30B-A3B-Instruct-2507 --stream-intervals 1 --out C_before.json
# 再跑一次加 --force-regex；若伺服器拒絕 regex 加推測解碼，記錄錯誤訊息即可
```

備案（顯卡較小）：`docs/docs/advanced_features/speculative_decoding.mdx` 的 MiMo-7B-RL MTP 設定（每 step 最多 2 token；CPU 模擬約 12% 切法出錯）：

```bash
python -m sglang.launch_server --model XiaomiMiMo/MiMo-7B-RL --trust-remote-code \
  --speculative-algorithm EAGLE --speculative-num-steps 1 --speculative-eagle-topk 1 \
  --speculative-num-draft-tokens 2 --mem-fraction-static 0.7 --port 30000
python handoff/detok-duplicate-text/repro_client.py --base-url http://127.0.0.1:30000 \
  --tokenizer XiaomiMiMo/MiMo-7B-RL --trust-remote-code --stream-intervals 1 \
  --max-new-tokens 256 --out C_mimo_before.json
```

- **確認推測解碼真的有生效**：summary 最後一行 `spec decoding meta seen:` 不應該是 `none`，或伺服器 log 有 accept length。
- **預期**：會有一些 `BAD`，但比例無法精確預測，取決於每個 step 接受了幾個 token。

## 7. 步驟 D：套用修正後重跑

```bash
git apply handoff/detok-duplicate-text/fix.patch
# 失敗時：git apply --ignore-whitespace ...；仍失敗就照第 1 節手動改那一行，並把 patch 裡的測試類別加進測試檔
python test/registered/unit/managers/test_incremental_detokenize.py     # 應全過，含 TestPartialCharacterRows
```

重啟伺服器（同樣參數），重跑 B1、B2、C，輸出檔改成 `*_after.json`。**預期全部是 0 不一致。**

## 8. 回報格式

1. 環境：GPU 型號與數量、commit、伺服器啟動指令，以及與 cookbook 的差異。
2. 結果表：

   | 情境 | 模型 | 修正前 不一致/總數 | 修正後 不一致/總數 |
   |---|---|---|---|
   | B1 k=1/2/3/4、非串流 | | | |
   | B2 k=1/2/3/4、非串流 | | | |
   | C（EAGLE3 / MTP） | | | |

3. 每個情境貼 2–3 個 `BAD` 例子（`target`、`server_text`、`extra`）。
4. 推測解碼確實生效的證據（spec meta 或 log）。
5. 單元測試結果（修正前後）。
6. 上游 `main` 是否仍是同一段程式碼。
7. 任何不符預期的地方，見第 9 節。

## 9. 判讀與排錯

- **`k=1` 出現不一致**：不是這個 bug（這個 bug 需要多 token 的列）。另外記錄，附上例子。
- **修正前 B1 完全沒有不一致**：
  1. 確認 SSE chunk 數量大約是 `1 + ceil((n-1)/k)`，用來確認 `stream_interval` 有被套用。
  2. 確認 `output_ids` 逐個解碼時有含 `�` 的 token，用來確認字元有被拆開。
  3. 確認伺服器沒有開 `incremental_streaming_output` 或其他改變送出方式的旗標。
- **不一致但沒有 `extra`**（不是單純多出文字）：可能是 stop 字串修剪等其他差異。貼出完整的 `server_text` 和 `decoded_output_ids`。
- **GPU 不確定性**：temperature 0 下同一請求的 token 通常相同；B1 用了 regex，可以避開模型照抄不完整的問題。
- **修正後仍有不一致**：保留 JSON，回報例子，不要自行擴大修改範圍。
