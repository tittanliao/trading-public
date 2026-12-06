# 發布時才讀的邊界與舊入口重點

Public 只收已審查的研究包、彙總週報、儀表板與影片清單。
研究的來源、核准、完整證據與交接留在 Private；研究尚未完成，回 Private 繼續。
研究公開包格式見 `docs/RESEARCH_PUBLICATION_SPEC.md`。

- 不能帶入模型記憶、私人日誌、原始資料、帳號、憑證、未審查文件或內部路徑。
- 週報只收審查後的彙總；不收底層模型報告、來源識別碼或私人狀態。
- CFTC 原始持倉表是唯一可發布的來源截圖；先打開確認沒有帳號、使用者名稱、浮水印或個人部位。
  TradingView 與券商平台畫面不能發布。
- 沒有明確授權，不改正式策略、參數、績效或研究結論；無法證明的事標成 unknown。
- 事實依據是可重跑程式、版本化輸入、報告與 Git 歷史。

## 推送前檢查安裝（整合者在主資料夾做）

將 repo 內腳本複製到 Git hooks 位置（既有 hook 先檢閱整合）：

```sh
cp scripts/hooks/pre-push .git/hooks/pre-push
chmod +x .git/hooks/pre-push
```

本機檢查可直接跑 `scripts/hooks/pre-push`，不需要真的推送。
它只對 Git 追蹤的捷徑與密鑰檔名設阻擋，再執行 `site/run_checks.sh`。
Git 忽略、未追蹤的本機檔不會被檔名檢查擋下。
