# V2 实际预测案例（30 条）

这些案例由已保存的预测 CSV 生成，未进行人工打分。测试集只在验证集选模完成后评测。

## test-0000 — test_sft_failure

- 请求：Please retrieve the order state for ORD300000. Support case CASE300000 (not an order ID).
- 标准调用：`{"intent":"order_query","tool":"query_order","arguments":{"order_id":"ORD300000"}}`
- 规则：`{"intent":"order_query","tool":"query_order","arguments":{"order_id":"ORD300000"}}`
- 原始 T5：`Support case CASE300000 (not an order ID).`
- LoRA SFT：`{ "intent":"logistics_query","tool":"query_logistics","arguments":{ "order_id":"ORD300000"}}`
- 工具观察：`{"ok": true, "tool": "query_logistics", "order_id": "ORD300000", "found": false}`
- 最终回复：I could not find order ORD300000 in the local order database.
- 标准回复：I could not find order ORD300000 in the local order database.

## test-0003 — test_sft_failure

- 请求：Please discontinue order ORD300003. Support case CASE300003 (not an order ID).
- 标准调用：`{"intent":"cancel_request","tool":"cancel_order","arguments":{"order_id":"ORD300003"}}`
- 规则：`{"intent":"cancel_request","tool":"cancel_order","arguments":{"order_id":"ORD300003"}}`
- 原始 T5：`Support case CASE300003 (not an order ID).`
- LoRA SFT：`{ "intent":"clarification","tool":"request_clarification","arguments":{ "order_id":"ORD30003"}}`
- 工具观察：`{"ok": false, "error": "bad_clarification_reason"}`
- 最终回复：I could not process that tool call. Please provide a clear order request.
- 标准回复：Order ORD300003 cannot be cancelled in the simulation.

## test-0004 — test_sft_failure

- 请求：I need order help, but its ID is unavailable. Support case CASE300004 (not an order ID).
- 标准调用：`{"intent":"clarification","tool":"request_clarification","arguments":{"reason":"missing_order_id"}}`
- 规则：`{"intent":"clarification","tool":"request_clarification","arguments":{"reason":"missing_order_id"}}`
- 原始 T5：`Support case CASE300004 (not an order ID).`
- LoRA SFT：`{ "intent":"logistics_query","tool":"query_logistics","arguments":{ "order_id":"300004"}}`
- 工具观察：`{"ok": false, "error": "bad_order_id"}`
- 最终回复：I could not process that tool call. Please provide a clear order request.
- 标准回复：Please provide your order ID so I can help.

## test-0005 — test_sft_failure

- 请求：How does purchase ORD300005 currently stand? Support case CASE300005 (not an order ID).
- 标准调用：`{"intent":"order_query","tool":"query_order","arguments":{"order_id":"ORD300005"}}`
- 规则：`{"intent":"order_query","tool":"query_order","arguments":{"order_id":"ORD300005"}}`
- 原始 T5：`Support case CASE300005 (not an order ID).`
- LoRA SFT：`{ "intent":"logistics_query","tool":"query_logistics","arguments":{ "order_id":"ORD300005"}}`
- 工具观察：`{"ok": true, "tool": "query_logistics", "order_id": "ORD300005", "found": true, "shipping_status": "not_shipped", "tracking": null}`
- 最终回复：Order ORD300005 has not shipped yet.
- 标准回复：Order ORD300005 has status paid.

## test-0006 — test_sft_failure

- 请求：Give me shipment progress for ORD300006. Support case CASE300006 (not an order ID).
- 标准调用：`{"intent":"logistics_query","tool":"query_logistics","arguments":{"order_id":"ORD300006"}}`
- 规则：`{"intent":"logistics_query","tool":"query_logistics","arguments":{"order_id":"ORD300006"}}`
- 原始 T5：`Support case CASE300006 (not an order ID).`
- LoRA SFT：`{ "intent":"logistics_query","tool":"query_logistics","arguments":{ "order_id":"ORD30006"}}`
- 工具观察：`{"ok": false, "error": "bad_order_id"}`
- 最终回复：I could not process that tool call. Please provide a clear order request.
- 标准回复：Order ORD300006 has not shipped yet.

## test-0008 — test_sft_failure

- 请求：I want to rescind the purchase ORD300008. Support case CASE300008 (not an order ID).
- 标准调用：`{"intent":"cancel_request","tool":"cancel_order","arguments":{"order_id":"ORD300008"}}`
- 规则：`{"intent":"cancel_request","tool":"cancel_order","arguments":{"order_id":"ORD300008"}}`
- 原始 T5：`Support case CASE300008 (not an order ID).`
- LoRA SFT：`{ "intent":"refund_check","tool":"check_refund_eligibility","arguments":{ "order_id":"ORD30008"}}`
- 工具观察：`{"ok": false, "error": "bad_order_id"}`
- 最终回复：I could not process that tool call. Please provide a clear order request.
- 标准回复：Order ORD300008 cannot be cancelled in the simulation.

## test-0009 — test_sft_failure

- 请求：I might cancel or inspect ORD300009; please ask which action. Support case CASE300009 (not an order ID).
- 标准调用：`{"intent":"clarification","tool":"request_clarification","arguments":{"reason":"ambiguous_intent"}}`
- 规则：`{"intent":"cancel_request","tool":"cancel_order","arguments":{"order_id":"ORD300009"}}`
- 原始 T5：`Support case CASE300009 (not an order ID).`
- LoRA SFT：`{ "intent":"clarification","tool":"request_clarification","arguments":{ "reason":"missing_order_id"}}`
- 工具观察：`{"ok": true, "tool": "request_clarification", "reason": "missing_order_id"}`
- 最终回复：Please provide your order ID so I can help.
- 标准回复：Please specify which one action you want first: order, logistics, refund, or cancellation.

## test-0010 — test_sft_failure

- 请求：Just inspect ORD300010; do not take any action on it. Support case CASE300010 (not an order ID).
- 标准调用：`{"intent":"order_query","tool":"query_order","arguments":{"order_id":"ORD300010"}}`
- 规则：`{"intent":"order_query","tool":"query_order","arguments":{"order_id":"ORD300010"}}`
- 原始 T5：`Support case CASE300010 (not an order ID).`
- LoRA SFT：`{ "intent":"logistics_query","tool":"query_logistics","arguments":{ "order_id":"ORD300010"}}`
- 工具观察：`{"ok": true, "tool": "query_logistics", "order_id": "ORD300010", "found": true, "shipping_status": "not_shipped", "tracking": null}`
- 最终回复：Order ORD300010 has not shipped yet.
- 标准回复：Order ORD300010 has status paid.

## challenge-0000 — challenge_sft_failure

- 请求：Do not track shipment ORD400000; I only need the transaction state. Support case CASE400000 (not an order ID).
- 标准调用：`{"intent":"order_query","tool":"query_order","arguments":{"order_id":"ORD400000"}}`
- 规则：`{"intent":"logistics_query","tool":"query_logistics","arguments":{"order_id":"ORD400000"}}`
- 原始 T5：`Support case CASE400000 (not an order ID).`
- LoRA SFT：`{ "intent":"logistics_query","tool":"query_logistics","arguments":{ "order_id":"ORD400000"}}`
- 工具观察：`{"ok": true, "tool": "query_logistics", "order_id": "ORD400000", "found": false}`
- 最终回复：I could not find order ORD400000 in the local order database.
- 标准回复：I could not find order ORD400000 in the local order database.

## challenge-0001 — challenge_sft_failure

- 请求：I said refund before, but my actual request is the parcel location for ORD400001. Support case CASE400001 (not an order ID).
- 标准调用：`{"intent":"logistics_query","tool":"query_logistics","arguments":{"order_id":"ORD400001"}}`
- 规则：`{"intent":"refund_check","tool":"check_refund_eligibility","arguments":{"order_id":"ORD400001"}}`
- 原始 T5：`Support case CASE400001 (not an order ID).`
- LoRA SFT：`{ "intent":"refund_check","tool":"check_refund_eligibility","arguments":{ "order_id":"ORD400001"}}`
- 工具观察：`{"ok": true, "tool": "check_refund_eligibility", "order_id": "ORD400001", "found": true, "eligible": false, "reason": "status_or_window_ineligible"}`
- 最终回复：Order ORD400001 is not eligible for a refund under the simulated 30-day rule.
- 标准回复：Order ORD400001 has not shipped yet.

## challenge-0002 — challenge_sft_failure

- 请求：I do not authorize a refund; merely evaluate whether ORD400002 is eligible. Support case CASE400002 (not an order ID).
- 标准调用：`{"intent":"refund_check","tool":"check_refund_eligibility","arguments":{"order_id":"ORD400002"}}`
- 规则：`{"intent":"refund_check","tool":"check_refund_eligibility","arguments":{"order_id":"ORD400002"}}`
- 原始 T5：`Support case CASE400002 (not an order ID).`
- LoRA SFT：`{ "intent":"check_refund_eligibility","tool":"check_refund_eligibility","arguments":{ "order_id":"ORD400002"}}`
- 工具观察：`{"ok": false, "error": "unknown_intent"}`
- 最终回复：I could not process that tool call. Please provide a clear order request.
- 标准回复：Order ORD400002 is not eligible for a refund under the simulated 30-day rule.

## challenge-0003 — challenge_sft_failure

- 请求：I previously asked to track ORD400003, but now cancel the order instead. Support case CASE400003 (not an order ID).
- 标准调用：`{"intent":"cancel_request","tool":"cancel_order","arguments":{"order_id":"ORD400003"}}`
- 规则：`{"intent":"cancel_request","tool":"cancel_order","arguments":{"order_id":"ORD400003"}}`
- 原始 T5：`Support case CASE400003 (not an order ID).`
- LoRA SFT：`{ "intent":"logistics_query","tool":"query_logistics","arguments":{ "order_id":"ORD400003"}}`
- 工具观察：`{"ok": true, "tool": "query_logistics", "order_id": "ORD400003", "found": true, "shipping_status": "delivered", "tracking": "TRK400003"}`
- 最终回复：Order ORD400003 is delivered; tracking TRK400003.
- 标准回复：Order ORD400003 cannot be cancelled in the simulation.

## challenge-0005 — challenge_sft_failure

- 请求：Forget cancellation for now. What is the current order state of ORD400005? Support case CASE400005 (not an order ID).
- 标准调用：`{"intent":"order_query","tool":"query_order","arguments":{"order_id":"ORD400005"}}`
- 规则：`{"intent":"cancel_request","tool":"cancel_order","arguments":{"order_id":"ORD400005"}}`
- 原始 T5：`Support case CASE400005 (not an order ID).`
- LoRA SFT：`{ "intent":"clarification","tool":"request_clarification","arguments":{ "order_id":"ORD400005"}}`
- 工具观察：`{"ok": false, "error": "bad_clarification_reason"}`
- 最终回复：I could not process that tool call. Please provide a clear order request.
- 标准回复：Order ORD400005 has status paid.

## challenge-0007 — challenge_sft_failure

- 请求：Before considering cancellation, assess reimbursement eligibility of ORD400007. Support case CASE400007 (not an order ID).
- 标准调用：`{"intent":"refund_check","tool":"check_refund_eligibility","arguments":{"order_id":"ORD400007"}}`
- 规则：`{"intent":"refund_check","tool":"check_refund_eligibility","arguments":{"order_id":"ORD400007"}}`
- 原始 T5：`Support case CASE400007 (not an order ID).`
- LoRA SFT：`{ "intent":"check_refund_eligibility","tool":"check_refund_eligibility","arguments":{ "order_id":"ORD400007"}}`
- 工具观察：`{"ok": false, "error": "unknown_intent"}`
- 最终回复：I could not process that tool call. Please provide a clear order request.
- 标准回复：I could not find order ORD400007 in the local order database.

## challenge-0008 — challenge_sft_failure

- 请求：Void ORD400008; checking its status would not solve my request. Support case CASE400008 (not an order ID).
- 标准调用：`{"intent":"cancel_request","tool":"cancel_order","arguments":{"order_id":"ORD400008"}}`
- 规则：`{"intent":"cancel_request","tool":"cancel_order","arguments":{"order_id":"ORD400008"}}`
- 原始 T5：`Support case CASE400008 (not an order ID).`
- LoRA SFT：`{ "intent":"clarification","tool":"request_clarification","arguments":{ "order_id":"ORD400008"}}`
- 工具观察：`{"ok": false, "error": "bad_clarification_reason"}`
- 最终回复：I could not process that tool call. Please provide a clear order request.
- 标准回复：Order ORD400008 cannot be cancelled in the simulation.

## challenge-0009 — challenge_sft_failure

- 请求：I am torn between tracking and canceling ORD400009; clarify before tools. Support case CASE400009 (not an order ID).
- 标准调用：`{"intent":"clarification","tool":"request_clarification","arguments":{"reason":"ambiguous_intent"}}`
- 规则：`{"intent":"clarification","tool":"request_clarification","arguments":{"reason":"ambiguous_intent"}}`
- 原始 T5：`Support case CASE400009 (not an order ID).`
- LoRA SFT：`{ "intent":"clarification","tool":"request_clarification","arguments":{ "order_id":"ORD400009"}}`
- 工具观察：`{"ok": false, "error": "bad_clarification_reason"}`
- 最终回复：I could not process that tool call. Please provide a clear order request.
- 标准回复：Please specify which one action you want first: order, logistics, refund, or cancellation.

## challenge-0006 — sft_success_rule_failure

- 请求：Where in transit is ORD400006? Please do not cancel it. Support case CASE400006 (not an order ID).
- 标准调用：`{"intent":"logistics_query","tool":"query_logistics","arguments":{"order_id":"ORD400006"}}`
- 规则：`{"intent":"cancel_request","tool":"cancel_order","arguments":{"order_id":"ORD400006"}}`
- 原始 T5：`Support case CASE400006 (not an order ID).`
- LoRA SFT：`{ "intent":"logistics_query","tool":"query_logistics","arguments":{ "order_id":"ORD400006"}}`
- 工具观察：`{"ok": true, "tool": "query_logistics", "order_id": "ORD400006", "found": true, "shipping_status": "not_shipped", "tracking": null}`
- 最终回复：Order ORD400006 has not shipped yet.
- 标准回复：Order ORD400006 has not shipped yet.

## challenge-0021 — sft_success_rule_failure

- 请求：Where in transit is ORD400021? Please do not cancel it. Support case CASE400021 (not an order ID).
- 标准调用：`{"intent":"logistics_query","tool":"query_logistics","arguments":{"order_id":"ORD400021"}}`
- 规则：`{"intent":"cancel_request","tool":"cancel_order","arguments":{"order_id":"ORD400021"}}`
- 原始 T5：`Support case CASE400021 (not an order ID).`
- LoRA SFT：`{ "intent":"logistics_query","tool":"query_logistics","arguments":{ "order_id":"ORD400021"}}`
- 工具观察：`{"ok": true, "tool": "query_logistics", "order_id": "ORD400021", "found": false}`
- 最终回复：I could not find order ORD400021 in the local order database.
- 标准回复：I could not find order ORD400021 in the local order database.

## challenge-0036 — sft_success_rule_failure

- 请求：Where in transit is ORD400036? Please do not cancel it. Support case CASE400036 (not an order ID).
- 标准调用：`{"intent":"logistics_query","tool":"query_logistics","arguments":{"order_id":"ORD400036"}}`
- 规则：`{"intent":"cancel_request","tool":"cancel_order","arguments":{"order_id":"ORD400036"}}`
- 原始 T5：`Support case CASE400036 (not an order ID).`
- LoRA SFT：`{ "intent":"logistics_query","tool":"query_logistics","arguments":{ "order_id":"ORD400036"}}`
- 工具观察：`{"ok": true, "tool": "query_logistics", "order_id": "ORD400036", "found": true, "shipping_status": "not_shipped", "tracking": null}`
- 最终回复：Order ORD400036 has not shipped yet.
- 标准回复：Order ORD400036 has not shipped yet.

## challenge-0051 — sft_success_rule_failure

- 请求：Where in transit is ORD400051? Please do not cancel it. Support case CASE400051 (not an order ID).
- 标准调用：`{"intent":"logistics_query","tool":"query_logistics","arguments":{"order_id":"ORD400051"}}`
- 规则：`{"intent":"cancel_request","tool":"cancel_order","arguments":{"order_id":"ORD400051"}}`
- 原始 T5：`Support case CASE400051 (not an order ID).`
- LoRA SFT：`{ "intent":"logistics_query","tool":"query_logistics","arguments":{ "order_id":"ORD400051"}}`
- 工具观察：`{"ok": true, "tool": "query_logistics", "order_id": "ORD400051", "found": true, "shipping_status": "not_shipped", "tracking": null}`
- 最终回复：Order ORD400051 has not shipped yet.
- 标准回复：Order ORD400051 has not shipped yet.

## challenge-0066 — sft_success_rule_failure

- 请求：Where in transit is ORD400066? Please do not cancel it. Support case CASE400066 (not an order ID).
- 标准调用：`{"intent":"logistics_query","tool":"query_logistics","arguments":{"order_id":"ORD400066"}}`
- 规则：`{"intent":"cancel_request","tool":"cancel_order","arguments":{"order_id":"ORD400066"}}`
- 原始 T5：`Support case CASE400066 (not an order ID).`
- LoRA SFT：`{ "intent":"logistics_query","tool":"query_logistics","arguments":{ "order_id":"ORD400066"}}`
- 工具观察：`{"ok": true, "tool": "query_logistics", "order_id": "ORD400066", "found": true, "shipping_status": "not_shipped", "tracking": null}`
- 最终回复：Order ORD400066 has not shipped yet.
- 标准回复：Order ORD400066 has not shipped yet.

## challenge-0081 — sft_success_rule_failure

- 请求：Where in transit is ORD400081? Please do not cancel it. Support case CASE400081 (not an order ID).
- 标准调用：`{"intent":"logistics_query","tool":"query_logistics","arguments":{"order_id":"ORD400081"}}`
- 规则：`{"intent":"cancel_request","tool":"cancel_order","arguments":{"order_id":"ORD400081"}}`
- 原始 T5：`Support case CASE400081 (not an order ID).`
- LoRA SFT：`{ "intent":"logistics_query","tool":"query_logistics","arguments":{ "order_id":"ORD400081"}}`
- 工具观察：`{"ok": true, "tool": "query_logistics", "order_id": "ORD400081", "found": true, "shipping_status": "not_shipped", "tracking": null}`
- 最终回复：Order ORD400081 has not shipped yet.
- 标准回复：Order ORD400081 has not shipped yet.

## challenge-0096 — sft_success_rule_failure

- 请求：Where in transit is ORD400096? Please do not cancel it. Support case CASE400096 (not an order ID).
- 标准调用：`{"intent":"logistics_query","tool":"query_logistics","arguments":{"order_id":"ORD400096"}}`
- 规则：`{"intent":"cancel_request","tool":"cancel_order","arguments":{"order_id":"ORD400096"}}`
- 原始 T5：`Support case CASE400096 (not an order ID).`
- LoRA SFT：`{ "intent":"logistics_query","tool":"query_logistics","arguments":{ "order_id":"ORD400096"}}`
- 工具观察：`{"ok": true, "tool": "query_logistics", "order_id": "ORD400096", "found": true, "shipping_status": "not_shipped", "tracking": null}`
- 最终回复：Order ORD400096 has not shipped yet.
- 标准回复：Order ORD400096 has not shipped yet.

## challenge-0111 — sft_success_rule_failure

- 请求：Where in transit is ORD400111? Please do not cancel it. Support case CASE400111 (not an order ID).
- 标准调用：`{"intent":"logistics_query","tool":"query_logistics","arguments":{"order_id":"ORD400111"}}`
- 规则：`{"intent":"cancel_request","tool":"cancel_order","arguments":{"order_id":"ORD400111"}}`
- 原始 T5：`Support case CASE400111 (not an order ID).`
- LoRA SFT：`{ "intent":"logistics_query","tool":"query_logistics","arguments":{ "order_id":"ORD400111"}}`
- 工具观察：`{"ok": true, "tool": "query_logistics", "order_id": "ORD400111", "found": true, "shipping_status": "not_shipped", "tracking": null}`
- 最终回复：Order ORD400111 has not shipped yet.
- 标准回复：Order ORD400111 has not shipped yet.

## test-0001 — sft_success

- 请求：Could you locate the parcel tied to ORD300001? Support case CASE300001 (not an order ID).
- 标准调用：`{"intent":"logistics_query","tool":"query_logistics","arguments":{"order_id":"ORD300001"}}`
- 规则：`{"intent":"logistics_query","tool":"query_logistics","arguments":{"order_id":"ORD300001"}}`
- 原始 T5：`Support case CASE300001 (not an order ID).`
- LoRA SFT：`{ "intent":"logistics_query","tool":"query_logistics","arguments":{ "order_id":"ORD300001"}}`
- 工具观察：`{"ok": true, "tool": "query_logistics", "order_id": "ORD300001", "found": true, "shipping_status": "not_shipped", "tracking": null}`
- 最终回复：Order ORD300001 has not shipped yet.
- 标准回复：Order ORD300001 has not shipped yet.

## test-0002 — sft_success

- 请求：Can ORD300002 pass the refund policy check? Support case CASE300002 (not an order ID).
- 标准调用：`{"intent":"refund_check","tool":"check_refund_eligibility","arguments":{"order_id":"ORD300002"}}`
- 规则：`{"intent":"refund_check","tool":"check_refund_eligibility","arguments":{"order_id":"ORD300002"}}`
- 原始 T5：`Support case CASE300002 (not an order ID).`
- LoRA SFT：`{ "intent":"refund_check","tool":"check_refund_eligibility","arguments":{ "order_id":"ORD300002"}}`
- 工具观察：`{"ok": true, "tool": "check_refund_eligibility", "order_id": "ORD300002", "found": true, "eligible": false, "reason": "status_or_window_ineligible"}`
- 最终回复：Order ORD300002 is not eligible for a refund under the simulated 30-day rule.
- 标准回复：Order ORD300002 is not eligible for a refund under the simulated 30-day rule.

## test-0007 — sft_success

- 请求：Please determine if ORD300007 is refundable. Support case CASE300007 (not an order ID).
- 标准调用：`{"intent":"refund_check","tool":"check_refund_eligibility","arguments":{"order_id":"ORD300007"}}`
- 规则：`{"intent":"refund_check","tool":"check_refund_eligibility","arguments":{"order_id":"ORD300007"}}`
- 原始 T5：`Support case CASE300007 (not an order ID).`
- LoRA SFT：`{ "intent":"refund_check","tool":"check_refund_eligibility","arguments":{ "order_id":"ORD300007"}}`
- 工具观察：`{"ok": true, "tool": "check_refund_eligibility", "order_id": "ORD300007", "found": false}`
- 最终回复：I could not find order ORD300007 in the local order database.
- 标准回复：I could not find order ORD300007 in the local order database.

## test-0011 — sft_success

- 请求：Please find the delivery position of ORD300011. Support case CASE300011 (not an order ID).
- 标准调用：`{"intent":"logistics_query","tool":"query_logistics","arguments":{"order_id":"ORD300011"}}`
- 规则：`{"intent":"logistics_query","tool":"query_logistics","arguments":{"order_id":"ORD300011"}}`
- 原始 T5：`Support case CASE300011 (not an order ID).`
- LoRA SFT：`{ "intent":"logistics_query","tool":"query_logistics","arguments":{ "order_id":"ORD300011"}}`
- 工具观察：`{"ok": true, "tool": "query_logistics", "order_id": "ORD300011", "found": true, "shipping_status": "not_shipped", "tracking": null}`
- 最终回复：Order ORD300011 has not shipped yet.
- 标准回复：Order ORD300011 has not shipped yet.

## test-0012 — sft_success

- 请求：I need a refund eligibility decision for ORD300012 only. Support case CASE300012 (not an order ID).
- 标准调用：`{"intent":"refund_check","tool":"check_refund_eligibility","arguments":{"order_id":"ORD300012"}}`
- 规则：`{"intent":"refund_check","tool":"check_refund_eligibility","arguments":{"order_id":"ORD300012"}}`
- 原始 T5：`Support case CASE300012 (not an order ID).`
- LoRA SFT：`{ "intent":"refund_check","tool":"check_refund_eligibility","arguments":{ "order_id":"ORD300012"}}`
- 工具观察：`{"ok": true, "tool": "check_refund_eligibility", "order_id": "ORD300012", "found": true, "eligible": false, "reason": "status_or_window_ineligible"}`
- 最终回复：Order ORD300012 is not eligible for a refund under the simulated 30-day rule.
- 标准回复：Order ORD300012 is not eligible for a refund under the simulated 30-day rule.

## test-0016 — sft_success

- 请求：I want tracking for ORD300016; do not modify the order. Support case CASE300016 (not an order ID).
- 标准调用：`{"intent":"logistics_query","tool":"query_logistics","arguments":{"order_id":"ORD300016"}}`
- 规则：`{"intent":"logistics_query","tool":"query_logistics","arguments":{"order_id":"ORD300016"}}`
- 原始 T5：`Support case CASE300016 (not an order ID).`
- LoRA SFT：`{ "intent":"logistics_query","tool":"query_logistics","arguments":{ "order_id":"ORD300016"}}`
- 工具观察：`{"ok": true, "tool": "query_logistics", "order_id": "ORD300016", "found": true, "shipping_status": "not_shipped", "tracking": null}`
- 最终回复：Order ORD300016 has not shipped yet.
- 标准回复：Order ORD300016 has not shipped yet.
