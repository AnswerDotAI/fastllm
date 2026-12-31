# Release notes

<!-- do not remove -->

## 0.0.113

### New Features

- Share vendor credential lookup across clients and header helpers ([#173](https://github.com/AnswerDotAI/fastllm/pull/173)), thanks to [@jph00](https://github.com/jph00)


## 0.0.112

### Bug Fixes

- Keep other tool results when one AsyncChat call times out ([#172](https://github.com/AnswerDotAI/fastllm/pull/172)), thanks to [@jph00](https://github.com/jph00)


## 0.0.111

### Breaking Changes

- Open the provider stream before returning a Responses iterator and check prepared inputs ([#171](https://github.com/AnswerDotAI/fastllm/pull/171)), thanks to [@jph00](https://github.com/jph00)


## 0.0.110

### Breaking Changes

- Preserve streamed part order and price Gemini continuations per request ([#170](https://github.com/AnswerDotAI/fastllm/pull/170)), thanks to [@jph00](https://github.com/jph00)


## 0.0.109

### Bug Fixes

- Stop forcing a host tool after it has run ([#169](https://github.com/AnswerDotAI/fastllm/pull/169)), thanks to [@jph00](https://github.com/jph00)


## 0.0.108

### Bug Fixes

- Report provider streams that end without a completion ([#168](https://github.com/AnswerDotAI/fastllm/pull/168)), thanks to [@jph00](https://github.com/jph00)


## 0.0.107

### New Features

- Avoid copying accumulated responses during streaming stop checks ([#167](https://github.com/AnswerDotAI/fastllm/pull/167)), thanks to [@jph00](https://github.com/jph00)


## 0.0.106

### Breaking Changes

- Support caller-managed HTTP clients and isolate custom endpoint credentials ([#166](https://github.com/AnswerDotAI/fastllm/pull/166)), thanks to [@jph00](https://github.com/jph00)


## 0.0.105

### Bug Fixes

- Preserve multipart Anthropic system prompts and explicit cache durations ([#165](https://github.com/AnswerDotAI/fastllm/pull/165)), thanks to [@jph00](https://github.com/jph00)


## 0.0.104

### Breaking Changes

- Replace chat callbacks with direct tool handling ([#164](https://github.com/AnswerDotAI/fastllm/pull/164)), thanks to [@jph00](https://github.com/jph00)


## 0.0.103

### Bug Fixes

- Keep streamed tool calls paired with their results ([#163](https://github.com/AnswerDotAI/fastllm/pull/163)), thanks to [@jph00](https://github.com/jph00)


## 0.0.102

### Bug Fixes

- Replay fenced tool results when continuing a response ([#162](https://github.com/AnswerDotAI/fastllm/pull/162)), thanks to [@jph00](https://github.com/jph00)


## 0.0.101

### New Features

- Yield plain dicts for SSE events, drop redundant obj2dict conversions, and reuse ResponseTurn setup in `server_turn` ([#161](https://github.com/AnswerDotAI/fastllm/issues/161))


## 0.0.100

### New Features

- Run Responses host tools concurrently and count chat limits in tool rounds ([#160](https://github.com/AnswerDotAI/fastllm/pull/160)), thanks to [@jph00](https://github.com/jph00)


## 0.0.99

### New Features

- Handle Anthropic refusal stop details in deltas and map refusals to text with `content_filter` reason in responses ([#159](https://github.com/AnswerDotAI/fastllm/issues/159))


## 0.0.98

### New Features

- Link OpenAI citations in answers and limit tool results on context retries ([#158](https://github.com/AnswerDotAI/fastllm/pull/158)), thanks to [@jph00](https://github.com/jph00)


## 0.0.97

### Bug Fixes

- Preserve tool calls during streaming and replay, and limit context retries ([#157](https://github.com/AnswerDotAI/fastllm/pull/157)), thanks to [@jph00](https://github.com/jph00)


## 0.0.96

### New Features

- Infer vendor in `register_model_info`, reuse `effort_levels`, validate response input items, inline `_response_base`, use `save_iter` ([#156](https://github.com/AnswerDotAI/fastllm/issues/156))


## 0.0.95

### New Features

- Support Claude Sonnet 5.6 and Opus 5.6 ([#155](https://github.com/AnswerDotAI/fastllm/pull/155)), thanks to [@jph00](https://github.com/jph00)


## 0.0.94

### New Features

- Prepare provider options and continuation state on ResponseTurn ([#154](https://github.com/AnswerDotAI/fastllm/pull/154)), thanks to [@jph00](https://github.com/jph00)


## 0.0.93

### Bug Fixes

- Keep streamed tool calls distinct ([#153](https://github.com/AnswerDotAI/fastllm/pull/153)), thanks to [@jph00](https://github.com/jph00)


## 0.0.92

### New Features

- helium ([#152](https://github.com/AnswerDotAI/fastllm/issues/152))


## 0.0.90

### New Features

- Refactor Responses streaming and host tool handling, move UsageStats to types, and add proxy message replay ([#151](https://github.com/AnswerDotAI/fastllm/issues/151))


## 0.0.89

### New Features

- Increase Codex GPT-6 `max_input_tokens` limit from 371k to 921k ([#150](https://github.com/AnswerDotAI/fastllm/issues/150))


## 0.0.88

- astra 6.3


## 0.0.87

### New Features

- Update MiMo v2.6, Muse Ember 1.1, and Flash pricing; add MiMo thinking toggle; remove Argon and Mercury 2.5 ([#149](https://github.com/AnswerDotAI/fastllm/issues/149))

### Bug Fixes

- Guard `__file__` lookup in `model_prices_meta` and migrate to fastship ([#148](https://github.com/AnswerDotAI/fastllm/pull/148)), thanks to [@jph00](https://github.com/jph00)


## 0.0.86

### Bugs Squashed

- Fix delta index tracking for multi-part deltas and parallel tool calls ([#145](https://github.com/AnswerDotAI/fastllm/pull/145)), thanks to [@ncoop57](https://github.com/ncoop57)


## 0.0.85

- refactor

## 0.0.84

### New Features

- Add `FASTLLM_RESPONSES_URL` proxy routing, stream codex/proxy calls, and handle cache creation tokens and `output_config` reasoning ([#143](https://github.com/AnswerDotAI/fastllm/issues/143))


## 0.0.83

### Bugs Squashed

- Deduplicate tool call IDs across Gemini responses and Responses API streams, keeping raw provider messages in sync ([#142](https://github.com/AnswerDotAI/fastllm/issues/142))


## 0.0.82

### Bugs Squashed

- Remove `turn_instructions` and `turn_roles`; fold Responses instructions into system ([#141](https://github.com/AnswerDotAI/fastllm/issues/141))


## 0.0.81

### New Features

- model updates ([#140](https://github.com/AnswerDotAI/fastllm/issues/140))


## 0.0.80

### New Features

- Stop queueing frames and drain queue in AsyncResponses.serve when consumer closes ([#138](https://github.com/AnswerDotAI/fastllm/issues/138))


## 0.0.79

### New Features

- Add `turn_instructions` and `build_payload`, fold `fix_payload` into `mk_payload`, and persist system separately in ResponseState ([#137](https://github.com/AnswerDotAI/fastllm/issues/137))


## 0.0.78

### New Features

- Send OpenAI Responses system prompt as leading developer input message instead of instructions unless `previous_response_id` is set ([#136](https://github.com/AnswerDotAI/fastllm/issues/136))


## 0.0.77

### New Features

- move out argon ([#135](https://github.com/AnswerDotAI/fastllm/issues/135))


## 0.0.76

### New Features

- Add `model_aliases` and `resolve_model` to expand short model names with optional vendor prefixes ([#134](https://github.com/AnswerDotAI/fastllm/issues/134))


## 0.0.75

### New Features

- Add model name constants for Gemini, Meta Muse and Fireworks families; use them in registrations and add older GPT-6 Codex sub-models ([#133](https://github.com/AnswerDotAI/fastllm/issues/133))


## 0.0.74

### New Features

- neon ([#132](https://github.com/AnswerDotAI/fastllm/issues/132))


## 0.0.73

### New Features

- gpt 6.2 ([#131](https://github.com/AnswerDotAI/fastllm/issues/131))


## 0.0.72

### New Features

- Make `codex_info` return None plan and expiry instead of raising when the access token cannot be decoded ([#129](https://github.com/AnswerDotAI/fastllm/issues/129))


## 0.0.71

### New Features

- Validate structured output tool call args against tool signature, raising TypeError with model, tool and args on mismatch ([#128](https://github.com/AnswerDotAI/fastllm/issues/128))
- Gemini: follow CONTINUATION tokens across requests, merge parts/grounding/usage, price per hop; add gemini-4 hydrogen/carbon, fable 5.2 ([#127](https://github.com/AnswerDotAI/fastllm/issues/127))


## 0.0.70

### New Features

- Handle null cached/audio token counts in OpenAI usage details when computing cost ([#126](https://github.com/AnswerDotAI/fastllm/issues/126))


## 0.0.69

### New Features

- Accept msg2dict messages in `response_input`, return canonical messages in final response, honor store flag, split out `provider_kwargs` ([#125](https://github.com/AnswerDotAI/fastllm/issues/125))


## 0.0.68

### New Features

- Simplify model lists: gpt6s now uses gpt-6.1 sol/terra, drop gpt56s and older Claude models from `claude_models`, update Codex registrations ([#124](https://github.com/AnswerDotAI/fastllm/issues/124))


## 0.0.67

### New Features

- Add Gemini 4 thinkingLevel support, gpt-6.1-terra alias, gemini-4-argon/qwen3p8-max registrations ([#123](https://github.com/AnswerDotAI/fastllm/issues/123))


## 0.0.66

### New Features

- Add terra 6.1; Tag Msg.raw with `raw_api` so replay only reuses same-API raw, add AsyncChat.dumps, Chat tool media, reasoning items, tool text cap ([#122](https://github.com/AnswerDotAI/fastllm/issues/122))


## 0.0.65

### New Features

- Add Haiku 5.5 with forced tool use, apply long-prompt pricing tiers in OpenAI and Anthropic cost, and raise Codex GPT-6 input limits ([#118](https://github.com/AnswerDotAI/fastllm/issues/118))

### Bugs Squashed

- Default `max_tokens` to the model `max_output_tokens` when not specified, falling back to 1024 ([#117](https://github.com/AnswerDotAI/fastllm/issues/117))


## 0.0.64

### New Features

- Add vendor auth/header hooks with Codex integration, default `reasoning_effort`, `effort_kwargs` helper, and newer model defaults ([#116](https://github.com/AnswerDotAI/fastllm/issues/116))
- Add `register_sub_model` helper, latest-model aliases (sonn, opus, fable), and GPT-6 Sol/Luna/Astra plus GPT-5.6 model registrations ([#115](https://github.com/AnswerDotAI/fastllm/issues/115))


## 0.0.63

### New Features

- new deepseek pricing for fireworks ([#113](https://github.com/AnswerDotAI/fastllm/issues/113))


## 0.0.62

### New Features

- Add `prompt_cache_key` support for OpenAI Responses and Codex session-id header, threaded through acomplete, AsyncChat, and ResponseState ([#111](https://github.com/AnswerDotAI/fastllm/issues/111))


## 0.0.61

### New Features

- Replace DeepSeek v4 model registrations with 4.1, update model prices, and refine peak-hour pricing logic ([#110](https://github.com/AnswerDotAI/fastllm/issues/110))
- add mercury support ([#109](https://github.com/AnswerDotAI/fastllm/pull/109)), thanks to [@comhar](https://github.com/comhar)


## 0.0.60

### Bugs Squashed

- Fix Gemini nested schema filtering, Anthropic image URL results, cache clearing, and search count fallbacks ([#107](https://github.com/AnswerDotAI/fastllm/issues/107))


## 0.0.59

### New Features

- add astra ([#106](https://github.com/AnswerDotAI/fastllm/issues/106))


## 0.0.58

### Bugs Squashed

- Use stateless Chat Completions for Meta models ([#105](https://github.com/AnswerDotAI/fastllm/pull/105)), thanks to [@jph00](https://github.com/jph00)


## 0.0.57

### New Features

- Charge provider-run web searches per query ([#103](https://github.com/AnswerDotAI/fastllm/pull/103)), thanks to [@jph00](https://github.com/jph00)



## 0.0.55

### New Features

- Muse Spark 1.3 ([#102](https://github.com/AnswerDotAI/fastllm/issues/102))


## 0.0.54

### New Features

- Every server-run call reaches the client as one `server_tool_call` ([#101](https://github.com/AnswerDotAI/fastllm/pull/101)), thanks to [@jph00](https://github.com/jph00)


## 0.0.53

### New Features

- Merge a `finalize` result into the terminal frame's usage, and honour a server-priced `cost` ([#100](https://github.com/AnswerDotAI/fastllm/pull/100)), thanks to [@jph00](https://github.com/jph00)


## 0.0.52

### New Features

- Add `ResponseStore`, a pluggable store for continuation states ([#99](https://github.com/AnswerDotAI/fastllm/pull/99)), thanks to [@jph00](https://github.com/jph00)


## 0.0.51

### New Features

- Add `AsyncResponses.serve`, and carry search hits on Anthropic server calls ([#98](https://github.com/AnswerDotAI/fastllm/pull/98)), thanks to [@jph00](https://github.com/jph00)


## 0.0.50

### New Features

- Replay each provider's own message inside the tool loop, and drop the server-tool special cases ([#97](https://github.com/AnswerDotAI/fastllm/pull/97)), thanks to [@jph00](https://github.com/jph00)


## 0.0.49

### New Features

- Add `oauth_token` support across vendors for per-user subscription auth, and apply flat subscription pricing to Claude Code models ([#95](https://github.com/AnswerDotAI/fastllm/issues/95))


## 0.0.48

### New Features

- Rewrite Codex backend with async token refresh, device-code login and fastllm-auth CLI; thread per-call kwargs through Responses turns ([#94](https://github.com/AnswerDotAI/fastllm/issues/94))


## 0.0.47

### New Features

- Server tools, effort levels, and batched calls in the Responses facade ([#93](https://github.com/AnswerDotAI/fastllm/pull/93)), thanks to [@jph00](https://github.com/jph00)


## 0.0.46

### New Features

- Add Fable 5.1 and DeepSeek V4 Flash Vision, with official DeepSeek pricing ([#92](https://github.com/AnswerDotAI/fastllm/pull/92)), thanks to [@jph00](https://github.com/jph00)


## 0.0.45

### New Features

- Import APIError from fasttransport, and drop the fastspec dependency ([#91](https://github.com/AnswerDotAI/fastllm/pull/91)), thanks to [@jph00](https://github.com/jph00)


## 0.0.44

### New Features

- Initial responses API support ([#90](https://github.com/AnswerDotAI/fastllm/issues/90))
- Add Responses API continuation via `previous_response_id` and Completion.`response_id`; use `call_id` for tool call IDs ([#89](https://github.com/AnswerDotAI/fastllm/issues/89))


## 0.0.43

### New Features

- Add glm-5.3-flash ([#88](https://github.com/AnswerDotAI/fastllm/issues/88))


## 0.0.42

### New Features

- Add `wrap_typed`/`unwrap_typed` to preserve str subclasses over the wire ([#87](https://github.com/AnswerDotAI/fastllm/issues/87))


## 0.0.41

### New Features

- Replace httpx with httpx2 ([#85](https://github.com/AnswerDotAI/fastllm/issues/85))


## 0.0.40

### New Features

- Rename `_query` kwarg to `query_` for SSE streaming in gemini ([#84](https://github.com/AnswerDotAI/fastllm/issues/84))


## 0.0.39

### New Features

- Move `mk_msg`/`mk_msgs` and Completion to aidialog, relocate prompt caching to anthropic module, drop prefill support ([#83](https://github.com/AnswerDotAI/fastllm/issues/83))


## 0.0.38

### New Features

- Add `norm_tr_parts` to anthropic ([#82](https://github.com/AnswerDotAI/fastllm/issues/82))
- Replace generic Part/ToolCall with typed part classes (Text, Thinking, ToolUse, ToolResult, Input...) across all providers ([#81](https://github.com/AnswerDotAI/fastllm/issues/81))
- Refactor streaming to yield typed Part/Status objects with `formatted` rendering, replacing dict chunks and StreamFormatter with StreamAccum/Refresh ([#80](https://github.com/AnswerDotAI/fastllm/issues/80))


## 0.0.37

### New Features

- Migrate from toolslm.funccall to fastcore.funccall and drop toolslm dependency ([#79](https://github.com/AnswerDotAI/fastllm/issues/79))


## 0.0.36

### New Features

- Add kimi-k3 model info and pricing for moonshot ([#78](https://github.com/AnswerDotAI/fastllm/issues/78))


## 0.0.35

### New Features

- Add tiered pricing to the OpenAI Responses and Gemini cost functions, with registry fixes for codex context limits and flat-rate pricing ([#77](https://github.com/AnswerDotAI/fastllm/issues/77))

### Bugs Squashed

- Move ToolResponse to aidialog ([#73](https://github.com/AnswerDotAI/fastllm/pull/73)), thanks to [@curtis-allan](https://github.com/curtis-allan)


## 0.0.34

### New Features

- Make APIRegistry a dict subclass, removing the .apis attribute ([#76](https://github.com/AnswerDotAI/fastllm/issues/76))
- Load api plugins on demand via `fastllm.apis` entry points; index ``api_registry`` directly ([#75](https://github.com/AnswerDotAI/fastllm/issues/75))
- Move media/content conversion helpers from fastllm.chat to aidialog.`msg_parts` ([#72](https://github.com/AnswerDotAI/fastllm/issues/72))

### Bugs Squashed

- codex client caches a stale access token ([#74](https://github.com/AnswerDotAI/fastllm/issues/74))


## 0.0.33

### New Features

- Update models ([#71](https://github.com/AnswerDotAI/fastllm/issues/71))
- Approx usage for interrupted streaming requests ([#55](https://github.com/AnswerDotAI/fastllm/pull/55)), thanks to [@KeremTurgutlu](https://github.com/KeremTurgutlu)


## 0.0.32

### New Features

- Move the message model to aidialog and depend on it ([#70](https://github.com/AnswerDotAI/fastllm/pull/70)), thanks to [@jph00](https://github.com/jph00)
- Replace HTML `<details>` tool/usage envelopes with fenced JSON wire format; refactor split_tools into parse_tools/strip_tools/conv_tools and add fastcore dependency ([#69](https://github.com/AnswerDotAI/fastllm/issues/69))


## 0.0.31

### New Features

- Add vendor-prefixed model strings (e.g. codex/gpt-5.5) with `split_vendor` resolution in `mk_client`, acomplete, and AsyncChat; track `last_req_use` for per-request usage stats ([#68](https://github.com/AnswerDotAI/fastllm/issues/68))


## 0.0.30

### Bugs Squashed

- Move early-return guard in `_trunc_str` ([#66](https://github.com/AnswerDotAI/fastllm/issues/66))


## 0.0.29

### New Features

- Add gpt-5.6 (sol/terra/luna) model registrations ([#65](https://github.com/AnswerDotAI/fastllm/issues/65))


## 0.0.28

### New Features

- Add hist2fmt inverse of fmt2hist, support mx=None for no truncation ([#64](https://github.com/AnswerDotAI/fastllm/issues/64))
- Add Meta AI vendor and muse-spark-1.1 model ([#62](https://github.com/AnswerDotAI/fastllm/pull/62)), thanks to [@ncoop57](https://github.com/ncoop57)
- Switch to anthropic api for mimo ([#60](https://github.com/AnswerDotAI/fastllm/issues/60))

## 0.0.27

- limit gpt context to 250k
- register cc sonn5 pricing

## 0.0.26

Register sonn5 with (30% less context) and refresh model prices json

## 0.0.25

### New Features

- GLM 5.2 fast ([#59](https://github.com/AnswerDotAI/fastllm/issues/59))

- Deepseek peak hour pricing ([#58](https://github.com/AnswerDotAI/fastllm/issues/58))

## 0.0.24

### New Features

- Add collapsible thinking tags and stripping in StreamFormatter and fmt2hist ([#57](https://github.com/AnswerDotAI/fastllm/issues/57))

- Add model name to usage details html ([#56](https://github.com/AnswerDotAI/fastllm/pull/56)), thanks to [@jackhogan](https://github.com/jackhogan)

- Register claude code models with codex pricing


## 0.0.24

### New Features

- Add collapsible thinking tags and stripping in StreamFormatter and fmt2hist ([#57](https://github.com/AnswerDotAI/fastllm/issues/57))

- Add model name to usage details html ([#56](https://github.com/AnswerDotAI/fastllm/pull/56)), thanks to [@jackhogan](https://github.com/jackhogan)

- Register claude code models with codex pricing


## 0.0.23

- Add claude code backend, see https://github.com/AnswerDotAI/fastllm-claude-code


## 0.0.22

### New Features

- Add qwen3p7-plus and glm-5p2 Fireworks model registrations ([#54](https://github.com/AnswerDotAI/fastllm/issues/54))


## 0.0.20

### New Features

- Add `PrettyString` as another `FullResponse` marker ([#53](https://github.com/AnswerDotAI/fastllm/issues/53))


## 0.0.19

### New Features

- Set default non-thinking `temp=None`, add `kimi-k2.7-code` ([#52](https://github.com/AnswerDotAI/fastllm/issues/52))

### Bugs Squashed

- Filter top level gemini tool schema fields such as `$refs`, `$defs`... ([#51](https://github.com/AnswerDotAI/fastllm/issues/51))


## 0.0.18

### New Features

- Add `mimo-v2.5-pro-ultraspeed` ([#50](https://github.com/AnswerDotAI/fastllm/issues/50))


## 0.0.17

### New Features

- Add claude-fable-5 model and stream stop-reason warnings ([#49](https://github.com/AnswerDotAI/fastllm/issues/49))
- fastspec `dict2obj -> obj2dict` handling ([#43](https://github.com/AnswerDotAI/fastllm/pull/43)), thanks to [@KeremTurgutlu](https://github.com/KeremTurgutlu)

### Bugs Squashed

- FullResponse/Safe tool results are truncated ([#47](https://github.com/AnswerDotAI/fastllm/issues/47))


## 0.0.16

### New Features

- fastspec `dict2obj -> obj2dict` handling ([#43](https://github.com/AnswerDotAI/fastllm/pull/43)), thanks to [@KeremTurgutlu](https://github.com/KeremTurgutlu)


## 0.0.15

### New Features

- Resize images returned from tool call (Anthropic) ([#41](https://github.com/AnswerDotAI/fastllm/issues/41))

### Bugs Squashed

- Anthropic `messages: text content blocks must be non-empty` ([#44](https://github.com/AnswerDotAI/fastllm/issues/44))
- Invalid 'input[95].`call_id`': string too long. Expected a string with maximum length 64, but got a string with length 116 instead. ([#45](https://github.com/AnswerDotAI/fastllm/issues/45))
- Fireworks generates `tool_call`.ids that result in Anthropic API calls failing ([#42](https://github.com/AnswerDotAI/fastllm/issues/42))
- Claude server `tool_result` yield bug ([#40](https://github.com/AnswerDotAI/fastllm/issues/40))
- fix truncation ([#39](https://github.com/AnswerDotAI/fastllm/pull/39)), thanks to [@RensDimmendaal](https://github.com/RensDimmendaal)


## 0.0.14

### New Features

- Anthropic `messages: text content blocks must be non-empty` ([#44](https://github.com/AnswerDotAI/fastllm/issues/44))
- Resize images returned from tool call (Anthropic) ([#41](https://github.com/AnswerDotAI/fastllm/issues/41))

### Bugs Squashed

- Invalid 'input[95].`call_id`': string too long. Expected a string with maximum length 64, but got a string with length 116 instead. ([#45](https://github.com/AnswerDotAI/fastllm/issues/45))
- Fireworks generates `tool_call`.ids that result in Anthropic API calls failing ([#42](https://github.com/AnswerDotAI/fastllm/issues/42))
- Claude server `tool_result` yield bug ([#40](https://github.com/AnswerDotAI/fastllm/issues/40))
- fix truncation ([#39](https://github.com/AnswerDotAI/fastllm/pull/39)), thanks to [@RensDimmendaal](https://github.com/RensDimmendaal)


## 0.0.12

### New Features

- Add `CODEX_AUTH_PATH` ([#38](https://github.com/AnswerDotAI/fastllm/issues/38))


## 0.0.11

### New Features

- rename tools to be as safepyrun/safecmd expects ([#36](https://github.com/AnswerDotAI/fastllm/pull/36)), thanks to [@RensDimmendaal](https://github.com/RensDimmendaal)
- Add Mimo vendor, Opus 4-8, `modern_llm` preset, and fix Anthropic cache cost fallback ([#35](https://github.com/AnswerDotAI/fastllm/issues/35))

### Bugs Squashed

- Wrong roles in `mk_msgs` when `fmt2hist` ends with `tool` ([#37](https://github.com/AnswerDotAI/fastllm/issues/37))
- Update 'gpt-5.3-codex-spark' meta to support tools ([#34](https://github.com/AnswerDotAI/fastllm/issues/34))
- Model name changes from the server response invalidates model meta patches ([#33](https://github.com/AnswerDotAI/fastllm/issues/33))


## 0.0.10

### New Features

- `MediaUrl` for direct url handling without byte reading ([#31](https://github.com/AnswerDotAI/fastllm/issues/31))
- Add timeout to `mk_client` ([#26](https://github.com/AnswerDotAI/fastllm/issues/26))
- Add retry logic with exponential backoff to acomplete ([#25](https://github.com/AnswerDotAI/fastllm/pull/25)), thanks to [@ncoop57](https://github.com/ncoop57)
- Yield tool calls JIT ([#19](https://github.com/AnswerDotAI/fastllm/issues/19))

### Bugs Squashed

- force enable `web_search` for codex models ([#22](https://github.com/AnswerDotAI/fastllm/pull/22)), thanks to [@jackhogan](https://github.com/jackhogan)


## 0.0.9

### New Features

- Add `approx_pricing` helper and fix Fireworks Kimi k2p6 model registration with pricing ([#21](https://github.com/AnswerDotAI/fastllm/issues/21))
- Refactor model info into registry; add `get_model_pricing`; add new gemini models ([#20](https://github.com/AnswerDotAI/fastllm/issues/20))

### Bugs Squashed

- Fix `accounts/fireworks/models/kimi-k2p5` registration ([#23](https://github.com/AnswerDotAI/fastllm/issues/23))
- force enable `web_search` for codex models ([#22](https://github.com/AnswerDotAI/fastllm/pull/22)), thanks to [@jackhogan](https://github.com/jackhogan)


## 0.0.8

### New Features

- Add `finalize_usage` to fix anthropic reasoning token tracking; Add debug `brief` mode ([#18](https://github.com/AnswerDotAI/fastllm/issues/18))

- make old web search tool `web_search_20250305` the default ([#16](https://github.com/AnswerDotAI/fastllm/issues/16))

- fastllm chat debug mode ([#15](https://github.com/AnswerDotAI/fastllm/issues/15))
  - <img width="1244" height="823" alt="Image" src="https://github.com/user-attachments/assets/4a13d627-d069-4fdf-9807-03162e559141" />

- Track reasoning tokens in Anthropic usage; handle token details in mk_msgs; fix _trunc_param escaping; add codex auth module ([#13](https://github.com/AnswerDotAI/fastllm/issues/13))

### Bugs Squashed

- `𝍁...𝍁` `print()` rstrip, summary truncation, non-ascii fix ([#17](https://github.com/AnswerDotAI/fastllm/issues/17))

- `claude-opus-4-7` thinking bug ([#14](https://github.com/AnswerDotAI/fastllm/issues/14))


## 0.0.7

### New Features

- AsyncChat callback system ([#11](https://github.com/AnswerDotAI/fastllm/issues/11))

### Bugs Squashed

- markdown='1' ([#12](https://github.com/AnswerDotAI/fastllm/issues/12))

- `stop` status getting reset in streaming loop ([#10](https://github.com/AnswerDotAI/fastllm/issues/10))
  - Fix is to only check the stop condition if it's not met yet, e.g. 

```py
if not stop: stop = stop_and_trim(part_accum, d, stop_callables)
```


## 0.0.6


### Bugs Squashed

- `model` param in `mk_client` should be optional ([#9](https://github.com/AnswerDotAI/fastllm/issues/9))


## 0.0.5


### Bugs Squashed

- `get_model_info` `strict` param ([#8](https://github.com/AnswerDotAI/fastllm/issues/8))
  - If a model can't be resolved in `get_model_info` you can pass `strict=False` to get placeholder price values to avoid errors with `AsyncChat`. For example, we use `strict=True` in solveit and `strict=False` in shell sage where users can pass their custom models with custom base urls.

- Unresolved model fixes ([#7](https://github.com/AnswerDotAI/fastllm/issues/7))
  - When a model and it's info can't be resolved:

- Default to `openai_chat` api if not provided
- Default max tokens to 32k
- Set pricing to codex values


## 0.0.4

### Bugs Squashed

- Code fence tool fixes ([#6](https://github.com/AnswerDotAI/fastllm/issues/6))
  - `_split_msg_on_fences` fix which now correctly handles mixed msg content, e.g. thinking + text, tool use + text etc..
  - `_fence_re` new line start check
