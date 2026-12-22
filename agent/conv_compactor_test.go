package agent

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"iter"
	"reflect"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/Autumn-27/artex/llmrec"
	"github.com/Autumn-27/artex/sidequestion"
	"github.com/Autumn-27/norma/agentcore"
	"github.com/Autumn-27/norma/compaction"
	"github.com/Autumn-27/norma/harness"
	"github.com/Autumn-27/norma/llm"
)

// convTestProvider is a scriptable provider that records every request plus the
// explicit llmrec call-kind attached to its context.
type convRecordedCall struct {
	req      llm.CompletionRequest
	callKind string
}

type convTestProvider struct {
	mu      sync.Mutex
	calls   []convRecordedCall
	respond func(callIndex int, ctx context.Context, req llm.CompletionRequest) (llm.Message, error)
}

func (p *convTestProvider) record(ctx context.Context, req llm.CompletionRequest) (int, llm.Message, error) {
	p.mu.Lock()
	idx := len(p.calls)
	p.calls = append(p.calls, convRecordedCall{req: req, callKind: llmrec.CallKindFrom(ctx)})
	fn := p.respond
	p.mu.Unlock()
	if fn == nil {
		return idx, llm.Message{Role: llm.RoleAssistant, Content: []llm.ContentBlock{llm.TextBlock("ok")}}, nil
	}
	msg, err := fn(idx, ctx, req)
	return idx, msg, err
}

func convYieldMessage(yield func(llm.StreamEvent, error) bool, msg llm.Message) bool {
	if !yield(llm.StreamEvent{Type: llm.SEMessageStart}, nil) {
		return false
	}
	stop := "end_turn"
	for _, b := range msg.Content {
		switch b.Type {
		case llm.BlockText:
			if b.Text != "" && !yield(llm.StreamEvent{Type: llm.SETextDelta, Text: b.Text}, nil) {
				return false
			}
		case llm.BlockThinking:
			if b.Thinking != "" && !yield(llm.StreamEvent{Type: llm.SEThinkingDelta, Text: b.Thinking}, nil) {
				return false
			}
		case llm.BlockToolUse:
			stop = "tool_use"
			if !yield(llm.StreamEvent{Type: llm.SEToolUseStart, ToolID: b.ID, ToolName: b.Name}, nil) {
				return false
			}
			if !yield(llm.StreamEvent{Type: llm.SEToolInputJSON, Text: string(b.Input)}, nil) {
				return false
			}
		}
	}
	if !yield(llm.StreamEvent{Type: llm.SEMessageDelta, StopReason: stop}, nil) {
		return false
	}
	yield(llm.StreamEvent{Type: llm.SEMessageStop}, nil)
	return true
}

func (p *convTestProvider) Stream(ctx context.Context, req llm.CompletionRequest) iter.Seq2[llm.StreamEvent, error] {
	_, msg, err := p.record(ctx, req)
	return func(yield func(llm.StreamEvent, error) bool) {
		if err != nil {
			yield(llm.StreamEvent{}, err)
			return
		}
		convYieldMessage(yield, msg)
	}
}

func (p *convTestProvider) Complete(ctx context.Context, req llm.CompletionRequest) (llm.Message, string, llm.Usage, error) {
	_, msg, err := p.record(ctx, req)
	if err != nil {
		return llm.Message{}, "", llm.Usage{}, err
	}
	stop := "end_turn"
	if messageHasToolUse(msg) {
		stop = "tool_use"
	}
	return msg, stop, llm.Usage{}, nil
}

func (p *convTestProvider) recorded() []convRecordedCall {
	p.mu.Lock()
	defer p.mu.Unlock()
	out := make([]convRecordedCall, len(p.calls))
	copy(out, p.calls)
	return out
}

type convStubCompactor struct{}

func (convStubCompactor) Pre(_ context.Context, msgs []llm.Message, _ int) []llm.Message {
	return msgs
}
func (convStubCompactor) Reactive(_ context.Context, msgs []llm.Message) ([]llm.Message, bool) {
	return msgs, false
}
func (convStubCompactor) IsOverflow(error) bool { return false }

func convPlainConversation(n int) []llm.Message {
	msgs := make([]llm.Message, 0, n)
	for i := 0; i < n; i++ {
		if i%2 == 0 {
			msgs = append(msgs, llm.UserText(fmt.Sprintf("user %d", i)))
		} else {
			msgs = append(msgs, llm.Message{
				Role:    llm.RoleAssistant,
				Content: []llm.ContentBlock{llm.TextBlock(fmt.Sprintf("assistant %d", i))},
			})
		}
	}
	return msgs
}

func convAppendBashExchange(msgs []llm.Message, id string, resultChars int) []llm.Message {
	msgs = append(msgs, llm.Message{
		Role: llm.RoleAssistant,
		Content: []llm.ContentBlock{{
			Type:  llm.BlockToolUse,
			ID:    id,
			Name:  "Bash",
			Input: json.RawMessage(`{"command":"echo test"}`),
		}},
	})
	msgs = append(msgs, llm.Message{
		Role: llm.RoleUser,
		Content: []llm.ContentBlock{
			llm.ToolResultText(id, strings.Repeat("x", resultChars), false),
		},
	})
	return msgs
}

func convClearedResults(msgs []llm.Message) int {
	n := 0
	for _, m := range msgs {
		for _, b := range m.Content {
			if b.Type == llm.BlockToolResult && len(b.Content) == 1 &&
				b.Content[0].Type == llm.BlockText &&
				b.Content[0].Text == "[Old tool result content cleared]" {
				n++
			}
		}
	}
	return n
}

func convResultTextFor(msgs []llm.Message, toolUseID string) (string, bool) {
	for _, m := range msgs {
		for _, b := range m.Content {
			if b.Type != llm.BlockToolResult || b.ToolUseID != toolUseID {
				continue
			}
			if len(b.Content) == 0 {
				return "", true
			}
			return b.Content[0].Text, true
		}
	}
	return "", false
}

func TestConvCompactMicroCompactionHysteresis(t *testing.T) {
	summaryCalls := 0
	cfg := compaction.Config{ContextWindow: 300000, MaxOutputTokens: 8000}
	applyCompactionDefaults(&cfg)
	summarizer := func(context.Context, []llm.Message) (string, error) {
		summaryCalls++
		return "Summary:\nunexpected", nil
	}
	inner := compaction.New(cfg, summarizer)
	c := newCacheAwareCompactor(cfg, inner)

	msgs := []llm.Message{llm.UserText("launch")}
	for i := 0; i < 6; i++ {
		msgs = convAppendBashExchange(msgs, fmt.Sprintf("call_%d", i), 110000)
	}
	micro := c.microThreshold()
	auto := c.autoThreshold()
	step := c.hysteresisStep()
	tok1 := micro + 1000
	if tok1 >= auto || c.predictiveOver(tok1) {
		t.Fatalf("test setup: tok1=%d must be in the micro-only band (auto=%d)", tok1, auto)
	}

	// 1. Crossing microThreshold clears the one oldest compactable result.
	out := c.Pre(context.Background(), msgs, tok1)
	if got := convClearedResults(out); got != 1 {
		t.Fatalf("after crossing microThreshold cleared results = %d, want 1", got)
	}
	if txt, _ := convResultTextFor(out, "call_0"); txt != "[Old tool result content cleared]" {
		t.Fatalf("call_0 result = %q, want cleared marker", txt)
	}
	if txt, _ := convResultTextFor(out, "call_1"); txt == "[Old tool result content cleared]" {
		t.Fatalf("call_1 was cleared too early")
	}
	afterTok := compaction.EstimateTokens(llm.MessagesForAPI(out)) * 4 / 3
	wantNext := max(micro+1, afterTok+step)
	if c.nextMicroTok != wantNext {
		t.Fatalf("nextMicroTok = %d, want %d (afterTok=%d step=%d)", c.nextMicroTok, wantNext, afterTok, step)
	}
	if c.nextMicroTok <= micro+1000 {
		t.Fatalf("test setup: nextMicroTok=%d must be meaningfully above microThreshold=%d", c.nextMicroTok, micro)
	}

	// 2. Subsequent turns below nextMicroTok preserve the exact slice (cache).
	tok2 := micro + (c.nextMicroTok-micro)/2
	if tok2 <= micro || tok2 >= c.nextMicroTok || tok2 >= auto || c.predictiveOver(tok2) {
		t.Fatalf("test setup: tok2=%d not in hysteresis skip band (micro=%d next=%d)", tok2, micro, c.nextMicroTok)
	}
	out2 := c.Pre(context.Background(), out, tok2)
	if len(out2) == 0 || &out2[0] != &out[0] {
		t.Fatalf("hysteresis skip did not return the exact input slice")
	}
	if got := convClearedResults(out2); got != 1 {
		t.Fatalf("skip turn changed cleared results = %d, want 1", got)
	}
	if txt, _ := convResultTextFor(out2, "call_1"); txt == "[Old tool result content cleared]" {
		t.Fatalf("skip turn unexpectedly cleared call_1")
	}

	// 3. Once tok >= nextMicroTok, micro-compaction fires again and clears the
	// next oldest result (a new compactable exchange was added).
	msgs3 := convAppendBashExchange(append([]llm.Message(nil), out2...), "call_6", 30000)
	target := c.nextMicroTok
	if target >= auto || c.predictiveOver(target) {
		t.Fatalf("test setup: nextMicroTok=%d leaves micro-only band (auto=%d)", target, auto)
	}
	out3 := c.Pre(context.Background(), msgs3, target)
	if got := convClearedResults(out3); got != 2 {
		t.Fatalf("after firing at nextMicroTok cleared results = %d, want 2", got)
	}
	if txt, _ := convResultTextFor(out3, "call_1"); txt != "[Old tool result content cleared]" {
		t.Fatalf("call_1 result = %q, want cleared marker after second firing", txt)
	}
	if summaryCalls != 0 {
		t.Fatalf("summarizer called %d times in micro-only band, want 0", summaryCalls)
	}
}

func TestConvCompactAutoCompactAlwaysWinsAtThresholdAndPredictive(t *testing.T) {
	for _, tc := range []struct {
		name string
		tok  func(c *cacheAwareCompactor) int
	}{
		{
			name: "at_auto_threshold",
			tok:  func(c *cacheAwareCompactor) int { return c.autoThreshold() },
		},
		{
			name: "predictive_over",
			tok:  func(c *cacheAwareCompactor) int { return c.effectiveWindow() - c.maxTurnGrowth() + 1 },
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			summaryCalls := 0
			cfg := compaction.Config{ContextWindow: 100000, MaxOutputTokens: 8000}
			applyCompactionDefaults(&cfg)
			inner := compaction.New(cfg, func(context.Context, []llm.Message) (string, error) {
				summaryCalls++
				return "Summary:\nAUTO", nil
			})
			c := newCacheAwareCompactor(cfg, inner)
			// A huge hysteresis window would skip micro-compaction; auto compaction
			// must still run at the threshold / when predictiveOver.
			c.nextMicroTok = 1 << 30
			msgs := convPlainConversation(12)
			tok := tc.tok(c)
			if tok <= c.microThreshold() {
				t.Fatalf("test setup: tok=%d not above microThreshold=%d", tok, c.microThreshold())
			}
			out := c.Pre(context.Background(), msgs, tok)
			if got := countBoundaries(out); got != 1 {
				t.Fatalf("boundaries = %d, want 1 (AutoCompact did not run)", got)
			}
			if summaryCalls != 1 {
				t.Fatalf("summarizer calls = %d, want 1", summaryCalls)
			}
			if c.nextMicroTok != 0 {
				t.Fatalf("nextMicroTok = %d, want reset to 0 after new boundary", c.nextMicroTok)
			}
		})
	}
}

func TestCacheAwareCompactionForkedSummaryReusesLivePrefix(t *testing.T) {
	t.Setenv(CacheAwareCompactionEnv, "")
	prov := &convTestProvider{
		respond: func(_ int, ctx context.Context, _ llm.CompletionRequest) (llm.Message, error) {
			if llmrec.CallKindFrom(ctx) == "summary" {
				return llm.Message{
					Role:    llm.RoleAssistant,
					Content: []llm.ContentBlock{llm.TextBlock("<analysis>scratch</analysis><summary>cache digest</summary>")},
				}, nil
			}
			return llm.Message{
				Role:    llm.RoleAssistant,
				Content: []llm.ContentBlock{llm.TextBlock("live")},
			}, nil
		},
	}
	opts := &agentcore.Options{
		Provider:   prov,
		Compaction: &compaction.Config{ContextWindow: 100000},
		MaxTokens:  12000,
	}
	origCompaction := opts.Compaction
	installCacheAwareCompactor(opts)
	if opts.Compaction != nil {
		t.Fatalf("Compaction was not cleared after installing cache-aware compactor")
	}
	if opts.Compactor == nil {
		t.Fatal("Compactor was not installed")
	}
	c, ok := opts.Compactor.(*cacheAwareCompactor)
	if !ok {
		t.Fatalf("Compactor = %T, want *cacheAwareCompactor", opts.Compactor)
	}
	if c.cfg.MaxOutputTokens != 12000 {
		t.Fatalf("aligned MaxOutputTokens = %d, want 12000", c.cfg.MaxOutputTokens)
	}
	if origCompaction.MaxOutputTokens != 0 {
		t.Fatalf("caller's Compaction config was mutated: MaxOutputTokens=%d", origCompaction.MaxOutputTokens)
	}
	snapProv, ok := opts.Provider.(*prefixSnapshotProvider)
	if !ok {
		t.Fatalf("Provider = %T, want *prefixSnapshotProvider", opts.Provider)
	}

	reminder := llm.UserText("<system-reminder>\n# currentDate\nToday's date is 2026-12-21.\nINTENT\n</system-reminder>")
	liveTools := []llm.ToolSchema{{
		Name:        "Bash",
		Description: "Run shell command",
		InputSchema: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"command": map[string]any{"type": "string"},
			},
		},
	}}
	temp := 0.25
	liveReq := llm.CompletionRequest{
		System:          []string{"STATIC SYS", "DYNAMIC SYS"},
		DynamicBoundary: 1,
		Tools:           liveTools,
		Thinking:        "enabled",
		Temperature:     &temp,
		Messages:        []llm.Message{reminder, llm.UserText("launch")},
	}
	for range snapProv.Stream(context.Background(), liveReq) {
	}

	msgs := convPlainConversation(12)
	out := c.Pre(context.Background(), msgs, c.autoThreshold())
	if got := countBoundaries(out); got != 1 {
		t.Fatalf("boundaries after auto-compact = %d, want 1", got)
	}
	foundDigest := false
	for _, m := range out {
		if m.Role == llm.RoleUser && strings.Contains(m.Text(), "Summary:\ncache digest") {
			foundDigest = true
		}
	}
	if !foundDigest {
		t.Fatal("compacted output missing formatted cache digest summary")
	}

	calls := prov.recorded()
	if len(calls) != 2 {
		t.Fatalf("provider calls = %d, want 2 (live + forked summary)", len(calls))
	}
	if calls[0].callKind != "" {
		t.Fatalf("live call kind = %q, want empty", calls[0].callKind)
	}
	fork := calls[1]
	if fork.callKind != "summary" {
		t.Fatalf("fork call kind = %q, want summary", fork.callKind)
	}
	if !reflect.DeepEqual(fork.req.System, liveReq.System) {
		t.Fatalf("fork System = %#v, want %#v", fork.req.System, liveReq.System)
	}
	if fork.req.DynamicBoundary != liveReq.DynamicBoundary {
		t.Fatalf("fork DynamicBoundary = %d, want %d", fork.req.DynamicBoundary, liveReq.DynamicBoundary)
	}
	if !reflect.DeepEqual(fork.req.Tools, liveReq.Tools) {
		t.Fatalf("fork Tools differ from live tools")
	}
	if fork.req.MaxTokens != 12000 {
		t.Fatalf("fork MaxTokens = %d, want 12000", fork.req.MaxTokens)
	}
	if fork.req.Thinking != "enabled" {
		t.Fatalf("fork Thinking = %q, want enabled", fork.req.Thinking)
	}
	if fork.req.Temperature == nil || *fork.req.Temperature != 0.25 {
		t.Fatalf("fork Temperature = %v, want 0.25", fork.req.Temperature)
	}
	if len(fork.req.Messages) != len(msgs)-c.cfg.KeepRecent+2 {
		t.Fatalf("fork messages = %d, want %d (reminder + summarized head + prompt)",
			len(fork.req.Messages), len(msgs)-c.cfg.KeepRecent+2)
	}
	if !reflect.DeepEqual(fork.req.Messages[0], reminder) {
		t.Fatalf("fork messages[0] = %#v, want captured system-reminder", fork.req.Messages[0])
	}
	for i := 1; i < len(fork.req.Messages)-1; i++ {
		if !reflect.DeepEqual(fork.req.Messages[i], msgs[i-1]) {
			t.Fatalf("fork head message %d differs from live conversation", i)
		}
	}
	reminderCount := 0
	for _, m := range fork.req.Messages {
		if strings.HasPrefix(m.Text(), "<system-reminder>") {
			reminderCount++
		}
	}
	if reminderCount != 1 {
		t.Fatalf("fork reminder count = %d, want 1", reminderCount)
	}
	prompt := fork.req.Messages[len(fork.req.Messages)-1].Text()
	for _, want := range []string{"Do NOT call any tools", "<analysis>", "<summary>", "summarizing the conversation for continuation"} {
		if !strings.Contains(prompt, want) {
			t.Errorf("fork summary prompt missing %q", want)
		}
	}
}

func TestCacheAwareSummaryRequestPairsToolsAndDedupesReminder(t *testing.T) {
	prov := &convTestProvider{
		respond: func(_ int, _ context.Context, _ llm.CompletionRequest) (llm.Message, error) {
			return llm.Message{
				Role:    llm.RoleAssistant,
				Content: []llm.ContentBlock{llm.TextBlock("<summary>paired</summary>")},
			}, nil
		},
	}
	reminder := llm.UserText("<system-reminder>\n# currentDate\nToday's date is 2026-12-21.\n</system-reminder>")
	snap := prefixSnapshot{
		Valid:           true,
		System:          []string{"SYS"},
		DynamicBoundary: 1,
		Tools:           []llm.ToolSchema{{Name: "Bash", Description: "run"}},
		Reminder:        &reminder,
	}
	msgs := []llm.Message{
		reminder,
		llm.UserText("hello"),
		{Role: llm.RoleAssistant, Content: []llm.ContentBlock{{
			Type: llm.BlockToolUse, ID: "dangling-use", Name: "Bash", Input: json.RawMessage(`{}`),
		}}},
		{Role: llm.RoleUser, Content: []llm.ContentBlock{
			llm.ToolResultText("orphan-result", "orphan", false),
		}},
	}
	got, stopReason, toolUse, err := runCacheSafeSummary(context.Background(), prov, snap, msgs, 8000, false)
	if err != nil || toolUse || isRejectedSummaryStopReason(stopReason) {
		t.Fatalf("runCacheSafeSummary = (%q, stopReason=%q, toolUse=%v, err=%v)", got, stopReason, toolUse, err)
	}
	if got != "<summary>paired</summary>" {
		t.Fatalf("raw summary text = %q", got)
	}
	calls := prov.recorded()
	if len(calls) != 1 {
		t.Fatalf("provider calls = %d, want 1", len(calls))
	}
	req := calls[0].req
	if len(req.Messages) != 3 {
		t.Fatalf("request messages = %d, want 3 (reminder, hello, prompt)", len(req.Messages))
	}
	if !reflect.DeepEqual(req.Messages[0], reminder) {
		t.Fatalf("messages[0] = %#v, want single reminder", req.Messages[0])
	}
	if req.Messages[1].Text() != "hello" {
		t.Fatalf("messages[1] = %q, want hello", req.Messages[1].Text())
	}
	for i, m := range req.Messages {
		for _, b := range m.Content {
			if b.Type == llm.BlockToolUse || b.Type == llm.BlockToolResult {
				t.Fatalf("message %d still carries dangling tool block %+v", i, b)
			}
		}
	}
	if calls[0].callKind != "summary" {
		t.Fatalf("call kind = %q, want summary", calls[0].callKind)
	}
	if !reflect.DeepEqual(req.System, snap.System) || !reflect.DeepEqual(req.Tools, snap.Tools) || req.DynamicBoundary != snap.DynamicBoundary {
		t.Fatalf("fork prefix differs from snapshot")
	}
}

func TestCacheAwareSummaryFallsBackOnToolUseErrorOverflowAndEmpty(t *testing.T) {
	liveReminder := llm.UserText("<system-reminder>\n# currentDate\nToday's date is 2026-12-21.\n</system-reminder>")
	liveTools := []llm.ToolSchema{{Name: "Bash", Description: "run"}}
	liveReq := llm.CompletionRequest{
		System:          []string{"LIVE SYSTEM"},
		DynamicBoundary: 1,
		Tools:           liveTools,
		Messages:        []llm.Message{liveReminder, llm.UserText("launch")},
	}
	summaryMsg := llm.Message{
		Role:    llm.RoleAssistant,
		Content: []llm.ContentBlock{llm.TextBlock("<analysis>x</analysis><summary>fallback ok</summary>")},
	}
	for _, tc := range []struct {
		name         string
		nonStreaming bool
		wantCalls    int
		respond      func(idx int) (llm.Message, error)
	}{
		{
			name:      "tool_use_stream",
			wantCalls: 2,
			respond: func(idx int) (llm.Message, error) {
				if idx == 0 {
					return llm.Message{Role: llm.RoleAssistant, Content: []llm.ContentBlock{{
						Type: llm.BlockToolUse, ID: "tool-1", Name: "Bash", Input: json.RawMessage(`{}`),
					}}}, nil
				}
				return summaryMsg, nil
			},
		},
		{
			name:      "error_stream",
			wantCalls: 2,
			respond: func(idx int) (llm.Message, error) {
				if idx == 0 {
					return llm.Message{}, errors.New("upstream 500")
				}
				return summaryMsg, nil
			},
		},
		{
			name:         "error_complete",
			nonStreaming: true,
			wantCalls:    2,
			respond: func(idx int) (llm.Message, error) {
				if idx == 0 {
					return llm.Message{}, errors.New("upstream 500")
				}
				return summaryMsg, nil
			},
		},
		{
			name:      "empty_stream",
			wantCalls: 2,
			respond: func(idx int) (llm.Message, error) {
				if idx == 0 {
					return llm.Message{Role: llm.RoleAssistant, Content: []llm.ContentBlock{llm.TextBlock("   ")}}, nil
				}
				return summaryMsg, nil
			},
		},
		{
			name:      "overflow_stream",
			wantCalls: 3,
			respond: func(idx int) (llm.Message, error) {
				if idx < 2 {
					return llm.Message{}, errors.New("prompt is too long")
				}
				return summaryMsg, nil
			},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			prov := &convTestProvider{
				respond: func(idx int, _ context.Context, _ llm.CompletionRequest) (llm.Message, error) {
					return tc.respond(idx)
				},
			}
			snapProv := &prefixSnapshotProvider{inner: prov}
			snapProv.capture(context.Background(), liveReq)
			cfg := compaction.Config{ContextWindow: 100000, MaxOutputTokens: 8000}
			summarizer := newCacheSafeSummarizer(prov, snapProv, cfg, tc.nonStreaming)

			got, err := summarizer(context.Background(), convPlainConversation(6))
			if err != nil {
				t.Fatalf("summarizer error: %v", err)
			}
			if got != "Summary:\nfallback ok" {
				t.Fatalf("summarizer = %q, want fallback formatted summary", got)
			}
			calls := prov.recorded()
			if len(calls) != tc.wantCalls {
				t.Fatalf("provider calls = %d, want %d", len(calls), tc.wantCalls)
			}
			first := calls[0]
			if first.callKind != "summary" {
				t.Fatalf("first call kind = %q, want summary", first.callKind)
			}
			if !reflect.DeepEqual(first.req.System, liveReq.System) ||
				!reflect.DeepEqual(first.req.Tools, liveReq.Tools) ||
				first.req.DynamicBoundary != liveReq.DynamicBoundary {
				t.Fatalf("forked attempt did not carry live prefix")
			}
			if len(first.req.Messages) == 0 || !reflect.DeepEqual(first.req.Messages[0], liveReminder) {
				t.Fatalf("forked attempt missing live system reminder")
			}
			for i, call := range calls {
				if call.callKind != "summary" {
					t.Fatalf("call %d kind = %q, want summary", i, call.callKind)
				}
			}
			last := calls[len(calls)-1]
			if len(last.req.Tools) != 0 {
				t.Fatalf("fallback call carried %d tools, want 0", len(last.req.Tools))
			}
			if len(last.req.System) == 0 || !strings.Contains(last.req.System[0], "summarizing conversations") {
				t.Fatalf("fallback System = %#v, want Norma summary system prompt", last.req.System)
			}
		})
	}
}

func TestCacheAwareCompactionOptOutAndNoaUntouched(t *testing.T) {
	for _, tc := range []struct {
		val  string
		want bool
	}{
		{"", true},
		{"1", true},
		{"true", true},
		{"on", true},
		{"yes", true},
		{"0", false},
		{"false", false},
		{"FALSE", false},
		{" off ", false},
		{"no", false},
	} {
		t.Run("env_"+tc.val, func(t *testing.T) {
			t.Setenv(CacheAwareCompactionEnv, tc.val)
			if got := cacheAwareCompactionEnabled(); got != tc.want {
				t.Fatalf("cacheAwareCompactionEnabled(%q) = %v, want %v", tc.val, got, tc.want)
			}
		})
	}

	t.Run("opt_out_leaves_compaction_untouched", func(t *testing.T) {
		t.Setenv(CacheAwareCompactionEnv, "0")
		prov := &convTestProvider{}
		comp := &compaction.Config{ContextWindow: 100000}
		opts := &agentcore.Options{Provider: prov, Compaction: comp}
		installCacheAwareCompactor(opts)
		if opts.Compactor != nil {
			t.Fatalf("Compactor = %T, want nil under opt-out", opts.Compactor)
		}
		if opts.Compaction != comp {
			t.Fatalf("Compaction was changed under opt-out")
		}
		if opts.Provider != llm.Provider(prov) {
			t.Fatalf("Provider = %T, want untouched raw provider", opts.Provider)
		}
	})

	t.Run("noa_compactor_untouched", func(t *testing.T) {
		t.Setenv(CacheAwareCompactionEnv, "")
		prov := &convTestProvider{}
		comp := &compaction.Config{ContextWindow: 100000}
		noaComp := &convStubCompactor{}
		opts := &agentcore.Options{Provider: prov, Compaction: comp, Compactor: noaComp}
		installCacheAwareCompactor(opts)
		if opts.Compactor != noaComp {
			t.Fatalf("Compactor = %T, want existing NOA compactor untouched", opts.Compactor)
		}
		if opts.Compaction != comp {
			t.Fatalf("Compaction was changed when Compactor was already set")
		}
		if opts.Provider != llm.Provider(prov) {
			t.Fatalf("Provider = %T, want untouched provider when Compactor was already set", opts.Provider)
		}
	})
}

func TestCacheAwareSummaryDoesNotInterfereWithSettlementGuard(t *testing.T) {
	settle := &harness.Settlement{Prompt: "SETTLE_NOW"}

	t.Run("summary_call_skips_observe", func(t *testing.T) {
		for _, mode := range []string{"stream", "complete"} {
			t.Run(mode, func(t *testing.T) {
				prov := &convTestProvider{}
				var settling atomic.Bool
				p := wrapSettlementGuardProvider(prov, &settling, settle).(*settlementGuardProvider)
				summaryCtx := llmrec.WithCallKind(context.Background(), "summary")
				req := llm.CompletionRequest{
					Tools:    []llm.ToolSchema{{Name: "Bash"}},
					Messages: []llm.Message{llm.UserText("launch"), llm.UserText("SETTLE_NOW")},
				}
				call := func(ctx context.Context) {
					t.Helper()
					if mode == "stream" {
						for range p.Stream(ctx, req) {
						}
					} else if _, _, _, err := p.Complete(ctx, req); err != nil {
						t.Fatalf("Complete: %v", err)
					}
				}
				call(summaryCtx)
				if settling.Load() || p.seenModel.Load() {
					t.Fatalf("summary call touched guard: settling=%v seenModel=%v", settling.Load(), p.seenModel.Load())
				}
				// Control: the same request without the summary call kind arms settling.
				call(context.Background())
				call(context.Background())
				if !settling.Load() {
					t.Fatal("control request without summary call kind did not arm settling")
				}
			})
		}
	})

	t.Run("forked_summary_does_not_arm_settling", func(t *testing.T) {
		prov := &convTestProvider{
			respond: func(_ int, ctx context.Context, _ llm.CompletionRequest) (llm.Message, error) {
				if llmrec.CallKindFrom(ctx) == "summary" {
					return llm.Message{
						Role:    llm.RoleAssistant,
						Content: []llm.ContentBlock{llm.TextBlock("<summary>guarded</summary>")},
					}, nil
				}
				return llm.Message{
					Role:    llm.RoleAssistant,
					Content: []llm.ContentBlock{llm.TextBlock("live")},
				}, nil
			},
		}
		var settling atomic.Bool
		guarded := wrapSettlementGuardProvider(prov, &settling, settle)
		snapProv := &prefixSnapshotProvider{inner: guarded}
		liveReq := llm.CompletionRequest{
			System: []string{"LIVE"},
			Tools:  []llm.ToolSchema{{Name: "Bash"}},
			Messages: []llm.Message{
				llm.UserText("<system-reminder>\n# currentDate\nToday's date is 2026-12-21.\n</system-reminder>"),
				llm.UserText("launch"),
			},
		}
		for range snapProv.Stream(context.Background(), liveReq) {
		}
		if settling.Load() {
			t.Fatal("live call unexpectedly armed settling")
		}

		cfg := compaction.Config{ContextWindow: 100000, MaxOutputTokens: 8000}
		applyCompactionDefaults(&cfg)
		inner := compaction.New(cfg, newCacheSafeSummarizer(guarded, snapProv, cfg, false))
		c := newCacheAwareCompactor(cfg, inner)

		// Head (before the 8-message recent tail) ends with the settlement prompt;
		// a forked summary request appends its prompt after it, so a guard that
		// observed the fork would see the settlement prompt and arm.
		msgs := []llm.Message{llm.UserText("launch"), llm.UserText("SETTLE_NOW")}
		for i := 0; i < 8; i++ {
			if i%2 == 0 {
				msgs = append(msgs, llm.Message{
					Role:    llm.RoleAssistant,
					Content: []llm.ContentBlock{llm.TextBlock(fmt.Sprintf("a%d", i))},
				})
			} else {
				msgs = append(msgs, llm.UserText(fmt.Sprintf("u%d", i)))
			}
		}
		out := c.Pre(context.Background(), msgs, c.autoThreshold())
		if countBoundaries(out) != 1 {
			t.Fatalf("boundaries = %d, want 1 (auto-compact fork did not run)", countBoundaries(out))
		}
		if settling.Load() {
			t.Fatal("cache-safe forked summary armed settling")
		}
		calls := prov.recorded()
		if len(calls) < 2 {
			t.Fatalf("provider calls = %d, want live + summary", len(calls))
		}
		fork := calls[len(calls)-1]
		if fork.callKind != "summary" {
			t.Fatalf("fork call kind = %q, want summary", fork.callKind)
		}
		if len(fork.req.Tools) == 0 {
			t.Fatal("fork request unexpectedly carried no tools")
		}
	})
}

func TestSummaryMaxOutputTokensRespectsSmallCaps(t *testing.T) {
	cases := []struct {
		in   int
		want int
	}{
		{0, 20000},
		{4096, 4096},
		{8000, 8000},
		{12000, 12000},
		{20000, 20000},
		{32000, 20000},
	}
	for _, tc := range cases {
		if got := summaryMaxOutputTokens(compaction.Config{MaxOutputTokens: tc.in}); got != tc.want {
			t.Errorf("summaryMaxOutputTokens(%d) = %d, want %d", tc.in, got, tc.want)
		}
	}
}

func TestFormatCacheAwareSummaryRejectsEmptyAndTruncated(t *testing.T) {
	bad := []string{
		"",
		"   \n\t ",
		"<summary></summary>",
		"<summary>   \n  </summary>",
		"<analysis>scratchpad only</analysis>",
		"<analysis>unclosed scratchpad",
		"<analysis>ok</analysis><summary>unclosed summary",
	}
	for _, raw := range bad {
		if got, ok := formatCacheAwareSummary(raw); ok || got != "" {
			t.Errorf("formatCacheAwareSummary(%q) = (%q, %v), want (\"\", false)", raw, got, ok)
		}
	}
	got, ok := formatCacheAwareSummary("<analysis>notes</analysis>\n<summary>  valid body  </summary>")
	if !ok || got != "Summary:\nvalid body" {
		t.Fatalf("formatCacheAwareSummary(valid) = (%q, %v), want (\"Summary:\\nvalid body\", true)", got, ok)
	}
	// A complete <summary> is usable even when the model never closed <analysis>.
	got, ok = formatCacheAwareSummary("<analysis>notes\n<summary>valid body</summary>")
	if !ok || got != "Summary:\nvalid body" {
		t.Fatalf("formatCacheAwareSummary(unclosed analysis, complete summary) = (%q, %v), want (\"Summary:\\nvalid body\", true)", got, ok)
	}
}

func TestCacheSafeSummarizerRejectsMaxTokensTruncationAndEmptyFallback(t *testing.T) {
	for _, nonStreaming := range []bool{false, true} {
		name := "stream"
		if nonStreaming {
			name = "complete"
		}
		t.Run(name+"/truncated_fork_falls_back", func(t *testing.T) {
			var n atomic.Int32
			prov := &stopReasonProvider{
				fn: func(req llm.CompletionRequest) (llm.Message, string, error) {
					return llm.Message{Role: llm.RoleAssistant, Content: []llm.ContentBlock{llm.TextBlock("live")}}, "end_turn", nil
				},
			}
			// Custom provider returning max_tokens on fork, then valid summary on fallback.
			custom := &stopReasonProvider{
				fn: func(req llm.CompletionRequest) (llm.Message, string, error) {
					idx := n.Add(1)
					if idx == 1 {
						return llm.Message{Role: llm.RoleAssistant, Content: []llm.ContentBlock{llm.TextBlock("<analysis>cut off")}}, "max_tokens", nil
					}
					return llm.Message{Role: llm.RoleAssistant, Content: []llm.ContentBlock{llm.TextBlock("<summary>recovered fallback</summary>")}}, "end_turn", nil
				},
			}
			snapProv := &prefixSnapshotProvider{inner: prov}
			for range snapProv.Stream(context.Background(), llm.CompletionRequest{
				System: []string{"SYS"}, Tools: []llm.ToolSchema{{Name: "Bash"}}, Messages: []llm.Message{llm.UserText("hi")},
			}) {
			}
			sum := newCacheSafeSummarizer(custom, snapProv, compaction.Config{MaxOutputTokens: 4096}, nonStreaming)
			got, err := sum(context.Background(), convPlainConversation(4))
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if !strings.Contains(got, "recovered fallback") {
				t.Fatalf("summary = %q, want recovered fallback", got)
			}
			if n.Load() != 2 {
				t.Fatalf("calls = %d, want 2 (truncated fork + fallback)", n.Load())
			}
		})

		t.Run(name+"/empty_fallback_returns_error", func(t *testing.T) {
			prov := &stopReasonProvider{
				fn: func(req llm.CompletionRequest) (llm.Message, string, error) {
					return llm.Message{Role: llm.RoleAssistant, Content: []llm.ContentBlock{llm.TextBlock("live")}}, "end_turn", nil
				},
			}
			snapProv := &prefixSnapshotProvider{inner: prov}
			for range snapProv.Stream(context.Background(), llm.CompletionRequest{
				System: []string{"SYS"}, Tools: []llm.ToolSchema{{Name: "Bash"}}, Messages: []llm.Message{llm.UserText("hi")},
			}) {
			}
			empty := &stopReasonProvider{
				fn: func(req llm.CompletionRequest) (llm.Message, string, error) {
					return llm.Message{Role: llm.RoleAssistant, Content: []llm.ContentBlock{llm.TextBlock("   ")}}, "end_turn", nil
				},
			}
			sum := newCacheSafeSummarizer(empty, snapProv, compaction.Config{MaxOutputTokens: 4096}, nonStreaming)
			if got, err := sum(context.Background(), convPlainConversation(4)); err == nil || got != "" {
				t.Fatalf("empty fallback = (%q, %v), want error", got, err)
			}
		})
	}
}

type stopReasonProvider struct {
	fn func(req llm.CompletionRequest) (llm.Message, string, error)
}

func (p *stopReasonProvider) Complete(_ context.Context, req llm.CompletionRequest) (llm.Message, string, llm.Usage, error) {
	msg, sr, err := p.fn(req)
	return msg, sr, llm.Usage{InputTokens: 10, OutputTokens: 5}, err
}

func (p *stopReasonProvider) Stream(_ context.Context, req llm.CompletionRequest) iter.Seq2[llm.StreamEvent, error] {
	msg, sr, err := p.fn(req)
	return func(yield func(llm.StreamEvent, error) bool) {
		if err != nil {
			yield(llm.StreamEvent{}, err)
			return
		}
		if txt := msg.Text(); txt != "" {
			if !yield(llm.StreamEvent{Type: llm.SETextDelta, Text: txt}, nil) {
				return
			}
		}
		for _, b := range msg.Content {
			if b.Type != llm.BlockToolUse {
				continue
			}
			if !yield(llm.StreamEvent{Type: llm.SEToolUseStart, ToolID: b.ID, ToolName: b.Name}, nil) {
				return
			}
			if len(b.Input) > 0 {
				if !yield(llm.StreamEvent{Type: llm.SEToolInputJSON, Text: string(b.Input)}, nil) {
					return
				}
			}
		}
		if !yield(llm.StreamEvent{Type: llm.SEMessageDelta, StopReason: sr}, nil) {
			return
		}
		yield(llm.StreamEvent{Type: llm.SEMessageStop}, nil)
	}
}

// TestCacheAwareCompactorWorksWithSideCaptureBothModes verifies that when
// attachSideCapture pre-binds opts.Deps.CallModel / CallModelSync before
// newSession runs, installCacheAwareCompactor still captures the live prefix
// for the cache-safe summary fork AND summary calls never overwrite or publish
// side-question checkpoints.
func TestCacheAwareCompactorWorksWithSideCaptureBothModes(t *testing.T) {
	for _, nonStreaming := range []bool{false, true} {
		mode := "stream"
		if nonStreaming {
			mode = "complete"
		}
		t.Run(mode, func(t *testing.T) {
			t.Setenv(CacheAwareCompactionEnv, "1")
			var pubMu sync.Mutex
			var published []sidequestion.Snapshot
			ctx := sidequestion.WithPublisher(t.Context(), func(s sidequestion.Snapshot) {
				pubMu.Lock()
				published = append(published, s)
				pubMu.Unlock()
			})
			ctx = WithRunInfo(ctx, RunInfo{TaskID: 7, ExplorationID: 11, IntentID: 19, SessionID: "exp11-worker-i19"})

			var callsMu sync.Mutex
			var summaryReqs []llm.CompletionRequest
			rawProv := &stopReasonProvider{
				fn: func(req llm.CompletionRequest) (llm.Message, string, error) {
					return llm.Message{
						Role:    llm.RoleAssistant,
						Content: []llm.ContentBlock{llm.TextBlock("live-ok")},
					}, "end_turn", nil
				},
			}
			// Intercept at provider level to inspect summary calls separately.
			inspectProv := &callKindRecordingProvider{
				inner: rawProv,
				onCall: func(callCtx context.Context, req llm.CompletionRequest) (llm.Message, string, bool) {
					if llmrec.CallKindFrom(callCtx) == "summary" {
						callsMu.Lock()
						summaryReqs = append(summaryReqs, req)
						callsMu.Unlock()
						return llm.Message{
							Role:    llm.RoleAssistant,
							Content: []llm.ContentBlock{llm.TextBlock("<analysis>ok</analysis><summary>forked-ok</summary>")},
						}, "end_turn", true
					}
					return llm.Message{}, "", false
				},
			}
			bound := sidequestion.Bind(inspectProv, sidequestion.Model{ProfileID: 1, Name: "test-prof", Model: "test-model"})

			opts := agentcore.Options{
				Provider:               bound,
				SystemPrompt:           []string{"STATIC_SIDE_SYS"},
				DynamicBoundary:        1,
				Tools:                  nil,
				NonStreaming:           nonStreaming,
				DisableBackgroundTasks: true,
				Compaction:             &compaction.Config{ContextWindow: 100000, MaxOutputTokens: 4096, KeepRecent: 2},
			}
			ctx = attachSideCapture(ctx, &opts)
			installCacheAwareCompactor(&opts)

			// Trigger a live call through opts.Deps (exactly as Norma's harness does
			// when Deps.CallModel / CallModelSync are pre-bound by attachSideCapture).
			liveReq := llm.CompletionRequest{
				System:          []string{"STATIC_SIDE_SYS"},
				DynamicBoundary: 1,
				Tools:           []llm.ToolSchema{{Name: "Bash"}},
				Messages: []llm.Message{
					llm.UserText("<system-reminder>\nToday's date is 2026-12-21.\nINTENT</system-reminder>"),
					llm.UserText("start"),
				},
			}
			if nonStreaming {
				if _, _, _, err := opts.Deps.CallModelSync(ctx, liveReq); err != nil {
					t.Fatalf("CallModelSync: %v", err)
				}
			} else {
				for _, err := range opts.Deps.CallModel(ctx, liveReq) {
					if err != nil {
						t.Fatalf("CallModel: %v", err)
					}
				}
			}

			pubMu.Lock()
			pubBeforeSummary := len(published)
			pubMu.Unlock()
			if pubBeforeSummary == 0 {
				t.Fatalf("expected side-question publisher to receive live snapshots")
			}

			// Now force auto-compaction via the installed cacheAwareCompactor; it must
			// hit the cache-safe fork (exact live System + Tools), NOT cold fallback.
			comp := opts.Compactor.(*cacheAwareCompactor)
			out := comp.Pre(ctx, convPlainConversation(12), comp.autoThreshold())
			if got := countBoundaries(out); got != 1 {
				t.Fatalf("boundaries after auto-compact = %d, want 1", got)
			}

			callsMu.Lock()
			gotSummaries := append([]llm.CompletionRequest(nil), summaryReqs...)
			callsMu.Unlock()
			if len(gotSummaries) != 1 {
				t.Fatalf("summary calls = %d, want 1 (forked only, no cold fallback)", len(gotSummaries))
			}
			if len(gotSummaries[0].System) != 1 || gotSummaries[0].System[0] != "STATIC_SIDE_SYS" ||
				len(gotSummaries[0].Tools) != 1 || gotSummaries[0].Tools[0].Name != "Bash" {
				t.Fatalf("summary did not reuse live cached prefix: system=%v tools=%v", gotSummaries[0].System, gotSummaries[0].Tools)
			}

			pubMu.Lock()
			pubAfterSummary := len(published)
			pubMu.Unlock()
			if pubAfterSummary != pubBeforeSummary {
				t.Fatalf("summary call polluted side-question checkpoints: published %d -> %d", pubBeforeSummary, pubAfterSummary)
			}
		})
	}
}

type callKindRecordingProvider struct {
	inner  llm.Provider
	onCall func(ctx context.Context, req llm.CompletionRequest) (llm.Message, string, bool)
}

func (p *callKindRecordingProvider) Complete(ctx context.Context, req llm.CompletionRequest) (llm.Message, string, llm.Usage, error) {
	if p.onCall != nil {
		if msg, sr, handled := p.onCall(ctx, req); handled {
			return msg, sr, llm.Usage{InputTokens: 20, OutputTokens: 10}, nil
		}
	}
	return p.inner.Complete(ctx, req)
}

func (p *callKindRecordingProvider) Stream(ctx context.Context, req llm.CompletionRequest) iter.Seq2[llm.StreamEvent, error] {
	if p.onCall != nil {
		if msg, sr, handled := p.onCall(ctx, req); handled {
			return func(yield func(llm.StreamEvent, error) bool) {
				if txt := msg.Text(); txt != "" {
					if !yield(llm.StreamEvent{Type: llm.SETextDelta, Text: txt}, nil) {
						return
					}
				}
				if !yield(llm.StreamEvent{Type: llm.SEMessageDelta, StopReason: sr, Usage: llm.Usage{InputTokens: 20, OutputTokens: 10}}, nil) {
					return
				}
				yield(llm.StreamEvent{Type: llm.SEMessageStop}, nil)
			}
		}
	}
	return p.inner.Stream(ctx, req)
}

// TestCacheAwareSummarizerRejectsBadFallbacksAndRefusals verifies that empty
// <summary></summary>, unclosed tags, refusal/content_filter, and abruptly
// ended streams are rejected on BOTH the primary fork and Norma's fallback so
// working history is never replaced with unusable text, while overflow PTL
// retry in the fallback remains intact. (Output-limit truncation is salvaged by
// the fallback; see TestCacheAwareSummarizerSalvagesTruncatedFallback.)
func TestCacheAwareSummarizerRejectsBadFallbacksAndRefusals(t *testing.T) {
	badCases := []struct {
		name       string
		text       string
		stopReason string
		noTerminal bool
	}{
		{"empty_summary_tag", "<summary></summary>", "end_turn", false},
		{"unclosed_analysis", "<analysis>partial reasoning...", "end_turn", false},
		{"unclosed_summary", "<summary>partial summary...", "end_turn", false},
		{"refusal_stop", "I cannot summarize that.", "refusal", false},
		{"content_filter_stop", "blocked", "content_filter", false},
		{"abrupt_stream_eof", "<summary>ok</summary>", "", true},
	}

	for _, nonStreaming := range []bool{false, true} {
		mode := "stream"
		if nonStreaming {
			mode = "complete"
		}
		for _, tc := range badCases {
			if nonStreaming && tc.noTerminal {
				continue
			}
			t.Run(mode+"/"+tc.name, func(t *testing.T) {
				snapProv := &prefixSnapshotProvider{}
				snapProv.capture(context.Background(), llm.CompletionRequest{
					System: []string{"SYS"}, Tools: []llm.ToolSchema{{Name: "Bash"}},
				})
				badProv := &rawStreamProvider{
					text:       tc.text,
					stopReason: tc.stopReason,
					noTerminal: tc.noTerminal,
				}
				sum := newCacheSafeSummarizer(badProv, snapProv, compaction.Config{MaxOutputTokens: 4096}, nonStreaming)
				if got, err := sum(context.Background(), convPlainConversation(4)); err == nil || got != "" {
					t.Fatalf("bad summary (%s) was accepted: got=%q err=%v", tc.name, got, err)
				}
			})
		}
	}

	// Verify overflow PTL retry still works through validatingSummaryProvider.
	t.Run("fallback_preserves_ptl_overflow_retry", func(t *testing.T) {
		var calls atomic.Int32
		ptlProv := &stopReasonProvider{
			fn: func(req llm.CompletionRequest) (llm.Message, string, error) {
				if calls.Add(1) <= 2 {
					return llm.Message{}, "", errors.New("prompt is too long: 310000 tokens > 200000 maximum")
				}
				return llm.Message{
					Role:    llm.RoleAssistant,
					Content: []llm.ContentBlock{llm.TextBlock("<analysis>ok</analysis><summary>recovered after PTL</summary>")},
				}, "end_turn", nil
			},
		}
		snapProv := &prefixSnapshotProvider{}
		snapProv.capture(context.Background(), llm.CompletionRequest{
			System: []string{"SYS"}, Tools: []llm.ToolSchema{{Name: "Bash"}},
		})
		sum := newCacheSafeSummarizer(ptlProv, snapProv, compaction.Config{MaxOutputTokens: 4096}, true)
		got, err := sum(context.Background(), convPlainConversation(10))
		if err != nil {
			t.Fatalf("PTL overflow retry failed: %v", err)
		}
		if !strings.Contains(got, "recovered after PTL") {
			t.Fatalf("unexpected summary after PTL retry: %q", got)
		}
	})
}

type rawStreamProvider struct {
	text       string
	stopReason string
	noTerminal bool
}

func (p *rawStreamProvider) Complete(_ context.Context, _ llm.CompletionRequest) (llm.Message, string, llm.Usage, error) {
	return llm.Message{Role: llm.RoleAssistant, Content: []llm.ContentBlock{llm.TextBlock(p.text)}}, p.stopReason, llm.Usage{}, nil
}

func (p *rawStreamProvider) Stream(_ context.Context, _ llm.CompletionRequest) iter.Seq2[llm.StreamEvent, error] {
	return func(yield func(llm.StreamEvent, error) bool) {
		if p.text != "" {
			if !yield(llm.StreamEvent{Type: llm.SETextDelta, Text: p.text}, nil) {
				return
			}
		}
		if p.noTerminal {
			return
		}
		if !yield(llm.StreamEvent{Type: llm.SEMessageDelta, StopReason: p.stopReason}, nil) {
			return
		}
		yield(llm.StreamEvent{Type: llm.SEMessageStop}, nil)
	}
}

// TestCacheAwareSummarizerSalvagesTruncatedFallback verifies that a summary cut
// off by a small session max_tokens no longer fails compaction outright: the
// cache-safe fork still rejects the truncation, but the last-resort fallback
// keeps the text already written (marked as truncated) instead of erroring.
func TestCacheAwareSummarizerSalvagesTruncatedFallback(t *testing.T) {
	cases := []struct {
		name, text, stopReason, want string
		ok                           bool
	}{
		{"unclosed_summary_max_tokens", "<analysis>a</analysis><summary>Goal: map the API; found /admin", "max_tokens", "Goal: map the API; found /admin", true},
		{"closed_summary_length", "<summary>complete body</summary>", "length", "complete body", true},
		{"analysis_only_max_tokens", "<analysis>scanned host, found login form", "max_tokens", "scanned host, found login form", true},
		{"summary_just_opened_max_tokens", "<analysis>scanned host, found login form</analysis>\n<summary>\n", "max_tokens", "scanned host, found login form", true},
		{"empty_max_tokens", "<analysis>   ", "max_tokens", "", false},
	}
	for _, nonStreaming := range []bool{false, true} {
		mode := "stream"
		if nonStreaming {
			mode = "complete"
		}
		for _, tc := range cases {
			t.Run(mode+"/"+tc.name, func(t *testing.T) {
				snapProv := &prefixSnapshotProvider{}
				snapProv.capture(context.Background(), llm.CompletionRequest{
					System: []string{"SYS"}, Tools: []llm.ToolSchema{{Name: "Bash"}},
				})
				prov := &rawStreamProvider{text: tc.text, stopReason: tc.stopReason}
				sum := newCacheSafeSummarizer(prov, snapProv, compaction.Config{MaxOutputTokens: 4096}, nonStreaming)
				got, err := sum(context.Background(), convPlainConversation(4))
				if !tc.ok {
					if err == nil || got != "" {
						t.Fatalf("empty truncation was accepted: got=%q err=%v", got, err)
					}
					return
				}
				if err != nil {
					t.Fatalf("truncated fallback failed compaction: %v", err)
				}
				if !strings.Contains(got, tc.want) || !strings.Contains(got, "truncated at the output token limit") {
					t.Fatalf("salvaged summary = %q, want body %q plus truncation marker", got, tc.want)
				}
				if strings.Contains(got, "<analysis>") || strings.Contains(got, "<summary>") {
					t.Fatalf("salvaged summary kept raw tags: %q", got)
				}
			})
		}
	}
}

// A summary that hits the context window is an overflow: the fallback must drop
// the oldest messages and retry instead of repeating the same request.
func TestCacheAwareSummarizerRetriesShorterOnContextWindowStop(t *testing.T) {
	for _, nonStreaming := range []bool{false, true} {
		mode := "stream"
		if nonStreaming {
			mode = "complete"
		}
		t.Run(mode, func(t *testing.T) {
			var oldest []bool // whether each request still carries the oldest message
			prov := &stopReasonProvider{fn: func(req llm.CompletionRequest) (llm.Message, string, error) {
				oldest = append(oldest, slices.ContainsFunc(req.Messages, func(m llm.Message) bool { return m.Text() == "user 0" }))
				text, stop := "<summary>fits now</summary>", "end_turn"
				if len(oldest) <= 2 { // the cache-safe fork, then the first fallback request
					text, stop = "<summary>cut", "model_context_window_exceeded"
				}
				return llm.Message{Role: llm.RoleAssistant, Content: []llm.ContentBlock{llm.TextBlock(text)}}, stop, nil
			}}
			snapProv := &prefixSnapshotProvider{}
			snapProv.capture(context.Background(), llm.CompletionRequest{System: []string{"SYS"}, Tools: []llm.ToolSchema{{Name: "Bash"}}})
			sum := newCacheSafeSummarizer(prov, snapProv, compaction.Config{MaxOutputTokens: 4096}, nonStreaming)
			got, err := sum(context.Background(), convPlainConversation(10))
			if err != nil || !strings.Contains(got, "fits now") {
				t.Fatalf("summary = %q, err = %v", got, err)
			}
			if !slices.Equal(oldest, []bool{true, true, false}) {
				t.Fatalf("requests carrying the oldest message = %v, want the third one to drop it", oldest)
			}
		})
	}
}
