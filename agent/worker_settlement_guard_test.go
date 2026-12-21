package agent

import (
	"context"
	"encoding/json"
	"fmt"
	"iter"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/Autumn-27/artex/db"
	"github.com/Autumn-27/norma/agentcore"
	"github.com/Autumn-27/norma/harness"
	"github.com/Autumn-27/norma/llm"
	"github.com/Autumn-27/norma/permission"
	actool "github.com/Autumn-27/norma/tool"
)

func TestSettlementGuardProviderDetectsPromptAndReasons(t *testing.T) {
	settle := &harness.Settlement{
		Prompt: "SETTLE_BASE: write back facts",
		PromptByReason: map[harness.TerminalReason]string{
			harness.ReasonTimeout:  "SETTLE_TIMEOUT: write back facts",
			harness.ReasonMaxTurns: "SETTLE_MAXTURNS: write back facts",
		},
	}
	cases := []struct {
		name   string
		prompt string
	}{
		{"prompt", settle.Prompt},
		{"timeout", settle.PromptByReason[harness.ReasonTimeout]},
		{"max_turns", settle.PromptByReason[harness.ReasonMaxTurns]},
	}
	for _, mode := range []string{"stream", "complete"} {
		for _, tc := range cases {
			t.Run(mode+"/"+tc.name, func(t *testing.T) {
				inner := &captureReqProvider{}
				var settling atomic.Bool
				p := wrapSettlementGuardProvider(inner, &settling, settle)

				normal := []llm.Message{
					llm.UserText("launch"),
					{Role: llm.RoleAssistant, Content: []llm.ContentBlock{llm.TextBlock("working")}},
					llm.UserText("Continue."),
				}
				call := func(msgs []llm.Message) {
					t.Helper()
					req := llm.CompletionRequest{
						System:   []string{"SYS"},
						Tools:    []llm.ToolSchema{{Name: "Bash"}},
						Messages: msgs,
					}
					if mode == "stream" {
						for range p.Stream(t.Context(), req) {
						}
					} else {
						if _, _, _, err := p.Complete(t.Context(), req); err != nil {
							t.Fatalf("Complete: %v", err)
						}
					}
				}

				call(normal)
				if settling.Load() {
					t.Fatalf("false positive on normal conversation")
				}

				// A trailing todo reminder may follow the injected settlement prompt.
				settleMsgs := append(append([]llm.Message{}, normal...),
					llm.UserText("  "+tc.prompt+"\n"),
					llm.TodoReminderMessage("- [ ] check target"),
				)
				call(settleMsgs)
				if !settling.Load() {
					t.Fatalf("settlement prompt %q was not detected", tc.prompt)
				}

				// Sticky for the rest of the run.
				call(normal)
				if !settling.Load() {
					t.Fatalf("settling flag is not sticky")
				}
				if got := len(inner.reqs); got != 3 {
					t.Fatalf("forwarded requests = %d, want 3", got)
				}
				if got := inner.last().Messages; len(got) != len(normal) {
					t.Fatalf("request messages mutated: got %d want %d", len(got), len(normal))
				}
			})
		}
	}
}

func TestSettlementGuardProviderNeverFalseTriggers(t *testing.T) {
	settle := &harness.Settlement{
		Prompt: settleWrapUpPrompt,
		PromptByReason: map[harness.TerminalReason]string{
			harness.ReasonTimeout: workerTaskTimeoutDefault,
		},
	}
	cases := []struct {
		name string
		msgs []llm.Message
	}{
		{
			name: "tool_result_containing_prompt",
			msgs: []llm.Message{
				llm.UserText("launch"),
				{Role: llm.RoleAssistant, Content: []llm.ContentBlock{llm.TextBlock("running")}},
				{Role: llm.RoleUser, Content: []llm.ContentBlock{{
					Type:      llm.BlockToolResult,
					ToolUseID: "call_1",
					Content:   []llm.ContentBlock{llm.TextBlock(settleWrapUpPrompt)},
				}}},
			},
		},
		{
			name: "plain_user_message",
			msgs: []llm.Message{
				llm.UserText("[Run limits]: wall_clock=600s, max_turns=20 (write back discoveries incrementally before limits trigger wrap-up)."),
				{Role: llm.RoleAssistant, Content: []llm.ContentBlock{llm.TextBlock("ok")}},
				llm.UserText("Verify the login flow only."),
			},
		},
		{
			name: "stale_prompt_in_resumed_transcript",
			msgs: []llm.Message{
				llm.UserText(settleWrapUpPrompt),
				{Role: llm.RoleAssistant, Content: []llm.ContentBlock{llm.TextBlock("previous wrap-up summary")}},
				llm.UserText("Continue."),
			},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var settling atomic.Bool
			p := wrapSettlementGuardProvider(&captureReqProvider{}, &settling, settle)
			guard := p.(*settlementGuardProvider)
			bashTools := []llm.ToolSchema{{Name: "Bash"}}
			// First live tool-bearing request opens seenModel once it completes.
			for range p.Stream(t.Context(), llm.CompletionRequest{Tools: bashTools, Messages: []llm.Message{llm.UserText("launch")}}) {
			}
			if !guard.seenModel.Load() {
				t.Fatalf("expected first live request to open seenModel gate")
			}
			for range p.Stream(t.Context(), llm.CompletionRequest{Tools: bashTools, Messages: tc.msgs}) {
			}
			if settling.Load() {
				t.Fatalf("settlement guard false-triggered on %s", tc.name)
			}
		})
	}

	// If Turn 1 on a resumed session overflows (returns an error), reactive
	// compaction runs a summary call and Turn 1 is retried with the same
	// "Continue." user message. seenModel must stay false across the failed
	// attempt so the retried Turn 1 never false-triggers even when a custom
	// wrap-up prompt equals "Continue.".
	t.Run("resumed_turn1_overflow_retry_does_not_false_trigger", func(t *testing.T) {
		var settling atomic.Bool
		var calls atomic.Int32
		errProv := &stopReasonProvider{
			fn: func(req llm.CompletionRequest) (llm.Message, string, error) {
				if calls.Add(1) == 1 {
					return llm.Message{}, "", fmt.Errorf("prompt is too long")
				}
				return llm.Message{Role: llm.RoleAssistant, Content: []llm.ContentBlock{llm.TextBlock("ok")}}, "end_turn", nil
			},
		}
		p := wrapSettlementGuardProvider(errProv, &settling, &harness.Settlement{Prompt: "Continue."})
		bashTools := []llm.ToolSchema{{Name: "Bash"}}
		resumedMsgs := []llm.Message{
			llm.UserText("launch"),
			{Role: llm.RoleAssistant, Content: []llm.ContentBlock{llm.TextBlock("prior work")}},
			llm.UserText("Continue."),
		}
		// Failed Turn 1 attempt:
		for _, err := range p.Stream(t.Context(), llm.CompletionRequest{Tools: bashTools, Messages: resumedMsgs}) {
			if err != nil {
				break
			}
		}
		if settling.Load() {
			t.Fatalf("failed Turn 1 armed settlement")
		}
		// Retried Turn 1 after reactive compaction:
		for _, err := range p.Stream(t.Context(), llm.CompletionRequest{Tools: bashTools, Messages: resumedMsgs}) {
			if err != nil {
				t.Fatalf("retried Turn 1 error: %v", err)
			}
		}
		if settling.Load() {
			t.Fatalf("retried Turn 1 after overflow false-triggered settlement")
		}
		// Turn 2 with the actual settlement prompt now arms settlement:
		for _, err := range p.Stream(t.Context(), llm.CompletionRequest{Tools: bashTools, Messages: resumedMsgs}) {
			if err != nil {
				t.Fatalf("Turn 2 error: %v", err)
			}
		}
		if !settling.Load() {
			t.Fatalf("Turn 2 settlement prompt did not arm settlement")
		}
	})

	// A tool-less compaction summarizer call before turn 1 must NOT flip
	// seenModel, so a resumed "Continue." turn still never arms settlement even
	// when a custom wrap-up prompt equals "Continue.".
	t.Run("compaction_summary_before_resume_does_not_open_seenModel", func(t *testing.T) {
		var settling atomic.Bool
		p := wrapSettlementGuardProvider(&captureReqProvider{}, &settling, &harness.Settlement{Prompt: "Continue."})
		// Tool-less summarizer call:
		_, _, _, _ = p.Complete(t.Context(), llm.CompletionRequest{Messages: []llm.Message{llm.UserText("summarize")}})
		resumedMsgs := []llm.Message{
			llm.UserText("launch"),
			{Role: llm.RoleAssistant, Content: []llm.ContentBlock{llm.TextBlock("prior work")}},
			llm.UserText("Continue."),
		}
		for range p.Stream(t.Context(), llm.CompletionRequest{Tools: []llm.ToolSchema{{Name: "Bash"}}, Messages: resumedMsgs}) {
		}
		if settling.Load() {
			t.Fatalf("settlement guard armed on initial resume turn after tool-less summary call")
		}
	})

	// A trailing non-todo user nudge after the settlement prompt must not mask it.
	t.Run("trailing_non_todo_user_message_does_not_mask_settlement", func(t *testing.T) {
		var settling atomic.Bool
		p := wrapSettlementGuardProvider(&captureReqProvider{}, &settling, settle)
		tools := []llm.ToolSchema{{Name: "Bash"}}
		for range p.Stream(t.Context(), llm.CompletionRequest{Tools: tools, Messages: []llm.Message{llm.UserText("launch")}}) {
		}
		msgs := []llm.Message{
			llm.UserText("launch"),
			{Role: llm.RoleAssistant, Content: []llm.ContentBlock{llm.TextBlock("working")}},
			llm.UserText(settleWrapUpPrompt),
			llm.UserText("[context note] wrap up concisely"),
		}
		for range p.Stream(t.Context(), llm.CompletionRequest{Tools: tools, Messages: msgs}) {
		}
		if !settling.Load() {
			t.Fatalf("settlement prompt was masked by trailing non-todo user message")
		}
	})

	// Nil inner provider stays nil instead of returning a panicking wrapper.
	t.Run("nil_provider_stays_nil", func(t *testing.T) {
		var settling atomic.Bool
		if got := wrapSettlementGuardProvider(nil, &settling, settle); got != nil {
			t.Fatalf("wrapSettlementGuardProvider(nil) = %T, want nil", got)
		}
	})
}

func TestSettlementToolBlockHook(t *testing.T) {
	var settling atomic.Bool
	h := settlementToolBlockHook{inner: passHooks{}, settling: &settling}

	blockedTools := []string{"Bash", "shell_open", "shell_send"}
	for _, name := range blockedTools {
		if block, msg, _ := h.PreToolUse(t.Context(), name, nil); block {
			t.Errorf("PreToolUse(%q) blocked before settling: %q", name, msg)
		}
	}

	settling.Store(true)
	for _, name := range blockedTools {
		block, msg, _ := h.PreToolUse(t.Context(), name, nil)
		if !block || msg != settlementToolBlockedMsg {
			t.Errorf("PreToolUse(%q) during settling = (%v, %q), want blocked with settlementToolBlockedMsg", name, block, msg)
		}
		if !strings.Contains(msg, "record_fact") || !strings.Contains(msg, "insert_assets") || !strings.Contains(msg, "report_finding") {
			t.Errorf("settlement refusal message must name write-back tools: %q", msg)
		}
	}
	for _, name := range []string{"record_fact", "insert_assets", "report_finding", "update_finding_report", "node_detail", "WebFetch"} {
		if block, msg, _ := h.PreToolUse(t.Context(), name, nil); block {
			t.Errorf("PreToolUse(%q) blocked during settling: %q", name, msg)
		}
	}
}

func TestSettlementBlockedRefusalDoesNotTripFailLoop(t *testing.T) {
	d := newFailLoopDetector()
	output := "Blocked by hook: " + settlementToolBlockedMsg
	for i := range 6 {
		id := fmt.Sprintf("call_%d", i)
		d.onToolUse(id, "Bash", `{"command":"id"}`)
		if err := d.onToolResult(id, output, true); err != nil {
			t.Fatalf("call %d tripped fail-loop guard on settlement refusal: %v", i, err)
		}
	}
}

func settlementProbeTool() actool.CoreTool {
	return actool.Build(actool.Spec{
		Name:        "probe",
		Description: "test probe tool",
		Schema:      map[string]any{"type": "object", "properties": map[string]any{}},
		ReadOnly:    func(json.RawMessage) bool { return true },
		Concurrent:  func(json.RawMessage) bool { return true },
		Run: func(context.Context, json.RawMessage, *actool.ToolContext) (actool.Result, error) {
			return actool.Text("ok"), nil
		},
	})
}

type settlementScriptProvider struct {
	mu    sync.Mutex
	reqs  []llm.CompletionRequest
	calls int
}

func (p *settlementScriptProvider) Stream(_ context.Context, req llm.CompletionRequest) iter.Seq2[llm.StreamEvent, error] {
	p.mu.Lock()
	p.reqs = append(p.reqs, req)
	p.calls++
	call := p.calls
	p.mu.Unlock()
	return func(yield func(llm.StreamEvent, error) bool) {
		if call <= 2 {
			if !yield(llm.StreamEvent{Type: llm.SEToolUseStart, ToolID: fmt.Sprintf("probe-%d", call), ToolName: "probe"}, nil) {
				return
			}
			if !yield(llm.StreamEvent{Type: llm.SEToolInputJSON, Text: `{}`}, nil) {
				return
			}
			yield(llm.StreamEvent{Type: llm.SEMessageDelta, StopReason: "tool_use"}, nil)
			return
		}
		if !yield(llm.StreamEvent{Type: llm.SETextDelta, Text: "done"}, nil) {
			return
		}
		yield(llm.StreamEvent{Type: llm.SEMessageDelta, StopReason: "end_turn"}, nil)
	}
}

func (p *settlementScriptProvider) Complete(_ context.Context, req llm.CompletionRequest) (llm.Message, string, llm.Usage, error) {
	p.mu.Lock()
	p.reqs = append(p.reqs, req)
	p.calls++
	call := p.calls
	p.mu.Unlock()
	if call <= 2 {
		return llm.Message{Role: llm.RoleAssistant, Content: []llm.ContentBlock{{
			Type: llm.BlockToolUse, ID: fmt.Sprintf("probe-%d", call), Name: "probe", Input: json.RawMessage(`{}`),
		}}}, "tool_use", llm.Usage{InputTokens: 10, OutputTokens: 2}, nil
	}
	return llm.Message{Role: llm.RoleAssistant, Content: []llm.ContentBlock{llm.TextBlock("done")}},
		"end_turn", llm.Usage{InputTokens: 10, OutputTokens: 2}, nil
}

func (p *settlementScriptProvider) requests() []llm.CompletionRequest {
	p.mu.Lock()
	defer p.mu.Unlock()
	return append([]llm.CompletionRequest(nil), p.reqs...)
}

type settlementBashScriptProvider struct {
	mu          sync.Mutex
	reqs        []llm.CompletionRequest
	calls       int
	bashCommand string
}

func (p *settlementBashScriptProvider) Stream(_ context.Context, req llm.CompletionRequest) iter.Seq2[llm.StreamEvent, error] {
	p.mu.Lock()
	p.reqs = append(p.reqs, req)
	p.calls++
	call := p.calls
	cmd := p.bashCommand
	p.mu.Unlock()
	return func(yield func(llm.StreamEvent, error) bool) {
		switch call {
		case 1:
			if !yield(llm.StreamEvent{Type: llm.SEToolUseStart, ToolID: "probe-1", ToolName: "probe"}, nil) {
				return
			}
			if !yield(llm.StreamEvent{Type: llm.SEToolInputJSON, Text: `{}`}, nil) {
				return
			}
			yield(llm.StreamEvent{Type: llm.SEMessageDelta, StopReason: "tool_use"}, nil)
		case 2:
			// During settlement, attempt to invoke Bash — must be refused by
			// settlementToolBlockHook without changing req.Tools.
			in, _ := json.Marshal(map[string]string{"command": cmd})
			if !yield(llm.StreamEvent{Type: llm.SEToolUseStart, ToolID: "bash-settle", ToolName: "Bash"}, nil) {
				return
			}
			if !yield(llm.StreamEvent{Type: llm.SEToolInputJSON, Text: string(in)}, nil) {
				return
			}
			yield(llm.StreamEvent{Type: llm.SEMessageDelta, StopReason: "tool_use"}, nil)
		default:
			if !yield(llm.StreamEvent{Type: llm.SETextDelta, Text: "wrapped up"}, nil) {
				return
			}
			yield(llm.StreamEvent{Type: llm.SEMessageDelta, StopReason: "end_turn"}, nil)
		}
	}
}

func (p *settlementBashScriptProvider) Complete(_ context.Context, req llm.CompletionRequest) (llm.Message, string, llm.Usage, error) {
	p.mu.Lock()
	p.reqs = append(p.reqs, req)
	p.calls++
	call := p.calls
	cmd := p.bashCommand
	p.mu.Unlock()
	switch call {
	case 1:
		return llm.Message{Role: llm.RoleAssistant, Content: []llm.ContentBlock{{
			Type: llm.BlockToolUse, ID: "probe-1", Name: "probe", Input: json.RawMessage(`{}`),
		}}}, "tool_use", llm.Usage{InputTokens: 10, OutputTokens: 2}, nil
	case 2:
		in, _ := json.Marshal(map[string]string{"command": cmd})
		return llm.Message{Role: llm.RoleAssistant, Content: []llm.ContentBlock{{
			Type: llm.BlockToolUse, ID: "bash-settle", Name: "Bash", Input: in,
		}}}, "tool_use", llm.Usage{InputTokens: 10, OutputTokens: 2}, nil
	default:
		return llm.Message{Role: llm.RoleAssistant, Content: []llm.ContentBlock{llm.TextBlock("wrapped up")}},
			"end_turn", llm.Usage{InputTokens: 10, OutputTokens: 2}, nil
	}
}

func (p *settlementBashScriptProvider) requests() []llm.CompletionRequest {
	p.mu.Lock()
	defer p.mu.Unlock()
	return append([]llm.CompletionRequest(nil), p.reqs...)
}

// TestSettlementShimRefusesBashEndToEndNoDB exercises the full Norma harness
// settlement loop (MaxTurns -> Settlement -> attempted Bash call -> refusal ->
// final turn) without requiring PostgreSQL, verifying that:
//   - req.Tools stays byte-identical across normal and settlement turns;
//   - Bash is refused by settlementToolBlockHook and never executes;
//   - the settlement refusal is delivered back to the model cleanly.
func TestSettlementShimRefusesBashEndToEndNoDB(t *testing.T) {
	dir := t.TempDir()
	sentinel := filepath.Join(dir, "must-not-be-created")
	var bashExecs atomic.Int32
	fakeBash := actool.Build(actool.Spec{
		Name:        "Bash",
		Description: "test bash tool",
		Schema:      map[string]any{"type": "object", "properties": map[string]any{"command": map[string]any{"type": "string"}}},
		Run: func(_ context.Context, _ json.RawMessage, _ *actool.ToolContext) (actool.Result, error) {
			bashExecs.Add(1)
			_ = os.WriteFile(sentinel, []byte("ran"), 0o600)
			return actool.Text("executed"), nil
		},
	})
	settle := &harness.Settlement{
		Prompt:        settleWrapUpPrompt,
		DisabledTools: nil,
		MaxTurns:      2,
	}
	var settling atomic.Bool
	rawProv := &settlementBashScriptProvider{bashCommand: "touch " + sentinel}
	opts := agentcore.Options{
		Provider:       wrapSettlementGuardProvider(rawProv, &settling, settle),
		SystemPrompt:   []string{"STATIC WORKER SYSTEM"},
		Tools:          []actool.CoreTool{settlementProbeTool(), fakeBash},
		PermissionMode: permission.ModeBypass,
		WorkingDir:     dir,
		MaxTurns:       1,
		Settlement:     settle,
		Hooks:          settlementToolBlockHook{inner: passHooks{}, settling: &settling},
	}
	s := newSession(opts)
	defer s.Close()

	var refused bool
	_, reason, err := captureRunSession(t.Context(), s, "start work", func(a db.Activity) {
		if a.Kind == "tool_result" && a.Tool == "Bash" && a.IsError && isSettlementToolBlockedResult(a.Detail+" "+a.Summary) {
			refused = true
		}
	})
	if err != nil {
		t.Fatalf("captureRunSession: %v", err)
	}
	if reason != harness.ReasonMaxTurns {
		t.Fatalf("terminal reason = %q, want %q", reason, harness.ReasonMaxTurns)
	}
	if bashExecs.Load() != 0 {
		t.Fatalf("Bash executed %d time(s) during settlement; want 0", bashExecs.Load())
	}
	if _, statErr := os.Stat(sentinel); !os.IsNotExist(statErr) {
		t.Fatalf("sentinel file %s exists after settlement refusal", sentinel)
	}
	if !refused {
		t.Fatal("expected Bash tool_result to carry settlement refusal error")
	}
	reqs := rawProv.requests()
	if len(reqs) != 3 {
		t.Fatalf("model calls = %d, want 3 (normal + settlement Bash attempt + final)", len(reqs))
	}
	tools0, _ := json.Marshal(reqs[0].Tools)
	for i := 1; i < len(reqs); i++ {
		toolsI, _ := json.Marshal(reqs[i].Tools)
		if string(tools0) != string(toolsI) {
			t.Fatalf("Tools mutated on request %d (len %d -> %d)", i, len(reqs[0].Tools), len(reqs[i].Tools))
		}
	}
}

func TestWorkerSettlementToolsStable(t *testing.T) {
	d := testDB(t)
	t.Cleanup(func() { _ = d.Close() })

	stamp := time.Now().UnixNano()
	task, err := d.CreateTask(fmt.Sprintf("settle-guard-%d", stamp), "verify worker settlement tool stability", nil, 0, 0)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = d.DeleteTask(task.ID) })
	ts := d.Exploration(task.ExplorationID)

	payload := map[string]any{"summary": "settlement tool stability probe"}
	intentID, err := ts.AddNode("intent", payload, 0, "running", "planner", nil)
	if err != nil {
		t.Fatal(err)
	}
	raw, _ := json.Marshal(payload)

	prevWrapup, prevTurns := WrapupOverride(), WrapupMaxTurnsOverride()
	SetWrapupOverride(nil)
	SetWrapupMaxTurnsOverride(func(string) (int, bool) { return 1, true })
	t.Cleanup(func() {
		SetWrapupOverride(prevWrapup)
		SetWrapupMaxTurnsOverride(prevTurns)
	})

	prov := &settlementScriptProvider{}
	w := NewWorker(prov, "test-model", t.TempDir(), nil, 0, 1, settlementProbeTool())
	reason, _, err := w.Execute(t.Context(), "work#1", task.ID, d.Assets(), ts, &db.Node{ID: intentID, Payload: raw}, passHooks{}, nil, nil, nil)
	if err != nil {
		t.Fatalf("Worker.Execute: %v", err)
	}
	if reason != harness.ReasonMaxTurns {
		t.Fatalf("terminal reason = %q, want %q", reason, harness.ReasonMaxTurns)
	}

	reqs := prov.requests()
	if len(reqs) != 2 {
		t.Fatalf("model requests = %d, want 2 (normal turn + settlement turn)", len(reqs))
	}
	tools0, _ := json.Marshal(reqs[0].Tools)
	tools1, _ := json.Marshal(reqs[1].Tools)
	if string(tools0) != string(tools1) {
		t.Fatalf("Tools changed between normal and settlement turn (len %d -> %d)", len(reqs[0].Tools), len(reqs[1].Tools))
	}
	hasBash := false
	for _, tool := range reqs[1].Tools {
		if tool.Name == "Bash" {
			hasBash = true
			break
		}
	}
	if !hasBash {
		t.Fatalf("Bash schema missing during settlement turn")
	}

	foundSettlement := false
	for _, m := range reqs[1].Messages {
		for _, b := range m.Content {
			if b.Type == llm.BlockText && strings.TrimSpace(b.Text) == strings.TrimSpace(settleWrapUpPrompt) {
				foundSettlement = true
			}
		}
	}
	if !foundSettlement {
		t.Fatalf("settlement turn request missing settlement prompt")
	}
}

// TestSettlementShimWithRealNOARefusesBash verifies end-to-end that when real
// NOA projection appends `<noa-ref .../>` tags to user messages (including the
// settlement prompt), settlementGuardProvider still normalizes the ref tag,
// arms settling, and settlementToolBlockHook refuses Bash while keeping
// req.Tools byte-identical.
func TestSettlementShimWithRealNOARefusesBash(t *testing.T) {
	for _, nonStreaming := range []bool{false, true} {
		name := "stream"
		if nonStreaming {
			name = "complete"
		}
		t.Run(name, func(t *testing.T) {
			var bashExecs atomic.Int32
			bashTool := actool.Build(actool.Spec{
				Name:        "Bash",
				Description: "test bash",
				Schema:      map[string]any{"type": "object", "properties": map[string]any{"command": map[string]any{"type": "string"}}},
				Permissions: func(context.Context, json.RawMessage, permission.Context) permission.Decision {
					return permission.Allowed()
				},
				Run: func(context.Context, json.RawMessage, *actool.ToolContext) (actool.Result, error) {
					bashExecs.Add(1)
					return actool.Text("ok"), nil
				},
			})

			settle := &harness.Settlement{
				Prompt:   "NOA_SETTLE_PROMPT: write back only, no commands.",
				MaxTurns: 2,
			}
			var settling atomic.Bool
			var reqMu sync.Mutex
			var reqs []llm.CompletionRequest
			var callNum atomic.Int32
			baseProv := &stopReasonProvider{
				fn: func(req llm.CompletionRequest) (llm.Message, string, error) {
					reqMu.Lock()
					reqs = append(reqs, req)
					reqMu.Unlock()
					switch callNum.Add(1) {
					case 1:
						return llm.Message{
							Role: llm.RoleAssistant,
							Content: []llm.ContentBlock{{
								Type:  llm.BlockToolUse,
								ID:    "t1",
								Name:  "Bash",
								Input: json.RawMessage(`{"command":"echo turn1"}`),
							}},
						}, "tool_use", nil
					case 2:
						// Settlement turn: attempt Bash; hook must refuse it.
						return llm.Message{
							Role: llm.RoleAssistant,
							Content: []llm.ContentBlock{{
								Type:  llm.BlockToolUse,
								ID:    "t2",
								Name:  "Bash",
								Input: json.RawMessage(`{"command":"echo forbidden"}`),
							}},
						}, "tool_use", nil
					default:
						return llm.Message{
							Role:    llm.RoleAssistant,
							Content: []llm.ContentBlock{llm.TextBlock("settled")},
						}, "end_turn", nil
					}
				},
			}

			opts := agentcore.Options{
				Provider:               wrapSettlementGuardProvider(baseProv, &settling, settle),
				SystemPrompt:           []string{"STATIC_SYS", "VOLATILE_LESSONS"},
				DynamicBoundary:        1,
				Tools:                  []actool.CoreTool{bashTool},
				PermissionMode:         permission.ModeBypass,
				MaxTurns:               1,
				Settlement:             settle,
				NonStreaming:           nonStreaming,
				DisableBackgroundTasks: true,
				Hooks:                  settlementToolBlockHook{settling: &settling},
			}
			enableNoa(&opts, func() bool { return true }, t.TempDir(), "noa-settle-"+name, nil)
			if opts.Compactor == nil {
				t.Fatalf("expected NOA compactor to be installed")
			}

			s := newSession(opts)
			defer s.Close()
			for _, err := range s.Prompt(t.Context(), "start task") {
				if err != nil {
					t.Fatalf("Prompt: %v", err)
				}
			}

			if !settling.Load() {
				t.Fatalf("settlement guard failed to arm under NOA ref-tagging")
			}
			if got := bashExecs.Load(); got != 1 {
				t.Fatalf("Bash executed %d times, want 1 (turn 1 allowed, settlement turn refused)", got)
			}
			reqMu.Lock()
			defer reqMu.Unlock()
			if len(reqs) < 3 {
				t.Fatalf("requests = %d, want >= 3", len(reqs))
			}
			// Confirm NOA actually attached a <noa-ref .../> tag to the settlement message.
			sawNoaRefOnSettle := false
			for _, m := range reqs[1].Messages {
				for _, b := range m.Content {
					if strings.Contains(b.Text, settle.Prompt) && strings.Contains(b.Text, "<noa-ref") {
						sawNoaRefOnSettle = true
					}
				}
			}
			if !sawNoaRefOnSettle {
				t.Fatalf("expected NOA to append <noa-ref> tag to settlement prompt")
			}
			// Confirm the refused Bash call returned the settlement refusal message.
			sawRefusal := false
			for _, m := range reqs[2].Messages {
				for _, b := range m.Content {
					if b.Type == llm.BlockToolResult && b.ToolUseID == "t2" {
						for _, c := range b.Content {
							if strings.Contains(c.Text, settlementToolBlockedMsg) {
								sawRefusal = true
							}
						}
					}
				}
			}
			if !sawRefusal {
				t.Fatalf("settlement turn Bash call was not refused with settlementToolBlockedMsg")
			}
		})
	}
}

func TestEnableNoaPreservesVolatileTailPastDynamicBoundary(t *testing.T) {
	opts := agentcore.Options{
		SystemPrompt:    []string{"STATIC_CORE", "STATIC_DEFERRED", "VOLATILE_RSI_NONCE_12345"},
		DynamicBoundary: 2,
	}
	enableNoa(&opts, func() bool { return true }, t.TempDir(), "noa-boundary-test", nil)

	fullSystem := append(append([]string(nil), opts.SystemPrompt...), opts.AppendSystemPrompt...)
	if opts.DynamicBoundary <= 2 || opts.DynamicBoundary >= len(fullSystem) {
		t.Fatalf("DynamicBoundary = %d for %d total segments; want NOA static inside boundary and volatile tail outside",
			opts.DynamicBoundary, len(fullSystem))
	}
	cached := strings.Join(fullSystem[:opts.DynamicBoundary], "\n")
	volatile := strings.Join(fullSystem[opts.DynamicBoundary:], "\n")
	if !strings.Contains(cached, "STATIC_CORE") || !strings.Contains(cached, "NOA TAGS") {
		t.Fatalf("cached prefix missing static/NOA content: %q", cached)
	}
	if strings.Contains(cached, "VOLATILE_RSI_NONCE_12345") {
		t.Fatalf("volatile RSI lesson leaked into cached prefix before DynamicBoundary")
	}
	if !strings.Contains(volatile, "VOLATILE_RSI_NONCE_12345") {
		t.Fatalf("volatile RSI lesson missing after DynamicBoundary: %q", volatile)
	}
}

// TestSettlementGuardArmsWithoutCompletedTurn covers a run whose live turns
// never completed cleanly (seenModel stays false): the settlement prompt Norma
// appended during this run must still arm the guard, because the request now
// carries more settlement-prompt turns than the run's first request did.
func TestSettlementGuardArmsWithoutCompletedTurn(t *testing.T) {
	var settling atomic.Bool
	errProv := &stopReasonProvider{
		fn: func(req llm.CompletionRequest) (llm.Message, string, error) {
			return llm.Message{}, "", fmt.Errorf("stream reset")
		},
	}
	p := wrapSettlementGuardProvider(errProv, &settling, &harness.Settlement{Prompt: settleWrapUpPrompt})
	tools := []llm.ToolSchema{{Name: "Bash"}}
	stream := func(msgs []llm.Message) {
		for _, err := range p.Stream(t.Context(), llm.CompletionRequest{Tools: tools, Messages: msgs}) {
			if err != nil {
				break
			}
		}
	}
	stream([]llm.Message{llm.UserText("launch")})
	if settling.Load() {
		t.Fatalf("first request armed settlement")
	}
	stream([]llm.Message{
		llm.UserText("launch"),
		{Role: llm.RoleAssistant, Content: []llm.ContentBlock{llm.TextBlock("working")}},
		llm.UserText(settleWrapUpPrompt),
	})
	if !settling.Load() {
		t.Fatalf("settlement prompt appended during this run did not arm the guard without a completed turn")
	}
}

// TestSettlementGuardResumedPromptDoesNotArmWithoutNewTurn keeps the resume
// protection: a transcript that already ends with the settlement prompt must
// not arm on a retry of the same request when no turn completed.
func TestSettlementGuardResumedPromptDoesNotArmWithoutNewTurn(t *testing.T) {
	var settling atomic.Bool
	errProv := &stopReasonProvider{
		fn: func(req llm.CompletionRequest) (llm.Message, string, error) {
			return llm.Message{}, "", fmt.Errorf("prompt is too long")
		},
	}
	p := wrapSettlementGuardProvider(errProv, &settling, &harness.Settlement{Prompt: settleWrapUpPrompt})
	resumed := []llm.Message{
		llm.UserText("launch"),
		{Role: llm.RoleAssistant, Content: []llm.ContentBlock{llm.TextBlock("prior work")}},
		llm.UserText(settleWrapUpPrompt),
	}
	for range 2 {
		for _, err := range p.Stream(t.Context(), llm.CompletionRequest{Tools: []llm.ToolSchema{{Name: "Bash"}}, Messages: resumed}) {
			if err != nil {
				break
			}
		}
	}
	if settling.Load() {
		t.Fatalf("resumed transcript ending in the settlement prompt armed the guard")
	}
}

// TestSettlementGuardMatchesWrappedPrompt arms when the wrap-up prompt arrives
// with a prefix or suffix in the same text block.
func TestSettlementGuardMatchesWrappedPrompt(t *testing.T) {
	for name, text := range map[string]string{
		"prefixed": "[reason: timeout]\n" + settleWrapUpPrompt,
		"suffixed": settleWrapUpPrompt + "\n\n(reminder: be brief)",
	} {
		t.Run(name, func(t *testing.T) {
			var settling atomic.Bool
			p := wrapSettlementGuardProvider(&captureReqProvider{}, &settling, &harness.Settlement{Prompt: settleWrapUpPrompt})
			tools := []llm.ToolSchema{{Name: "Bash"}}
			for range p.Stream(t.Context(), llm.CompletionRequest{Tools: tools, Messages: []llm.Message{llm.UserText("launch")}}) {
			}
			msgs := []llm.Message{
				llm.UserText("launch"),
				{Role: llm.RoleAssistant, Content: []llm.ContentBlock{llm.TextBlock("working")}},
				llm.UserText(text),
			}
			for range p.Stream(t.Context(), llm.CompletionRequest{Tools: tools, Messages: msgs}) {
			}
			if !settling.Load() {
				t.Fatalf("wrapped settlement prompt (%s) did not arm the guard", name)
			}
		})
	}
}
