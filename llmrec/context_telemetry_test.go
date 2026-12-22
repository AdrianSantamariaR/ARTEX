package llmrec

import (
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"iter"
	"os"
	"testing"
	"time"

	"github.com/Autumn-27/artex/db"
	"github.com/Autumn-27/norma/llm"
	"github.com/Autumn-27/norma/transcript"
)

type syntheticTelemetryProvider struct {
	usage      llm.Usage
	streamErr  error
	completeEr error
}

func (p syntheticTelemetryProvider) Stream(context.Context, llm.CompletionRequest) iter.Seq2[llm.StreamEvent, error] {
	return func(yield func(llm.StreamEvent, error) bool) {
		if !yield(llm.StreamEvent{Type: llm.SEMessageStart, Usage: llm.Usage{
			InputTokens:      p.usage.InputTokens,
			CacheReadTokens:  p.usage.CacheReadTokens,
			CacheWriteTokens: p.usage.CacheWriteTokens,
		}}, nil) {
			return
		}
		if p.streamErr != nil {
			yield(llm.StreamEvent{}, p.streamErr)
			return
		}
		if !yield(llm.StreamEvent{Type: llm.SETextDelta, Text: "ok"}, nil) {
			return
		}
		yield(llm.StreamEvent{
			Type:       llm.SEMessageDelta,
			StopReason: "end_turn",
			Usage:      llm.Usage{OutputTokens: p.usage.OutputTokens},
		}, nil)
	}
}

func (p syntheticTelemetryProvider) Complete(context.Context, llm.CompletionRequest) (llm.Message, string, llm.Usage, error) {
	if p.completeEr != nil {
		return llm.Message{}, "", p.usage, p.completeEr
	}
	return llm.Message{Role: llm.RoleAssistant, Content: []llm.ContentBlock{llm.TextBlock("done")}}, "end_turn", p.usage, nil
}

func TestMeasureContextExactSizesAndBoundaryModes(t *testing.T) {
	tools := []llm.ToolSchema{
		{
			Name:        "Bash",
			Description: "Run shell command",
			InputSchema: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"command": map[string]any{"type": "string"},
				},
			},
		},
		{
			Name:        "record_fact",
			Description: "Store a verified fact",
			InputSchema: map[string]any{"type": "object"},
		},
	}
	wantToolsBytes, err := json.Marshal(tools)
	if err != nil {
		t.Fatal(err)
	}

	msgUser1 := llm.UserText("first user prompt")
	msgAsst := llm.Message{
		Role: llm.RoleAssistant,
		Content: []llm.ContentBlock{
			{Type: llm.BlockToolUse, ID: "call_1", Name: "Bash", Input: json.RawMessage(`{"command":"id"}`)},
		},
	}
	toolResBlock := llm.ToolResultText("call_1", "uid=0(root) gid=0(root)", false)
	msgUser2 := llm.Message{
		Role:    llm.RoleUser,
		Content: []llm.ContentBlock{toolResBlock},
	}
	msgOther := llm.Message{
		Role:    llm.Role("tool"),
		Content: []llm.ContentBlock{llm.TextBlock("other role text")},
	}

	mustLen := func(v any) int64 {
		b, err := json.Marshal(v)
		if err != nil {
			t.Fatal(err)
		}
		return int64(len(b))
	}

	// Case 1: DynamicBoundary == 0 -> all system segments as single static block (joined with "\n\n").
	reqNoSplit := llm.CompletionRequest{
		System:          []string{"STATIC_ONE", "STATIC_TWO"},
		DynamicBoundary: 0,
		Tools:           tools,
		Messages:        []llm.Message{msgUser1, msgAsst, msgUser2, msgOther},
	}
	got1 := MeasureContext(reqNoSplit)
	if got1.SystemStaticBytes != int64(len("STATIC_ONE\n\nSTATIC_TWO")) || got1.SystemDynamicBytes != 0 {
		t.Fatalf("DynamicBoundary=0 system = (%d, %d), want (%d, 0)", got1.SystemStaticBytes, got1.SystemDynamicBytes, len("STATIC_ONE\n\nSTATIC_TWO"))
	}
	if got1.ToolCount != 2 || got1.ToolsBytes != int64(len(wantToolsBytes)) {
		t.Fatalf("tools = (count=%d, bytes=%d), want (2, %d)", got1.ToolCount, got1.ToolsBytes, len(wantToolsBytes))
	}
	wantUser := mustLen(msgUser1) + mustLen(msgUser2)
	wantAsst := mustLen(msgAsst)
	wantOther := mustLen(msgOther)
	wantToolRes := mustLen(toolResBlock)
	if got1.MessageCount != 4 ||
		got1.MessagesUserBytes != wantUser ||
		got1.MessagesAssistantBytes != wantAsst ||
		got1.MessagesOtherBytes != wantOther ||
		got1.ToolResultBytes != wantToolRes ||
		got1.LastMessageBytes != wantOther {
		t.Fatalf("messages = %+v, want count=4 user=%d asst=%d other=%d toolRes=%d last=%d",
			got1, wantUser, wantAsst, wantOther, wantToolRes, wantOther)
	}

	// Case 2: 0 < DynamicBoundary < len(System) -> split at boundary.
	reqSplit := llm.CompletionRequest{
		System:          []string{"AAA", "BBBB", "CCCCC", "DD"},
		DynamicBoundary: 2,
	}
	got2 := MeasureContext(reqSplit)
	if got2.SystemStaticBytes != int64(len("AAA\n\nBBBB")) || got2.SystemDynamicBytes != int64(len("CCCCC\n\nDD")) {
		t.Fatalf("DynamicBoundary=2 system = (%d, %d), want (%d, %d)",
			got2.SystemStaticBytes, got2.SystemDynamicBytes, len("AAA\n\nBBBB"), len("CCCCC\n\nDD"))
	}

	// Case 3: DynamicBoundary >= len(System) -> whole prompt static, dynamic == 0.
	reqAllStatic := llm.CompletionRequest{
		System:          []string{"AAA", "BBBB"},
		DynamicBoundary: 5,
	}
	got3 := MeasureContext(reqAllStatic)
	if got3.SystemStaticBytes != int64(len("AAA\n\nBBBB")) || got3.SystemDynamicBytes != 0 {
		t.Fatalf("DynamicBoundary=5 system = (%d, %d), want (%d, 0)",
			got3.SystemStaticBytes, got3.SystemDynamicBytes, len("AAA\n\nBBBB"))
	}

	// Case 4: whitespace-padded and empty segments match norma's llm.joinSystem
	// (strings.TrimSpace per segment, drop empty, join remaining with "\n\n").
	for _, tc := range []struct {
		name     string
		segs     []string
		boundary int
		wantStat int64
		wantDyn  int64
	}{
		{
			name:     "padded and empty unsplit",
			segs:     []string{"  STATIC  ", "", "\n", "TAIL\n\n"},
			boundary: 0,
			wantStat: int64(len("STATIC\n\nTAIL")),
			wantDyn:  0,
		},
		{
			name:     "padded split at boundary 2",
			segs:     []string{" A ", " B ", " C "},
			boundary: 2,
			wantStat: int64(len("A\n\nB")),
			wantDyn:  int64(len("C")),
		},
		{
			name:     "only empty and whitespace",
			segs:     []string{"", "   "},
			boundary: 1,
			wantStat: 0,
			wantDyn:  0,
		},
		{
			name:     "empty segments around boundary",
			segs:     []string{"  ", "HEAD ", "", "\t\n", " TAIL"},
			boundary: 2,
			wantStat: int64(len("HEAD")),
			wantDyn:  int64(len("TAIL")),
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got := MeasureContext(llm.CompletionRequest{System: tc.segs, DynamicBoundary: tc.boundary})
			if got.SystemStaticBytes != tc.wantStat || got.SystemDynamicBytes != tc.wantDyn {
				t.Fatalf("MeasureContext(%q, b=%d) = (%d, %d), want (%d, %d)",
					tc.segs, tc.boundary, got.SystemStaticBytes, got.SystemDynamicBytes, tc.wantStat, tc.wantDyn)
			}
		})
	}
}

func TestContextTelemetryFlagOffAndOnPostgres(t *testing.T) {
	dsn := os.Getenv("ARTEX_PG_DSN")
	if dsn == "" {
		t.Skip("ARTEX_PG_DSN not set")
	}
	pg, err := db.Open(dsn)
	if err != nil {
		db.SkipPGUnavailable(t, err)
	}
	defer pg.Close()

	stamp := time.Now().UnixNano()
	taskOff := fmt.Sprintf("ctx-off-%d", stamp)
	taskOn := fmt.Sprintf("ctx-on-%d", stamp)
	t.Cleanup(func() {
		_, _ = pg.Exec(`DELETE FROM llm_context WHERE task_id IN ($1,$2)`, taskOff, taskOn)
		_, _ = pg.Exec(`DELETE FROM llm_usage WHERE task_id IN ($1,$2)`, taskOff, taskOn)
		_, _ = pg.Exec(`DELETE FROM llm_records WHERE task_id IN ($1,$2)`, taskOff, taskOn)
	})

	sentinelPrompt := "SECRET_PROMPT_SENTINEL_NEVER_STORE"
	sentinelMsg := "SECRET_USER_MSG_SENTINEL_NEVER_STORE"
	req := llm.CompletionRequest{
		System:          []string{sentinelPrompt, "DYNAMIC_TAIL"},
		DynamicBoundary: 1,
		Tools: []llm.ToolSchema{
			{Name: "Bash", Description: "SECRET_TOOL_DESC", InputSchema: map[string]any{"type": "object"}},
		},
		Messages: []llm.Message{
			llm.UserText(sentinelMsg),
		},
	}
	wantMetrics := MeasureContext(req)
	wantUsage := llm.Usage{InputTokens: 1200, OutputTokens: 150, CacheReadTokens: 800, CacheWriteTokens: 100}

	// 0. Default is ON: unset means enabled, only an explicit falsy value disables.
	t.Setenv(ContextTelemetryEnv, "")
	if !ContextTelemetryEnabled() {
		t.Fatal("expected telemetry enabled by default when env unset")
	}
	t.Setenv(ContextTelemetryEnv, "off")
	if ContextTelemetryEnabled() {
		t.Fatal("expected telemetry disabled when ARTEX_CONTEXT_TELEMETRY=off")
	}

	// 1. Flag OFF explicitly: zero rows in llm_context on both Stream and Complete,
	// identical behavior regardless of recordBodies.
	t.Setenv(ContextTelemetryEnv, "0")
	if ContextTelemetryEnabled() {
		t.Fatal("expected telemetry disabled when ARTEX_CONTEXT_TELEMETRY=0")
	}
	recOff := Wrap(syntheticTelemetryProvider{usage: wantUsage}, pg, "claude-test", "prof-a", "", "", func() bool { return false })
	ctxOff := transcript.WithSessionID(WithTaskID(context.Background(), taskOff), "exp1-worker-i1")
	var streamText string
	for ev, err := range recOff.Stream(ctxOff, req) {
		if err != nil {
			t.Fatal(err)
		}
		if ev.Type == llm.SETextDelta {
			streamText += ev.Text
		}
	}
	if streamText != "ok" {
		t.Fatalf("flag-off stream text = %q, want ok", streamText)
	}
	msgOff, stopOff, usageOff, err := recOff.Complete(ctxOff, req)
	if err != nil || msgOff.Text() != "done" || stopOff != "end_turn" || usageOff != wantUsage {
		t.Fatalf("flag-off Complete = (%q, %q, %+v, %v)", msgOff.Text(), stopOff, usageOff, err)
	}
	var offCount int
	if err := pg.QueryRow(`SELECT COUNT(*) FROM llm_context WHERE task_id=$1`, taskOff).Scan(&offCount); err != nil {
		t.Fatal(err)
	}
	if offCount != 0 {
		t.Fatalf("flag-off wrote %d rows to llm_context, want 0", offCount)
	}

	// 2. Flag ON with recordBodies=FALSE: rows ARE written on Stream (ok + error)
	// and Complete, with exact byte sizes and zero llm_records rows.
	t.Setenv(ContextTelemetryEnv, "1")
	if !ContextTelemetryEnabled() {
		t.Fatal("expected telemetry enabled when ARTEX_CONTEXT_TELEMETRY=1")
	}
	recOn := Wrap(syntheticTelemetryProvider{usage: wantUsage}, pg, "claude-test", "prof-a", "", "", func() bool { return false })
	ctxOn := transcript.WithSessionID(WithTaskID(context.Background(), taskOn), "exp2-planner")
	for _, err := range recOn.Stream(ctxOn, req) {
		if err != nil {
			t.Fatal(err)
		}
	}
	if _, _, _, err := recOn.Complete(ctxOn, req); err != nil {
		t.Fatal(err)
	}
	// Error path also records status='error'.
	recErr := Wrap(syntheticTelemetryProvider{usage: llm.Usage{InputTokens: 400}, streamErr: errors.New("upstream 500")}, pg, "claude-test", "prof-a", "", "", func() bool { return false })
	for _, err := range recErr.Stream(ctxOn, req) {
		if err != nil {
			break
		}
	}

	var recBodiesCount int
	if err := pg.QueryRow(`SELECT COUNT(*) FROM llm_records WHERE task_id=$1`, taskOn).Scan(&recBodiesCount); err != nil {
		t.Fatal(err)
	}
	if recBodiesCount != 0 {
		t.Fatalf("llm_records count = %d with recordBodies=false, want 0", recBodiesCount)
	}

	rows, err := pg.Query(`
SELECT worker, model, profile, tool_count, message_count,
       system_static_bytes, system_dynamic_bytes, tools_bytes,
       messages_user_bytes, messages_assistant_bytes, messages_other_bytes,
       tool_result_bytes, last_message_bytes,
       input_tokens, output_tokens, cache_read, cache_write, status,
       session_id, intent_id, call_kind, prefix_hash
FROM llm_context WHERE task_id=$1 ORDER BY id`, taskOn)
	if err != nil {
		t.Fatal(err)
	}
	defer rows.Close()
	var got []db.LLMContext
	for rows.Next() {
		var c db.LLMContext
		if err := rows.Scan(
			&c.Worker, &c.Model, &c.Profile, &c.ToolCount, &c.MessageCount,
			&c.SystemStaticBytes, &c.SystemDynamicBytes, &c.ToolsBytes,
			&c.MessagesUserBytes, &c.MessagesAssistantBytes, &c.MessagesOtherBytes,
			&c.ToolResultBytes, &c.LastMessageBytes,
			&c.InputTokens, &c.OutputTokens, &c.CacheRead, &c.CacheWrite, &c.Status,
			&c.SessionID, &c.IntentID, &c.CallKind, &c.PrefixHash,
		); err != nil {
			t.Fatal(err)
		}
		got = append(got, c)
	}
	if len(got) != 3 {
		t.Fatalf("llm_context rows = %d, want 3 (stream ok, complete ok, stream error)", len(got))
	}
	for i, c := range got {
		if c.Worker != "planner" || c.Model != "claude-test" || c.Profile != "prof-a" ||
			c.SessionID != "exp2-planner" || c.IntentID != nil || c.CallKind != "main" ||
			c.PrefixHash != wantMetrics.PrefixHash || len(c.PrefixHash) != 16 ||
			c.ToolCount != wantMetrics.ToolCount || c.MessageCount != wantMetrics.MessageCount ||
			c.SystemStaticBytes != wantMetrics.SystemStaticBytes ||
			c.SystemDynamicBytes != wantMetrics.SystemDynamicBytes ||
			c.ToolsBytes != wantMetrics.ToolsBytes ||
			c.MessagesUserBytes != wantMetrics.MessagesUserBytes ||
			c.MessagesAssistantBytes != wantMetrics.MessagesAssistantBytes ||
			c.MessagesOtherBytes != wantMetrics.MessagesOtherBytes ||
			c.ToolResultBytes != wantMetrics.ToolResultBytes ||
			c.LastMessageBytes != wantMetrics.LastMessageBytes {
			t.Fatalf("row %d metrics = %+v, want %+v", i, c, wantMetrics)
		}
	}
	if got[0].Status != "ok" || got[0].InputTokens != 1200 || got[0].CacheRead != 800 || got[0].CacheWrite != 100 ||
		got[1].Status != "ok" || got[1].OutputTokens != 150 ||
		got[2].Status != "error" || got[2].InputTokens != 400 {
		t.Fatalf("unexpected usage/status rows: %+v", got)
	}

	// Verify schema contains zero content columns and stored rows hold none of the sentinels.
	var textCols int
	if err := pg.QueryRow(`SELECT COUNT(*) FROM information_schema.columns WHERE table_name='llm_context' AND column_name ~ '(body|content|prompt|text|raw|message$)'`).Scan(&textCols); err != nil || textCols != 0 {
		t.Fatalf("unexpected content-like columns in llm_context: count=%d err=%v", textCols, err)
	}
	var serializedRows string
	if err := pg.QueryRow(`SELECT COALESCE(string_agg(row_to_json(t)::text, ''), '') FROM llm_context t WHERE task_id=$1`, taskOn).Scan(&serializedRows); err != nil {
		t.Fatal(err)
	}
	for _, secret := range []string{sentinelPrompt, sentinelMsg, "SECRET_TOOL_DESC", "DYNAMIC_TAIL"} {
		if containsSubstr(serializedRows, secret) {
			t.Fatalf("llm_context leaked request content %q", secret)
		}
	}
}

func TestMeasureContextPrefixHashDeterministicAndContentSensitive(t *testing.T) {
	toolsA := []llm.ToolSchema{
		{
			Name:        "Bash",
			Description: "Run shell command",
			InputSchema: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"command": map[string]any{"type": "string"},
					"timeout": map[string]any{"type": "integer"},
				},
			},
		},
	}
	toolsB := []llm.ToolSchema{
		{
			Name:        "Bash",
			Description: "Run shell command",
			InputSchema: map[string]any{"type": "object"},
		},
	}

	// DynamicBoundary=4 covers the first 4 slice elements ("  STATIC_ONE \n",
	// "", "   ", "STATIC_TWO") and leaves "\nDYNAMIC_TAIL\t" after the boundary.
	system := []string{"  STATIC_ONE \n", "", "   ", "STATIC_TWO", "\nDYNAMIC_TAIL\t"}
	reqBase := llm.CompletionRequest{
		System:          system,
		DynamicBoundary: 4,
		Tools:           toolsA,
	}

	// Independently compute the expected hash: trimmed/joined static system
	// (before DynamicBoundary) + NUL + canonical json.Marshal(tools).
	h := sha256.New()
	h.Write([]byte("STATIC_ONE\n\nSTATIC_TWO"))
	h.Write([]byte{0})
	toolsJSON, err := json.Marshal(toolsA)
	if err != nil {
		t.Fatal(err)
	}
	h.Write(toolsJSON)
	want := fmt.Sprintf("%x", h.Sum(nil)[:8])

	m1 := MeasureContext(reqBase)
	if len(m1.PrefixHash) != 16 {
		t.Fatalf("PrefixHash = %q, want 16 hex chars", m1.PrefixHash)
	}
	if m1.PrefixHash != want {
		t.Fatalf("PrefixHash = %q, want %q", m1.PrefixHash, want)
	}

	// Changing only the volatile post-boundary suffix (e.g. per-run nonce
	// lessons) must NOT change PrefixHash.
	reqDynamicChanged := reqBase
	reqDynamicChanged.System = []string{"  STATIC_ONE \n", "", "   ", "STATIC_TWO", "DIFFERENT_DYNAMIC_NONCE_TAIL"}
	if m := MeasureContext(reqDynamicChanged); m.PrefixHash != m1.PrefixHash {
		t.Fatalf("PrefixHash changed when only post-boundary dynamic suffix changed: %q -> %q", m1.PrefixHash, m.PrefixHash)
	}

	// Growing messages must not change the prefix hash.
	reqGrown := reqBase
	reqGrown.Messages = []llm.Message{
		llm.UserText("first"),
		{Role: llm.RoleAssistant, Content: []llm.ContentBlock{llm.TextBlock("answer")}},
		llm.UserText("follow-up that keeps growing the conversation"),
	}
	if m2 := MeasureContext(reqGrown); m2.PrefixHash != m1.PrefixHash {
		t.Fatalf("PrefixHash changed with messages: %q -> %q", m1.PrefixHash, m2.PrefixHash)
	}

	// When DynamicBoundary == 0, the whole system is treated as static, matching
	// MeasureContext's split semantics.
	reqEquivalent := llm.CompletionRequest{
		System:          []string{"STATIC_ONE", "", " STATIC_TWO "},
		DynamicBoundary: 0,
		Tools:           toolsA,
	}
	if m := MeasureContext(reqEquivalent); m.PrefixHash != m1.PrefixHash {
		t.Fatalf("equivalent system hash = %q, want %q", m.PrefixHash, m1.PrefixHash)
	}

	// Changing system content changes the hash.
	reqSystemChanged := reqBase
	reqSystemChanged.System = []string{"STATIC_ONE_CHANGED", "STATIC_TWO", "DYNAMIC_TAIL"}
	if m := MeasureContext(reqSystemChanged); m.PrefixHash == m1.PrefixHash {
		t.Fatalf("PrefixHash unchanged after system change: %q", m.PrefixHash)
	}
	// Reordering system segments changes the hash.
	reqSystemReordered := reqBase
	reqSystemReordered.System = []string{"STATIC_TWO", "STATIC_ONE", "DYNAMIC_TAIL"}
	if m := MeasureContext(reqSystemReordered); m.PrefixHash == m1.PrefixHash {
		t.Fatalf("PrefixHash unchanged after system reorder: %q", m.PrefixHash)
	}

	// Changing tools changes the hash.
	reqToolsChanged := reqBase
	reqToolsChanged.Tools = toolsB
	if m := MeasureContext(reqToolsChanged); m.PrefixHash == m1.PrefixHash {
		t.Fatalf("PrefixHash unchanged after tools change: %q", m.PrefixHash)
	}
	// Adding/removing tools changes the hash.
	reqNoTools := reqBase
	reqNoTools.Tools = nil
	if m := MeasureContext(reqNoTools); m.PrefixHash == m1.PrefixHash {
		t.Fatalf("PrefixHash unchanged after removing tools: %q", m.PrefixHash)
	}
	// Determinism: same request measured twice yields the same hash.
	if m := MeasureContext(reqBase); m.PrefixHash != m1.PrefixHash {
		t.Fatalf("PrefixHash is not deterministic: %q vs %q", m.PrefixHash, m1.PrefixHash)
	}
}

func TestIntentIDFromSessionID(t *testing.T) {
	i64 := func(v int64) *int64 { return &v }
	cases := []struct {
		sid  string
		want *int64
	}{
		{"exp1-worker-i3", i64(3)},
		{"exp12-worker-i34", i64(34)},
		{"exp0-worker-i0", i64(0)},
		{" exp7-worker-i9 ", i64(9)},
		{"exp1-planner", nil},
		{"exp1-compactor", nil},
		{"exp1-goals", nil},
		{"conv-12", nil},
		{"", nil},
		{"exp-worker-i3", nil},
		{"exp1-worker", nil},
		{"exp1-worker-i", nil},
		{"exp1-worker-ix", nil},
		{"exp1-worker-i-3", nil},
		{"exp1-worker-i3-extra", nil},
		{"exp1-worker-i3x", nil},
		{"exp1_worker_i3", nil},
		{"exp1-worker-i+3", nil},
		{"worker-i3", nil},
		{"exp999999999999999999999999-worker-i3", nil},
		{"exp1-worker-i999999999999999999999999", nil},
	}
	for _, tc := range cases {
		got := intentIDFromSessionID(tc.sid)
		switch {
		case tc.want == nil && got != nil:
			t.Errorf("intentIDFromSessionID(%q) = %d, want nil", tc.sid, *got)
		case tc.want != nil && got == nil:
			t.Errorf("intentIDFromSessionID(%q) = nil, want %d", tc.sid, *tc.want)
		case tc.want != nil && got != nil && *got != *tc.want:
			t.Errorf("intentIDFromSessionID(%q) = %d, want %d", tc.sid, *got, *tc.want)
		}
	}
}

func TestContextCallKindClassification(t *testing.T) {
	tools := []llm.ToolSchema{{Name: "Bash"}}
	cases := []struct {
		worker    string
		sessionID string
		tools     []llm.ToolSchema
		want      string
	}{
		{"compactor", "exp1-compactor", nil, "compactor"},
		{"compactor", "exp1-compactor", tools, "compactor"},
		{"worker", "exp1-worker-i1", nil, "summary"},
		{"planner", "exp1-planner", nil, "summary"},
		{"main", "exp1-main", nil, "summary"},
		{"chat", "conv-42", nil, "summary"},
		{"", "conv-42", nil, "summary"},
		{"", "conv-42", tools, "main"},
		{" worker ", "exp1-worker-i1", nil, "summary"},
		{"worker", "exp1-worker-i1", tools, "main"},
		{"planner", "exp1-planner", tools, "main"},
		{"main", "exp1-main", tools, "main"},
		{"chat", "conv-42", tools, "main"},
		{"judge", "", nil, "main"},
		{"judge", "", tools, "main"},
		{"", "", nil, "main"},
		{"", "", tools, "main"},
	}
	for _, tc := range cases {
		if got := contextCallKind(tc.worker, tc.sessionID, tc.tools); got != tc.want {
			t.Errorf("contextCallKind(%q, %q, tools=%d) = %q, want %q", tc.worker, tc.sessionID, len(tc.tools), got, tc.want)
		}
	}
}

func TestCallKindExplicitOverride(t *testing.T) {
	if got := CallKindFrom(nil); got != "" {
		t.Fatalf("CallKindFrom(nil) = %q, want empty", got)
	}
	base := context.Background()
	if got := CallKindFrom(base); got != "" {
		t.Fatalf("CallKindFrom(background) = %q, want empty", got)
	}
	if got := WithCallKind(base, "   "); CallKindFrom(got) != "" {
		t.Fatalf("blank WithCallKind set an override: %q", CallKindFrom(got))
	}
	ctx := WithCallKind(base, "  summary  ")
	if got := CallKindFrom(ctx); got != "summary" {
		t.Fatalf("CallKindFrom(WithCallKind summary) = %q, want summary", got)
	}
	// Explicit call kind and worker lane overrides are independent.
	ctx2 := WithWorker(WithCallKind(base, "summary"), "judge")
	if got := CallKindFrom(ctx2); got != "summary" {
		t.Fatalf("CallKindFrom after WithWorker = %q, want summary", got)
	}
	if got := workerFrom(ctx2); got != "judge" {
		t.Fatalf("workerFrom after WithCallKind = %q, want judge", got)
	}

	tools := []llm.ToolSchema{{Name: "Bash"}}
	// Heuristic would classify a tool-bearing worker call as "main"; the explicit
	// override wins even when len(req.Tools) > 0.
	if got := callKindFor(base, "worker", "exp1-worker-i1", tools); got != "main" {
		t.Fatalf("callKindFor without override = %q, want main", got)
	}
	if got := callKindFor(ctx, "worker", "exp1-worker-i1", tools); got != "summary" {
		t.Fatalf("callKindFor with summary override = %q, want summary", got)
	}
	if got := callKindFor(base, "worker", "exp1-worker-i1", nil); got != "summary" {
		t.Fatalf("callKindFor tool-less fallback = %q, want summary", got)
	}
	// A tool-less judge call inheriting a chat conv-* session ID must stay "main",
	// not be misclassified as a chat summary.
	if got := callKindFor(base, "judge", "conv-42", nil); got != "main" {
		t.Fatalf("callKindFor judge on conv-42 = %q, want main", got)
	}
	if got := callKindFor(base, "", "conv-42", nil); got != "summary" {
		t.Fatalf("callKindFor empty worker on conv-42 = %q, want summary", got)
	}
}

func TestMeasureContextPrefixHashNilVsEmptyTools(t *testing.T) {
	reqNil := llm.CompletionRequest{
		System:          []string{"STATIC"},
		DynamicBoundary: 1,
		Tools:           nil,
		Messages:        []llm.Message{llm.UserText("hi")},
	}
	reqEmpty := reqNil
	reqEmpty.Tools = []llm.ToolSchema{}
	mNil := MeasureContext(reqNil)
	mEmpty := MeasureContext(reqEmpty)
	if mNil.PrefixHash != mEmpty.PrefixHash {
		t.Fatalf("PrefixHash differs between nil and empty Tools: %q vs %q", mNil.PrefixHash, mEmpty.PrefixHash)
	}
	if mNil.ToolCount != 0 || mEmpty.ToolCount != 0 || mNil.ToolsBytes != 0 || mEmpty.ToolsBytes != 0 {
		t.Fatalf("tool metrics differ: nil=%+v empty=%+v", mNil, mEmpty)
	}
}

func containsSubstr(s, sub string) bool {
	for i := 0; i+len(sub) <= len(s); i++ {
		if s[i:i+len(sub)] == sub {
			return true
		}
	}
	return false
}
