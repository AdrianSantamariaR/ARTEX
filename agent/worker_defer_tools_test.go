package agent

import (
	"context"
	"encoding/json"
	"fmt"
	"iter"
	"slices"
	"strings"
	"sync"
	"testing"

	"github.com/Autumn-27/norma/agentcore"
	"github.com/Autumn-27/norma/llm"
	"github.com/Autumn-27/norma/permission"
	actool "github.com/Autumn-27/norma/tool"
)

func deferTestTool(name string) actool.CoreTool {
	return actool.Build(actool.Spec{
		Name:        name,
		Description: "test tool " + name,
		Schema:      map[string]any{"type": "object", "properties": map[string]any{}},
		Permissions: func(context.Context, json.RawMessage, permission.Context) permission.Decision {
			return permission.Allowed()
		},
		Run: func(context.Context, json.RawMessage, *actool.ToolContext) (actool.Result, error) {
			return actool.Text(name), nil
		},
	})
}

func TestDeferRareWorkerToolsMergesSortsDedupesAndUnlocks(t *testing.T) {
	existingDeferred := []string{"mcp__z__tool", "knowledge_lookup", "mcp__a__tool"}
	existingGlobal := []string{"mcp__z__tool", "knowledge_lookup"}
	deferredSnapshot := append([]string(nil), existingDeferred...)
	globalSnapshot := append([]string(nil), existingGlobal...)

	unlock := actool.NewUnlockSet("mcp__z__tool")
	def := DeferredInfo{
		Deferred:    existingDeferred,
		GlobalNames: existingGlobal,
		Unlock:      unlock,
	}
	tools := []actool.CoreTool{
		deferTestTool("Bash"),
		deferTestTool("knowledge_lookup"),
		deferTestTool("ingest_bbot"),
		deferTestTool("ingest_bbot"), // duplicate tool entry
		deferTestTool("record_fact"),
		deferTestTool("report_finding"),
	}

	got := deferRareWorkerTools(tools, def)

	wantDeferred := []string{"ingest_bbot", "knowledge_lookup", "mcp__a__tool", "mcp__z__tool"}
	wantGlobal := []string{"ingest_bbot", "knowledge_lookup", "mcp__z__tool"}
	if !slices.Equal(got.Deferred, wantDeferred) {
		t.Fatalf("Deferred = %v, want %v", got.Deferred, wantDeferred)
	}
	if !slices.Equal(got.GlobalNames, wantGlobal) {
		t.Fatalf("GlobalNames = %v, want %v", got.GlobalNames, wantGlobal)
	}
	if !slices.Equal(existingDeferred, deferredSnapshot) {
		t.Fatalf("caller Deferred slice mutated: got %v, want %v", existingDeferred, deferredSnapshot)
	}
	if !slices.Equal(existingGlobal, globalSnapshot) {
		t.Fatalf("caller GlobalNames slice mutated: got %v, want %v", existingGlobal, globalSnapshot)
	}
	if got.Unlock != unlock {
		t.Fatal("Unlock pointer changed")
	}
	for _, name := range []string{"ingest_bbot", "knowledge_lookup", "mcp__z__tool"} {
		if !unlock.Has(name) {
			t.Errorf("UnlockSet does not allow %q", name)
		}
	}
	for _, core := range []string{"Bash", "record_fact", "report_finding"} {
		if slices.Contains(got.Deferred, core) || slices.Contains(got.GlobalNames, core) {
			t.Errorf("core tool %q was deferred", core)
		}
	}
}

func TestDeferRareWorkerToolsNilUnlockAndCoreOnly(t *testing.T) {
	def := DeferredInfo{Unlock: nil}
	got := deferRareWorkerTools([]actool.CoreTool{
		deferTestTool("ingest_scan_output"),
		deferTestTool("ingest_bbot"),
	}, def)
	if got.Unlock != nil {
		t.Fatal("Unlock should remain nil so Norma seeds an all-unlocked set")
	}
	want := []string{"ingest_bbot", "ingest_scan_output"}
	if !slices.Equal(got.Deferred, want) || !slices.Equal(got.GlobalNames, want) {
		t.Fatalf("Deferred=%v GlobalNames=%v, want %v", got.Deferred, got.GlobalNames, want)
	}

	coreOnly := []actool.CoreTool{
		deferTestTool("Bash"),
		deferTestTool("record_fact"),
		deferTestTool("report_finding"),
		deferTestTool("insert_assets"),
		deferTestTool("list_findings"),
		deferTestTool("task_brief"),
		deferTestTool("node_detail"),
		deferTestTool("lease_status"),
		// Workers call the trace tools often: a deferred schema costs an extra turn.
		deferTestTool("get_worker_trace"),
		deferTestTool("search_all_worker_traces"),
	}
	base := DeferredInfo{
		Deferred:    []string{"mcp__existing__tool"},
		GlobalNames: []string{"mcp__existing__tool"},
	}
	if unchanged := deferRareWorkerTools(coreOnly, base); !slices.Equal(unchanged.Deferred, base.Deferred) ||
		!slices.Equal(unchanged.GlobalNames, base.GlobalNames) {
		t.Fatalf("core-only tools changed DeferredInfo: %+v", unchanged)
	}
}

func TestDeferRareWorkerToolsEnvToggle(t *testing.T) {
	tools := []actool.CoreTool{deferTestTool("ingest_android_surface"), deferTestTool("Bash")}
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
		{" FALSE ", false},
		{"off", false},
		{" No ", false},
	} {
		t.Run("val="+tc.val, func(t *testing.T) {
			t.Setenv(DeferRareToolsEnv, tc.val)
			if got := deferRareToolsEnabled(); got != tc.want {
				t.Fatalf("deferRareToolsEnabled(%q) = %v, want %v", tc.val, got, tc.want)
			}
			base := DeferredInfo{Deferred: []string{"mcp__existing__tool"}, GlobalNames: []string{"mcp__existing__tool"}}
			got := deferRareWorkerTools(tools, base)
			hasRare := slices.Contains(got.Deferred, "ingest_android_surface")
			if hasRare != tc.want {
				t.Fatalf("deferred has rare=%v, want %v (Deferred=%v)", hasRare, tc.want, got.Deferred)
			}
			if !tc.want && (!slices.Equal(got.Deferred, base.Deferred) || !slices.Equal(got.GlobalNames, base.GlobalNames)) {
				t.Fatalf("disabled toggle changed DeferredInfo: %+v", got)
			}
		})
	}
}

type deferralToolCallProvider struct {
	mu       sync.Mutex
	reqs     []llm.CompletionRequest
	calls    int
	toolName string
	params   string
}

func (p *deferralToolCallProvider) begin(req llm.CompletionRequest) (int, bool) {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.reqs = append(p.reqs, req)
	p.calls++
	return p.calls, p.calls == 1 && p.toolName != ""
}

func (p *deferralToolCallProvider) Stream(_ context.Context, req llm.CompletionRequest) iter.Seq2[llm.StreamEvent, error] {
	call, useTool := p.begin(req)
	toolName, params := p.toolName, p.params
	return func(yield func(llm.StreamEvent, error) bool) {
		if useTool {
			if !yield(llm.StreamEvent{Type: llm.SEToolUseStart, ToolID: "call-1", ToolName: actool.ExecuteExtraToolName}, nil) {
				return
			}
			input := fmt.Sprintf(`{"tool_name":%q,"params":%s}`, toolName, params)
			if !yield(llm.StreamEvent{Type: llm.SEToolInputJSON, Text: input}, nil) {
				return
			}
			yield(llm.StreamEvent{Type: llm.SEMessageDelta, StopReason: "tool_use"}, nil)
			return
		}
		_ = call
		if !yield(llm.StreamEvent{Type: llm.SETextDelta, Text: "done"}, nil) {
			return
		}
		yield(llm.StreamEvent{Type: llm.SEMessageDelta, StopReason: "end_turn"}, nil)
	}
}

func (p *deferralToolCallProvider) Complete(_ context.Context, req llm.CompletionRequest) (llm.Message, string, llm.Usage, error) {
	_, useTool := p.begin(req)
	if useTool {
		input := fmt.Sprintf(`{"tool_name":%q,"params":%s}`, p.toolName, p.params)
		return llm.Message{Role: llm.RoleAssistant, Content: []llm.ContentBlock{{
			Type: llm.BlockToolUse, ID: "call-1", Name: actool.ExecuteExtraToolName, Input: json.RawMessage(input),
		}}}, "tool_use", llm.Usage{InputTokens: 10, OutputTokens: 2}, nil
	}
	return llm.Message{Role: llm.RoleAssistant, Content: []llm.ContentBlock{llm.TextBlock("done")}},
		"end_turn", llm.Usage{InputTokens: 10, OutputTokens: 2}, nil
}

func (p *deferralToolCallProvider) requests() []llm.CompletionRequest {
	p.mu.Lock()
	defer p.mu.Unlock()
	return append([]llm.CompletionRequest(nil), p.reqs...)
}

func toolNamesInSchemas(schemas []llm.ToolSchema) map[string]bool {
	out := make(map[string]bool, len(schemas))
	for _, s := range schemas {
		out[s.Name] = true
	}
	return out
}

func deferTestWorkerTools() []actool.CoreTool {
	tsx := NewToolSet(nil, "work#1")
	return []actool.CoreTool{
		deferTestTool("Bash"),
		deferTestTool("record_fact"),
		deferTestTool("report_finding"),
		deferTestTool("insert_assets"),
		deferTestTool("list_findings"),
		deferTestTool("task_brief"),
		deferTestTool("node_detail"),
		deferTestTool("lease_status"),
		deferTestTool("ingest_android_surface"),
		deferTestTool("ingest_bbot"),
		deferTestTool("ingest_scan_output"),
		deferTestTool("search_all_worker_traces"),
		deferTestTool("get_worker_trace"),
		tsx.knowledgeLookup(), // real rare tool, runs the embedded taxonomy pack
	}
}

func TestDeferRareWorkerToolsEndToEnd(t *testing.T) {
	t.Run("default_on_withholds_and_callable", func(t *testing.T) {
		t.Setenv(DeferRareToolsEnv, "")
		tools := deferTestWorkerTools()
		def := deferRareWorkerTools(tools, DeferredInfo{})
		if def.Unlock != nil {
			t.Fatal("Unlock should be nil without MCP tools; Norma seeds an all-unlocked set")
		}
		system, boundary := assembleWorkerStaticSystem("SYS", def, "")
		prov := &deferralToolCallProvider{
			toolName: "knowledge_lookup",
			params:   `{"source":"attack","query":"T1190","limit":1}`,
		}
		s := newSession(agentcore.Options{
			Provider:               prov,
			SystemPrompt:           system,
			DynamicBoundary:        boundary,
			Tools:                  tools,
			DeferredTools:          def.Deferred,
			UnlockSet:              def.Unlock,
			PermissionMode:         permission.ModeBypass,
			DisableBackgroundTasks: true,
		})
		defer s.Close()
		for _, err := range s.Prompt(t.Context(), "look up T1190") {
			if err != nil {
				t.Fatalf("Prompt: %v", err)
			}
		}
		reqs := prov.requests()
		if len(reqs) < 2 {
			t.Fatalf("model requests = %d, want at least 2 (tool call + final)", len(reqs))
		}

		sent := toolNamesInSchemas(reqs[0].Tools)
		for _, rare := range rareWorkerToolNames {
			if sent[rare] {
				t.Errorf("rare tool %q schema was sent eagerly in req.Tools", rare)
			}
		}
		for _, core := range []string{
			"Bash", "record_fact", "report_finding", "insert_assets",
			"list_findings", "task_brief", "node_detail", "lease_status",
		} {
			if !sent[core] {
				t.Errorf("core tool %q schema missing from req.Tools", core)
			}
		}
		if !sent[actool.SearchExtraToolsName] || !sent[actool.ExecuteExtraToolName] {
			t.Errorf("deferred access tools missing: SearchExtraTools=%v ExecuteExtraTool=%v",
				sent[actool.SearchExtraToolsName], sent[actool.ExecuteExtraToolName])
		}

		systemText := strings.Join(reqs[0].System, "\n\n")
		if !strings.Contains(systemText, "<available-deferred-tools>") {
			t.Fatalf("system missing <available-deferred-tools> block")
		}
		for _, rare := range rareWorkerToolNames {
			if !strings.Contains(systemText, rare) {
				t.Errorf("deferred block missing rare tool %q", rare)
			}
		}

		// The second request carries the ExecuteExtraTool result; verify the
		// deferred knowledge_lookup actually ran successfully.
		foundResult := false
		for _, m := range reqs[1].Messages {
			for _, b := range m.Content {
				if b.Type != llm.BlockToolResult || b.ToolUseID != "call-1" {
					continue
				}
				foundResult = true
				if b.IsError {
					t.Fatalf("ExecuteExtraTool result is an error: %+v", b.Content)
				}
				var text string
				for _, c := range b.Content {
					text += c.Text
				}
				if !strings.Contains(text, "T1190") {
					t.Fatalf("knowledge_lookup result missing T1190: %q", text)
				}
			}
		}
		if !foundResult {
			t.Fatalf("second request missing ExecuteExtraTool result")
		}
	})

	t.Run("opt_out_restores_eager_schemas", func(t *testing.T) {
		t.Setenv(DeferRareToolsEnv, "0")
		tools := deferTestWorkerTools()
		def := deferRareWorkerTools(tools, DeferredInfo{})
		if len(def.Deferred) != 0 || len(def.GlobalNames) != 0 {
			t.Fatalf("opt-out deferred tools: %+v", def)
		}
		system, boundary := assembleWorkerStaticSystem("SYS", def, "")
		prov := &deferralToolCallProvider{}
		s := newSession(agentcore.Options{
			Provider:               prov,
			SystemPrompt:           system,
			DynamicBoundary:        boundary,
			Tools:                  tools,
			DeferredTools:          def.Deferred,
			UnlockSet:              def.Unlock,
			PermissionMode:         permission.ModeBypass,
			DisableBackgroundTasks: true,
		})
		defer s.Close()
		for _, err := range s.Prompt(t.Context(), "hello") {
			if err != nil {
				t.Fatalf("Prompt: %v", err)
			}
		}
		reqs := prov.requests()
		if len(reqs) == 0 {
			t.Fatal("no model request captured")
		}
		sent := toolNamesInSchemas(reqs[0].Tools)
		for _, rare := range rareWorkerToolNames {
			if !sent[rare] {
				t.Errorf("opt-out: rare tool %q schema missing from req.Tools", rare)
			}
		}
		if sent[actool.SearchExtraToolsName] || sent[actool.ExecuteExtraToolName] {
			t.Errorf("opt-out unexpectedly added deferred access tools")
		}
		systemText := strings.Join(reqs[0].System, "\n\n")
		if strings.Contains(systemText, "<available-deferred-tools>") {
			t.Errorf("opt-out system unexpectedly contains <available-deferred-tools>")
		}
	})
}

func TestDeferRareWorkerToolsAntiPollDirectVsWrappedParity(t *testing.T) {
	for _, name := range rareWorkerToolNames {
		direct := classifyPollCall(name, `{"query":"same"}`)
		wrappedInput := fmt.Sprintf(`{"tool_name":%q,"params":{"query":"same"}}`, name)
		wrapped := classifyPollCall(actool.ExecuteExtraToolName, wrappedInput)
		if !direct.reset {
			t.Errorf("direct classifyPollCall(%q) = %+v, want reset=true", name, direct)
		}
		if direct != wrapped {
			t.Errorf("anti-poll mismatch for %q: direct=%+v wrapped=%+v", name, direct, wrapped)
		}
	}
}
