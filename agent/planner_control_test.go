package agent

import (
	"context"
	"encoding/json"
	"fmt"
	"reflect"
	"strings"
	"testing"
	"unicode/utf8"

	"github.com/Autumn-27/artex/db"
	"github.com/Autumn-27/artex/llmrec"
	"github.com/Autumn-27/norma/llm"
)

func TestPlannerCompactViewEnvToggle(t *testing.T) {
	t.Setenv(PlannerCompactViewEnv, "")
	if plannerCompactViewEnabled() {
		t.Fatal("compact planner view must be off by default")
	}
	for _, value := range []string{"1", "true", "on", "yes"} {
		t.Setenv(PlannerCompactViewEnv, value)
		if !plannerCompactViewEnabled() {
			t.Fatalf("%s=%q did not enable compact planner view", PlannerCompactViewEnv, value)
		}
	}
	t.Setenv(PlannerCompactViewEnv, "0")
	if plannerCompactViewEnabled() {
		t.Fatal("0 must not enable compact planner view")
	}
}

func TestCompactPlannerControlOverviewKeepsControlStateDropsHistory(t *testing.T) {
	full := map[string]any{
		"task":                   map[string]any{"goal": "test"},
		"goals":                  []any{map[string]any{"id": 1}},
		"hints":                  []any{},
		"open_intents":           []any{map[string]any{"id": 2}},
		"running_intents":        []any{},
		"paused_intents":         []any{},
		"frontier_ready":         3,
		"frontier_open":          5,
		"done_intents_total":     8,
		"findings_total":         1,
		"finding_list":           []any{map[string]any{"id": 9}},
		"facts":                  12,
		"gate_constants":         []any{map[string]any{"id": 4}},
		"coverage":               map[string]any{"pct": 40},
		"recent_facts":           []any{map[string]any{"id": 10}},
		"recent_done_intents":    []any{map[string]any{"id": 11}},
		"cold_digests":           []any{map[string]any{"id": 12}},
		"cold_digests_more":      []any{13},
		"related_tasks":          []any{map[string]any{"id": 14}},
		"planning_continuations": []any{map[string]any{"id": 15}},
	}

	out := compactPlannerControlOverview(full)
	for _, key := range []string{"task", "goals", "open_intents", "frontier_open", "done_intents_total", "findings_total", "finding_list", "facts", "gate_constants", "coverage"} {
		if _, ok := out[key]; !ok {
			t.Fatalf("compact overview lost control-state key %q", key)
		}
	}
	for _, key := range []string{"recent_facts", "recent_done_intents", "cold_digests", "cold_digests_more", "related_tasks", "planning_continuations"} {
		if _, ok := out[key]; ok {
			t.Fatalf("compact overview kept historical key %q", key)
		}
	}
	if len(out) >= len(full) {
		t.Fatalf("compact overview has %d keys, full has %d", len(out), len(full))
	}
	if full["recent_facts"] == nil {
		t.Fatal("input map was mutated")
	}
}

func TestAppendCompactPlannerLead(t *testing.T) {
	lead := "lead"
	if got := appendCompactPlannerLead(lead, false); got != lead {
		t.Fatalf("compact=false changed lead: %q", got)
	}
	got := appendCompactPlannerLead(lead, true)
	if !strings.HasPrefix(got, lead) || !strings.Contains(got, "Compact control-state view") || !strings.Contains(got, "graph_overview") {
		t.Fatalf("compact=true lead missing guidance: %q", got)
	}
}

func TestCompactPlannerControlOverviewPreservesContinuationError(t *testing.T) {
	const (
		goalsErr = "Goal counts unavailable; do not infer completion from the recent window."
		contErr  = "Continuation candidates unavailable; a missing view is not completion."
		pauseErr = "Paused work could not be read; do not infer that the queue is empty."
	)

	withErr := map[string]any{
		"task":                         map[string]any{"goal": "test"},
		"goals_count_error":            goalsErr,
		"planning_continuations_error": contErr,
		"paused_intents_error":         pauseErr,
		"planning_continuations":       map[string]any{"candidates": []any{map[string]any{"id": 15}}},
	}
	outErr := compactPlannerControlOverview(withErr)
	if got, _ := outErr["planning_continuations_error"].(string); got != contErr {
		t.Fatalf("compact overview dropped planning_continuations_error: got %q, want %q", got, contErr)
	}
	if got, _ := outErr["goals_count_error"].(string); got != goalsErr {
		t.Fatalf("compact overview dropped goals_count_error: got %q, want %q", got, goalsErr)
	}
	if got, _ := outErr["paused_intents_error"].(string); got != pauseErr {
		t.Fatalf("compact overview dropped paused_intents_error: got %q, want %q", got, pauseErr)
	}
	if _, ok := outErr["planning_continuations"]; ok {
		t.Fatal("compact overview must still omit planning_continuations list")
	}
	rendered := renderGraphOverviewWithMode(outErr, newDataEnvelope(), true)
	if !strings.Contains(rendered, "planning_continuations_error") || !strings.Contains(rendered, contErr) {
		t.Fatalf("rendered compact overview missing planning_continuations_error: %q", rendered)
	}

	emptyList := map[string]any{
		"task":                   map[string]any{"goal": "test"},
		"planning_continuations": map[string]any{"candidates": []any{}, "total": 0, "has_more": false},
	}
	outEmpty := compactPlannerControlOverview(emptyList)
	if _, ok := outEmpty["planning_continuations"]; ok {
		t.Fatal("compact overview kept empty planning_continuations list")
	}
	if _, ok := outEmpty["planning_continuations_error"]; ok {
		t.Fatal("compact overview must not synthesize planning_continuations_error when list is simply empty")
	}
}

func TestCompactPlannerPromptAndToolConsistency(t *testing.T) {
	t.Cleanup(func() { SetPromptOverride(nil) })
	SetPromptOverride(nil)

	sample := map[string]any{
		"task":          map[string]any{"goal": "test"},
		"goals":         []map[string]any{{"id": 1, "state": "open", "text": "prove access"}},
		"frontier_open": 1,
		"facts":         4,
	}

	toolDesc := NewToolSet(nil, "").graphOverview().Description()
	if strings.Contains(toolDesc, "already receive this snapshot") {
		t.Fatalf("graph_overview description still claims full snapshot is always attached: %q", toolDesc)
	}
	if !strings.Contains(toolDesc, "compact control-state view") {
		t.Fatalf("graph_overview description missing compact-mode pull guidance: %q", toolDesc)
	}

	fullSys := plannerSystemWithMode("prove access", "/data", "/work", false)
	if strings.Contains(fullSys, "no need to call it again") {
		t.Fatalf("default planner system prompt still says no need to call graph_overview: %q", fullSys)
	}
	if strings.Contains(fullSys, "## Compact Control-State View") {
		t.Fatalf("full mode system prompt should not append compact section: %q", fullSys)
	}
	fullSit := plannerSituationalWithMode(nil, triggerLookup{}, sample, newDataEnvelope(), false)
	if !strings.Contains(fullSit, "graph_overview pre-fetched, the same fields that tool returns") {
		t.Fatalf("full mode situational header changed unexpectedly: %q", fullSit)
	}

	compactSys := plannerSystemWithMode("prove access", "/data", "/work", true)
	if strings.Contains(compactSys, "no need to call it again") {
		t.Fatalf("compact mode system prompt contradicts compact view: %q", compactSys)
	}
	if strings.Contains(compactSys, "call graph_overview or list_facts when you need finished-intent history") {
		t.Fatalf("compact mode system prompt wrongly points finished-intent history to list_facts: %q", compactSys)
	}
	if !strings.Contains(compactSys, "call graph_overview for recent_done_intents") {
		t.Fatalf("compact mode system prompt missing graph_overview guidance for recent_done_intents: %q", compactSys)
	}
	if !strings.Contains(compactSys, "## Compact Control-State View") || !strings.Contains(compactSys, "graph_overview") || !strings.Contains(compactSys, "list_facts") {
		t.Fatalf("compact mode system prompt missing compact control-state note: %q", compactSys)
	}

	lookWithBlindspots := triggerLookup{
		blindspots: func(env dataEnvelope) string {
			return "\n\n[Blind spots]\n" + env.wrap("observation_blindspots", "example") + "\n"
		},
	}
	compactSit := plannerSituationalWithMode(nil, lookWithBlindspots, sample, newDataEnvelope(), true)
	if strings.Contains(compactSit, "the same fields that tool returns") {
		t.Fatalf("compact mode situational header still claims full graph_overview parity: %q", compactSit)
	}
	if !strings.Contains(compactSit, "compact control-state view") || !strings.Contains(compactSit, "graph_overview") || !strings.Contains(compactSit, "list_facts") {
		t.Fatalf("compact mode situational header missing pull-tool guidance: %q", compactSit)
	}
	if !strings.Contains(compactSit, "[Blind spots]") {
		t.Fatalf("compact mode situational block dropped blindspots section: %q", compactSit)
	}

	// Custom DB prompt override must still get the code-owned compact-mode note
	// when compact=true, and stay clean when compact=false.
	SetPromptOverride(func(k string) (string, bool) {
		if k == "planner" {
			return "CUSTOM PLANNER {{.Goal}}", true
		}
		return "", false
	})
	customFull := plannerSystemWithMode("prove access", "/data", "/work", false)
	if !strings.HasPrefix(customFull, "CUSTOM PLANNER prove access") || strings.Contains(customFull, "## Compact Control-State View") {
		t.Fatalf("custom full system prompt unexpected: %q", customFull)
	}
	customCompact := plannerSystemWithMode("prove access", "/data", "/work", true)
	if !strings.HasPrefix(customCompact, "CUSTOM PLANNER prove access") || !strings.Contains(customCompact, "## Compact Control-State View") {
		t.Fatalf("custom compact system prompt missing code-owned compact note: %q", customCompact)
	}
}

func TestCompactPlannerControlOverviewPreservesUnlockedChainsAndStagnation(t *testing.T) {
	full := map[string]any{
		"task": map[string]any{"goal": "test"},
		"stagnation_warning": map[string]any{
			"directions":  []map[string]any{{"host": "app.test", "action": "pivot_surface"}},
			"instruction": "pivot to an unlocked chain",
		},
		"unlocked_chains": []UnlockedChain{{
			RuleID:        "lfi_to_secret_or_rce",
			Priority:      90,
			Host:          "app.test",
			Preconditions: []string{"vuln_confirmed(file_read, app.test)"},
			NextAction:    "inspect .env and signing secrets",
		}},
		"recent_facts":        []any{map[string]any{"id": 10}},
		"recent_done_intents": []any{map[string]any{"id": 11}},
	}

	out := compactPlannerControlOverview(full)
	if _, ok := out["stagnation_warning"]; !ok {
		t.Fatal("compact overview dropped stagnation_warning")
	}
	if _, ok := out["unlocked_chains"]; !ok {
		t.Fatal("compact overview dropped unlocked_chains")
	}
	if _, ok := out["recent_facts"]; ok {
		t.Fatal("compact overview kept historical recent_facts")
	}
	rendered := renderGraphOverviewWithMode(out, newDataEnvelope(), true)
	if !strings.Contains(rendered, "field=stagnation_warning") {
		t.Fatalf("rendered compact overview missing stagnation_warning frame: %q", rendered)
	}
	if !strings.Contains(rendered, "field=unlocked_chains") || !strings.Contains(rendered, "lfi_to_secret_or_rce") {
		t.Fatalf("rendered compact overview missing unlocked_chains frame: %q", rendered)
	}
}

func TestCompactPlannerControlOverviewCompactsClosedHypotheses(t *testing.T) {
	const total = 120
	// 2200 runes (> 2KB UTF-8) exercises both the size diet and UTF-8 safety.
	long := strings.Repeat("證", 2200)
	entries := make([]map[string]any, 0, total)
	for i := 1; i <= total; i++ {
		entries = append(entries, map[string]any{
			"id":           int64(i),
			"hypothesis":   long,
			"direction":    long + "dir",
			"close_reason": long + "close",
		})
	}
	full := map[string]any{
		"task":              map[string]any{"goal": "test"},
		"closed_hypotheses": entries,
	}

	out := compactPlannerControlOverview(full)
	if got, _ := out["closed_hypotheses_total"].(int); got != total {
		t.Fatalf("closed_hypotheses_total = %v, want %d", out["closed_hypotheses_total"], total)
	}
	if got, _ := out["closed_hypotheses_omitted"].(int); got != total-compactPlannerMaxClosedHypotheses {
		t.Fatalf("closed_hypotheses_omitted = %v, want %d", out["closed_hypotheses_omitted"], total-compactPlannerMaxClosedHypotheses)
	}
	kept, ok := out["closed_hypotheses"].([]map[string]any)
	if !ok || len(kept) != compactPlannerMaxClosedHypotheses {
		t.Fatalf("closed_hypotheses kept %d entries, want %d (type %T)", len(kept), compactPlannerMaxClosedHypotheses, out["closed_hypotheses"])
	}
	wantID := int64(total)
	for i, entry := range kept {
		if id, ok := entry["id"].(int64); !ok || id != wantID-int64(i) {
			t.Fatalf("kept[%d] id = %v, want %d (newest first)", i, entry["id"], wantID-int64(i))
		}
		for _, field := range []string{"hypothesis", "direction", "close_reason"} {
			s, ok := entry[field].(string)
			if !ok {
				t.Fatalf("kept[%d] missing string field %s", i, field)
			}
			if !utf8.ValidString(s) || !strings.HasSuffix(s, "…") || utf8.RuneCountInString(s) > compactPlannerMaxHypothesisFieldRunes {
				t.Fatalf("kept[%d] %s not UTF-8 safely truncated: runes=%d suffix=%v valid=%v", i, field, utf8.RuneCountInString(s), strings.HasSuffix(s, "…"), utf8.ValidString(s))
			}
		}
	}

	// Input map and its nested slice/maps must remain untouched.
	if len(entries) != total {
		t.Fatalf("input slice mutated: len=%d, want %d", len(entries), total)
	}
	for _, field := range []string{"hypothesis", "direction", "close_reason"} {
		s := entries[0][field].(string)
		if s != long && s != long+"dir" && s != long+"close" {
			t.Fatalf("input %s was mutated: prefix=%q runes=%d", field, s[:min(len(s), 12)], utf8.RuneCountInString(s))
		}
		if strings.HasSuffix(s, "…") {
			t.Fatalf("input %s was mutated with ellipsis", field)
		}
	}
	// Mutating an output map must not touch the input entry.
	kept[0]["hypothesis"] = "mutated-output"
	if entries[total-1]["hypothesis"] != long {
		t.Fatal("output map shares storage with input closed_hypotheses entry")
	}
	if _, ok := out["closed_hypotheses_note"]; !ok {
		t.Fatal("truncated closed_hypotheses missing concise omitted note")
	}

	// Under the cap: total is still reported, no omitted/note keys, values intact.
	small := map[string]any{
		"task": map[string]any{"goal": "test"},
		"closed_hypotheses": []map[string]any{{
			"id": int64(7), "hypothesis": "short hyp", "direction": "short dir", "close_reason": "short reason",
		}},
	}
	outSmall := compactPlannerControlOverview(small)
	if got, _ := outSmall["closed_hypotheses_total"].(int); got != 1 {
		t.Fatalf("small closed_hypotheses_total = %v, want 1", outSmall["closed_hypotheses_total"])
	}
	if _, ok := outSmall["closed_hypotheses_omitted"]; ok {
		t.Fatal("non-truncated overview must not set closed_hypotheses_omitted")
	}
	smallKept := outSmall["closed_hypotheses"].([]map[string]any)
	if smallKept[0]["hypothesis"] != "short hyp" || smallKept[0]["close_reason"] != "short reason" {
		t.Fatalf("short closed hypothesis changed: %+v", smallKept[0])
	}
}

func TestCompactPlannerControlOverviewRedactsTaskCredentials(t *testing.T) {
	longNote := "Bearer OP_SECRET_BEARER_TOKEN_" + strings.Repeat("註", 120)
	creds := make([]map[string]any, 0, 30)
	appendAgent := func(i int) {
		creds = append(creds, map[string]any{
			"domain":   fmt.Sprintf("agent-%d.example.test", i),
			"username": fmt.Sprintf("agent-user-%d", i),
			"source":   "agent",
			"password": fmt.Sprintf("AGENT_SECRET_PASSWORD_%d", i),
			"note":     fmt.Sprintf("SECRET_JWT_NOTE_%d.e30.signature", i),
		})
	}
	for i := 0; i < 20; i++ {
		appendAgent(i)
	}
	creds = append(creds,
		map[string]any{
			"domain":   "op.example.test",
			"username": "op-user-with-password",
			"source":   "user",
			"password": "OP_SECRET_PASSWORD_1",
			"note":     longNote,
		},
		map[string]any{
			"domain":      "op.example.test",
			"username":    "op-user-empty",
			"source":      "operator",
			"password":    "",
			"instruction": "no password yet: register an account",
			"note":        "Cookie: OP_SECRET_COOKIE=abc123",
		},
	)
	for i := 20; i < 28; i++ {
		appendAgent(i)
	}
	full := map[string]any{
		"task":                  map[string]any{"goal": "test"},
		"task_credentials":      creds,
		"task_credentials_note": "legacy worker credentials note that must not overwrite planner compact note",
	}

	out := compactPlannerControlOverview(full)
	if got, _ := out["task_credentials_total"].(int); got != len(creds) {
		t.Fatalf("task_credentials_total = %v, want %d", out["task_credentials_total"], len(creds))
	}
	if got, _ := out["task_credentials_omitted"].(int); got != len(creds)-compactPlannerMaxCredentials {
		t.Fatalf("task_credentials_omitted = %v, want %d", out["task_credentials_omitted"], len(creds)-compactPlannerMaxCredentials)
	}
	kept, ok := out["task_credentials"].([]map[string]any)
	if !ok || len(kept) != compactPlannerMaxCredentials {
		t.Fatalf("task_credentials kept %d entries, want %d", len(kept), compactPlannerMaxCredentials)
	}
	note, _ := out["task_credentials_note"].(string)
	if !strings.Contains(note, "list_task_credentials") || !strings.Contains(note, "needs_registration") {
		t.Fatalf("task_credentials_note missing planner guidance: %q", note)
	}

	// Operator credentials take priority over agent credentials when capped.
	for i := 0; i < 2; i++ {
		if kept[i]["source"] == "agent" {
			t.Fatalf("operator credential not prioritized at index %d: %+v", i, kept[i])
		}
	}
	totalOperator, totalAgent := 0, 0
	for _, entry := range kept {
		source, _ := entry["source"].(string)
		if source == "agent" {
			totalAgent++
		} else {
			totalOperator++
		}
	}
	if totalOperator != 2 || totalAgent != 23 {
		t.Fatalf("capped credentials mix operator=%d agent=%d, want 2/23", totalOperator, totalAgent)
	}
	for _, entry := range kept {
		for _, forbidden := range []string{"password", "instruction"} {
			if _, ok := entry[forbidden]; ok {
				t.Fatalf("compact credential leaked key %q: %+v", forbidden, entry)
			}
		}
		for _, required := range []string{"domain", "username", "source", "has_password", "needs_registration"} {
			if _, ok := entry[required]; !ok {
				t.Fatalf("compact credential missing key %q: %+v", required, entry)
			}
		}
		hasPassword, _ := entry["has_password"].(bool)
		needsRegistration, _ := entry["needs_registration"].(bool)
		if hasPassword == needsRegistration {
			t.Fatalf("has_password=%v and needs_registration=%v are not complementary for %+v", hasPassword, needsRegistration, entry)
		}
		if _, ok := entry["note"]; ok {
			t.Fatalf("credential note was not omitted (source=%q): %+v", entry["source"], entry)
		}
	}
	// Locate the two compacted operator entries for exact semantics.
	var sawWithPassword, sawEmpty bool
	for _, entry := range kept {
		switch entry["username"] {
		case "op-user-with-password":
			sawWithPassword = true
			if entry["has_password"] != true || entry["needs_registration"] != false || entry["source"] != "user" {
				t.Fatalf("wrong with-password flags/source: %+v", entry)
			}
		case "op-user-empty":
			sawEmpty = true
			if entry["has_password"] != false || entry["needs_registration"] != true || entry["source"] != "operator" {
				t.Fatalf("wrong empty-password flags/source: %+v", entry)
			}
		}
	}
	if !sawWithPassword || !sawEmpty {
		t.Fatalf("missing operator credentials in compact output (withPwd=%v empty=%v)", sawWithPassword, sawEmpty)
	}

	// No secret material survives into the compact JSON (including operator notes).
	rawOut, err := json.Marshal(out)
	if err != nil {
		t.Fatal(err)
	}
	for _, secret := range []string{"AGENT_SECRET_PASSWORD_", "OP_SECRET_PASSWORD_1", "OP_SECRET_BEARER_TOKEN_", "OP_SECRET_COOKIE", "SECRET_JWT_NOTE_", "no password yet: register an account"} {
		if strings.Contains(string(rawOut), secret) {
			t.Fatalf("secret %q leaked into compact planner overview: %s", secret, rawOut)
		}
	}

	// Input map/slices/maps must remain unchanged.
	if len(creds) != 30 {
		t.Fatalf("input credentials mutated: len=%d", len(creds))
	}
	if creds[20]["password"] != "OP_SECRET_PASSWORD_1" || creds[21]["instruction"] == "" {
		t.Fatalf("input credential map mutated: %+v %+v", creds[20], creds[21])
	}
	if s, _ := creds[20]["note"].(string); s != longNote {
		t.Fatal("input operator note was mutated")
	}
	if creds[0]["note"] != "SECRET_JWT_NOTE_0.e30.signature" {
		t.Fatal("input agent note was mutated")
	}
	// Origin-sensitive framing still splits agent credentials from operator ones.
	env := newDataEnvelope()
	rendered := renderOverviewSections(out, env)
	if !strings.Contains(rendered, "field=agent_credentials") {
		t.Fatalf("compact overview lost agent_credentials frame: %q", rendered)
	}
	inside, outside := splitFrames(t, rendered, env.nonce)
	if !strings.Contains(inside, "agent-user-0") || strings.Contains(outside, "agent-user-0") {
		t.Fatalf("agent credential not framed as agent data: inside=%q outside=%q", inside, outside)
	}
	if !strings.Contains(outside, "op-user-with-password") || strings.Contains(inside, "op-user-with-password") {
		t.Fatalf("operator credential escaped agent frame: inside=%q outside=%q", inside, outside)
	}
	kept[0]["username"] = "mutated-output"
	if creds[20]["username"] == "mutated-output" {
		t.Fatal("output credential map shares storage with input")
	}

	// Under the cap: order is preserved, total set, no rewrite.
	smallCreds := []map[string]any{
		{"domain": "a.test", "username": "agent-first", "source": "agent", "password": "p1"},
		{"domain": "b.test", "username": "operator-second", "source": "user", "password": ""},
	}
	outSmall := compactPlannerControlOverview(map[string]any{"task_credentials": smallCreds})
	if got, _ := outSmall["task_credentials_total"].(int); got != 2 {
		t.Fatalf("small task_credentials_total = %v, want 2", outSmall["task_credentials_total"])
	}
	smallKept := outSmall["task_credentials"].([]map[string]any)
	if len(smallKept) != 2 || smallKept[0]["username"] != "agent-first" || smallKept[1]["username"] != "operator-second" {
		t.Fatalf("under-cap credentials changed order: %+v", smallKept)
	}
}

func TestCompactPlannerControlOverviewBoundsOpenHypothesesAndCapabilitiesBeyond500(t *testing.T) {
	const total = 550
	longText := strings.Repeat("x", 300)
	openHyps := make([]map[string]any, 0, total)
	capsHeld := make([]map[string]any, 0, total)
	capsReq := make([]map[string]any, 0, total)
	capsClosed := make([]map[string]any, 0, total)
	for i := 1; i <= total; i++ {
		openHyps = append(openHyps, map[string]any{
			"id":         int64(i),
			"hypothesis": fmt.Sprintf("hyp-%d-%s", i, longText),
			"direction":  fmt.Sprintf("dir-%d-%s", i, longText),
		})
		makeCap := func(prefix string) map[string]any {
			return map[string]any{
				"id":           int64(i),
				"holder":       prefix + longText,
				"verb":         "read",
				"object":       prefix + "-obj-" + longText,
				"precondition": prefix + "-pre-" + longText,
				"evidence":     prefix + "-ev-" + longText,
			}
		}
		capsHeld = append(capsHeld, makeCap("held"))
		capsReq = append(capsReq, makeCap("req"))
		capsClosed = append(capsClosed, makeCap("closed"))
	}
	full := map[string]any{
		"open_hypotheses":       openHyps,
		"capabilities_held":     capsHeld,
		"capabilities_required": capsReq,
		"capabilities_closed":   capsClosed,
	}

	out := compactPlannerControlOverview(full)
	checkBounded := func(key string, wantCap int, fields []string) {
		t.Helper()
		if got, _ := out[key+"_total"].(int); got != total {
			t.Fatalf("%s_total = %v, want %d", key, out[key+"_total"], total)
		}
		if got, _ := out[key+"_omitted"].(int); got != total-wantCap {
			t.Fatalf("%s_omitted = %v, want %d", key, out[key+"_omitted"], total-wantCap)
		}
		if _, ok := out[key+"_note"].(string); !ok {
			t.Fatalf("%s_note missing", key)
		}
		kept, ok := out[key].([]map[string]any)
		if !ok || len(kept) != wantCap {
			t.Fatalf("%s kept %d entries, want %d", key, len(kept), wantCap)
		}
		if kept[0]["id"] != int64(total) {
			t.Fatalf("%s[0].id = %v, want newest %d", key, kept[0]["id"], total)
		}
		for _, f := range fields {
			s, _ := kept[0][f].(string)
			if utf8.RuneCountInString(s) > compactPlannerMaxCapabilityFieldRunes || !strings.HasSuffix(s, "…") {
				t.Fatalf("%s[0].%s not truncated: len=%d", key, f, utf8.RuneCountInString(s))
			}
		}
	}
	checkBounded("open_hypotheses", compactPlannerMaxOpenHypotheses, []string{"hypothesis", "direction"})
	checkBounded("capabilities_held", compactPlannerMaxCapabilitiesPerGroup, []string{"holder", "object", "precondition", "evidence"})
	checkBounded("capabilities_required", compactPlannerMaxCapabilitiesPerGroup, []string{"holder", "object", "precondition", "evidence"})
	checkBounded("capabilities_closed", compactPlannerMaxCapabilitiesPerGroup, []string{"holder", "object", "precondition", "evidence"})

	// Input slices must not be mutated.
	if len(openHyps) != total || len(capsHeld) != total {
		t.Fatal("input slices mutated")
	}
}

func seedCompactPlannerOverviewGraph(t *testing.T, s *db.ExplorationStore) {
	t.Helper()

	addGuardNode(t, s, db.KindGoal, map[string]any{"text": "prove access"}, "open")
	metGoal := addGuardNode(t, s, db.KindGoal, map[string]any{"text": "completed history"}, "open")
	if err := s.SetNodeState(metGoal, "met"); err != nil {
		t.Fatal(err)
	}
	addGuardNode(t, s, db.KindHint, map[string]any{"text": "focus on authentication"}, "active")

	// Capabilities, hypotheses, findings and surface facts are seeded before the
	// finished intents so none of them count as later information gain.
	addGuardNode(t, s, db.KindFact, map[string]any{
		"subtype":    db.FactSubtypeCapability,
		"status":     "held",
		"holder":     "member_session",
		"verb":       "read",
		"object":     "billing.example.test invoice",
		"evidence":   "billing.example.test/profile returned 200",
		"confidence": "observed",
		"verified":   true,
	}, "confirmed")
	addGuardNode(t, s, db.KindFact, map[string]any{
		"subtype":    db.FactSubtypeCapability,
		"status":     "required",
		"holder":     "member_session",
		"verb":       "approve",
		"object":     "billing.example.test refund",
		"evidence":   "refund approval is required for the open goal",
		"confidence": "observed",
	}, "confirmed")
	addGuardNode(t, s, db.KindFact, map[string]any{
		"subtype":    db.FactSubtypeHypothesis,
		"status":     "open",
		"hypothesis": "approval flow trusts a client-side role field",
		"direction":  "approval role tampering",
	}, "confirmed")
	addGuardNode(t, s, db.KindFact, map[string]any{
		"subtype":      db.FactSubtypeHypothesis,
		"status":       "closed",
		"hypothesis":   "old route leaks sessions",
		"direction":    "legacy session leak",
		"close_reason": "route removed",
	}, "confirmed")
	addGuardNode(t, s, db.KindFact, map[string]any{
		"summary":    "Discovered https://ai.example.test/mcp exposing tools/list and RAG chat",
		"confidence": "observed",
	}, "confirmed")
	incomplete := addGuardNode(t, s, db.KindFact, map[string]any{
		"summary":    "Login form missing CSRF token",
		"outcome":    "incomplete",
		"checkpoint": "verify CSRF bypass with alternate origin",
		"confidence": "observed",
	}, "confirmed")
	addGuardNode(t, s, db.KindFinding, map[string]any{
		"summary":   "Reflected XSS on /search",
		"vulnclass": "xss",
		"status":    "confirmed",
	}, "confirmed")
	addGuardNode(t, s, db.KindFinding, map[string]any{
		"summary": "Noise",
		"status":  "false_positive",
	}, "confirmed")

	oldDone := addGuardNode(t, s, db.KindIntent, map[string]any{
		"summary": "Inspect legacy route on https://legacy.example.test/old",
	}, "done")
	if _, err := s.AddDigest(map[string]any{"body": "Older checkpoint folded into digest"}, []int64{incomplete, oldDone}); err != nil {
		t.Fatal(err)
	}

	for i := 0; i < 3; i++ {
		addGuardNode(t, s, db.KindIntent, map[string]any{
			"summary": "Fuzz login SQLi on https://app.example.test/login",
		}, "done")
	}
	addGuardNode(t, s, db.KindIntent, map[string]any{
		"summary": "Inspect auth on https://app.example.test/admin",
	}, "open")
	addGuardNode(t, s, db.KindIntent, map[string]any{
		"summary": "Check session on https://app.example.test/session",
	}, "running")
	addGuardNode(t, s, db.KindIntent, map[string]any{
		"summary": "Wait for operator on https://app.example.test/wait",
	}, "paused")
}

var compactPlannerHistoryKeys = []string{
	"recent_facts",
	"recent_done_intents",
	"cold_digests",
	"cold_digests_more",
	"related_tasks",
	"planning_continuations",
}

func TestCompactPlannerGraphOverviewDataCompactMatchesFull(t *testing.T) {
	s := guardTaskStore(t)
	seedCompactPlannerOverviewGraph(t, s)
	ctx := context.Background()
	tsx := NewToolSet(s, "planner")

	fullRaw := tsx.graphOverviewDataFor(ctx, true)
	compactRaw := tsx.graphOverviewDataCompact(ctx)

	// Fixture sanity: the full path renders every history field that compact mode drops.
	for _, key := range compactPlannerHistoryKeys {
		if key == "cold_digests_more" {
			continue
		}
		if _, ok := fullRaw[key]; !ok {
			t.Fatalf("full graph overview fixture missing historical key %q", key)
		}
	}
	// Compact fast path must not materialize any discarded field.
	for _, key := range compactPlannerHistoryKeys {
		if _, ok := compactRaw[key]; ok {
			t.Fatalf("compact graph overview materialized discarded key %q", key)
		}
	}

	full := compactPlannerControlOverview(fullRaw)
	compact := compactPlannerControlOverview(compactRaw)
	if !reflect.DeepEqual(full, compact) {
		fullJSON, _ := json.MarshalIndent(full, "", "  ")
		compactJSON, _ := json.MarshalIndent(compact, "", "  ")
		t.Fatalf("compact fast path differs from compacted full overview\nfull:\n%s\ncompact:\n%s", fullJSON, compactJSON)
	}
	for _, key := range compactPlannerHistoryKeys {
		if _, ok := compact[key]; ok {
			t.Fatalf("compacted compact overview kept historical key %q", key)
		}
	}
	for _, key := range []string{
		"goals", "hints", "frontier_ready", "goals_total", "open_goals_total", "goals_order",
		"open_intents", "running_intents", "paused_intents", "paused_intents_total", "paused_work_instruction",
		"frontier_open", "done_intents_total", "findings_total", "finding_list", "facts",
		"stagnation_warning", "unlocked_chains",
		"capabilities_held", "capabilities_required", "open_hypotheses", "closed_hypotheses",
	} {
		if _, ok := compact[key]; !ok {
			t.Fatalf("compact fast path missing control-state key %q", key)
		}
	}
}

func TestCompactPlannerOverviewDataUsesFastPathWhenEnabled(t *testing.T) {
	s := guardTaskStore(t)
	seedCompactPlannerOverviewGraph(t, s)
	ctx := context.Background()
	tsx := NewToolSet(s, "planner")

	t.Setenv(PlannerCompactViewEnv, "1")
	compactGot, compact := plannerOverviewData(ctx, tsx)
	if !compact {
		t.Fatal("plannerOverviewData did not report compact mode")
	}
	want := compactPlannerControlOverview(tsx.graphOverviewDataFor(ctx, true))
	if !reflect.DeepEqual(compactGot, want) {
		t.Fatalf("plannerOverviewData compact output differs from compacted full overview")
	}
	for _, key := range compactPlannerHistoryKeys {
		if _, ok := compactGot[key]; ok {
			t.Fatalf("compact planner overview kept historical key %q", key)
		}
	}

	t.Setenv(PlannerCompactViewEnv, "0")
	fullGot, compact := plannerOverviewData(ctx, tsx)
	if compact {
		t.Fatal("plannerOverviewData reported compact mode while disabled")
	}
	for _, key := range []string{"recent_facts", "recent_done_intents", "cold_digests", "related_tasks", "planning_continuations"} {
		if _, ok := fullGot[key]; !ok {
			t.Fatalf("full planner overview missing historical key %q", key)
		}
	}
}

func TestPlanningProviderSummaryRefusalDoesNotSetRefused(t *testing.T) {
	refusalProv := &stopReasonProvider{
		fn: func(req llm.CompletionRequest) (llm.Message, string, error) {
			return llm.Message{Role: llm.RoleAssistant, Content: []llm.ContentBlock{llm.TextBlock("no")}}, "refusal", nil
		},
	}
	pp := &planningProvider{Provider: refusalProv}

	// Summary refusals (Complete and Stream) must not poison planner refusal state.
	sumCtx := llmrec.WithCallKind(t.Context(), "summary")
	if _, _, _, err := pp.Complete(sumCtx, llm.CompletionRequest{}); err != nil {
		t.Fatalf("summary Complete: %v", err)
	}
	for _, err := range pp.Stream(sumCtx, llm.CompletionRequest{}) {
		if err != nil {
			t.Fatalf("summary Stream: %v", err)
		}
	}
	if pp.refused.Load() {
		t.Fatalf("summary call refusal poisoned planningProvider.refused")
	}

	// Main call refusal must still set refused.
	if _, _, _, err := pp.Complete(t.Context(), llm.CompletionRequest{}); err != nil {
		t.Fatalf("main Complete: %v", err)
	}
	if !pp.refused.Load() {
		t.Fatalf("main call refusal did not set planningProvider.refused")
	}
}
