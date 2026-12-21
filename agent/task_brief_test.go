package agent

import (
	"context"
	"encoding/json"
	"iter"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"
	"unicode/utf8"

	"github.com/Autumn-27/artex/db"
	"github.com/Autumn-27/artex/intercept"
	"github.com/Autumn-27/norma/llm"
)

func TestTaskBriefAndCompetingMutatingIntentRejection(t *testing.T) {
	d := testDB(t)
	t.Cleanup(func() { _ = d.Close() })
	task, err := d.CreateTaskWithOptions("task-brief-test", "Exploit https://edge.lab.local/api", db.TaskCreateOptions{})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = d.DeleteTask(task.ID) })

	store := d.Exploration(task.ExplorationID)
	as := d.Assets()

	if _, err := store.AddGoal(map[string]any{"text": "Capture flag 2 on edge.lab.local"}, "operator"); err != nil {
		t.Fatal(err)
	}
	runningID, err := store.AddIntent(map[string]any{"summary": "Upload enrolment cert to https://edge.lab.local/api/v1/certificates/upload"}, 8, nil, "planner")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := store.ClaimIntentToken(runningID, "work#1"); err != nil {
		t.Fatal(err)
	}
	for i := 1; i <= 7; i++ {
		if _, err := store.AddNode(db.KindFact, map[string]any{"summary": "Fact sample #" + itoa(int64(i))}, 0, "confirmed", "work#1", nil); err != nil {
			t.Fatal(err)
		}
	}
	if _, err := store.AddNode(db.KindFinding, map[string]any{"summary": "Confirmed IDOR on supersedes"}, 0, "confirmed", "work#1", nil); err != nil {
		t.Fatal(err)
	}

	sg := intercept.NewStatefulTargetGuard()
	now := time.Now().UTC()
	sg.SetClock(func() time.Time { return now })
	taskStr := itoa(task.ID)
	if ok, _ := sg.AcquireMutationLease(taskStr, "edge.lab.local", runningID); !ok {
		t.Fatal("failed to acquire initial lease")
	}

	// 1. task_brief tool & prompt section render compact state (goals, intents+holder, leases, last 5 facts/findings).
	workerTS := NewToolSet(store, "work#2")
	workerTS.SetTaskID(task.ID)
	workerTS.SetAssetStore(as, as.Companies())
	workerTS.SetStatefulGuard(sg)

	brief := workerTS.taskBriefData(t.Context())
	if len(brief.ActiveGoals) != 1 || len(brief.OpenAndRunningIntents) != 1 || len(brief.LeaseStatus) != 1 {
		t.Fatalf("unexpected brief top fields: %+v", brief)
	}
	if brief.OpenAndRunningIntents[0]["holder"] != "work#1" {
		t.Fatalf("expected intent holder work#1 in brief, got %+v", brief.OpenAndRunningIntents[0])
	}
	if len(brief.LastFacts) != 5 || len(brief.LastFindings) != 1 {
		t.Fatalf("expected capped 5 last_facts and 1 last_findings, got facts=%d findings=%d", len(brief.LastFacts), len(brief.LastFindings))
	}

	rendered := renderWorkerTaskBrief(brief, newDataEnvelope())
	for _, want := range []string{"[task_brief", "Capture flag 2", "work#1", "edge.lab.local", "Confirmed IDOR on supersedes"} {
		if !strings.Contains(rendered, want) {
			t.Fatalf("rendered task_brief missing %q: %s", want, rendered)
		}
	}

	res, err := workerTS.taskBriefTool().Call(t.Context(), json.RawMessage(`{}`), nil)
	if err != nil || res.IsError || !strings.Contains(res.Flatten(), "edge.lab.local") {
		t.Fatalf("task_brief tool failed: err=%v res=%s", err, res.Flatten())
	}

	// Verify task_brief is in WorkerTools, BuiltinToolSeeds, and noTargetTools.
	if !toolNameSet(workerTS.WorkerTools())["task_brief"] {
		t.Fatalf("WorkerTools missing task_brief")
	}
	var seeded bool
	for _, sd := range BuiltinToolSeeds() {
		if sd.Key == "task_brief" && slices.Contains(sd.Agents, "worker") {
			seeded = true
		}
	}
	if !seeded {
		t.Fatalf("BuiltinToolSeeds missing task_brief for worker")
	}

	// 2. Planner rejects competing mutating intent on host with active lease.
	plannerTS := NewToolSet(store, "planner")
	plannerTS.SetTaskID(task.ID)
	plannerTS.SetAssetStore(as, as.Companies())
	plannerTS.SetStatefulGuard(sg)

	competing := json.RawMessage(`{"summary":"POST new certificate payload to https://edge.lab.local/api/v1/deploy"}`)
	res, err = plannerTS.addIntent().Call(t.Context(), competing, nil)
	if err != nil || !res.IsError || !strings.Contains(res.Flatten(), "active mutation lease") {
		t.Fatalf("expected competing mutating intent rejected, got err=%v res=%s", err, res.Flatten())
	}

	// Read-only intent on the same host is allowed.
	roIntent := json.RawMessage(`{"summary":"GET /docs and inspect OpenAPI spec on https://edge.lab.local/docs"}`)
	res, err = plannerTS.addIntent().Call(t.Context(), roIntent, nil)
	if err != nil || res.IsError {
		t.Fatalf("expected read-only intent allowed while lease held, got err=%v res=%s", err, res.Flatten())
	}

	// Prose mention of wait_for_lease without structured wait_for_lease=true is STILL rejected.
	proseOnly := json.RawMessage(`{"summary":"Use wait_for_lease on https://edge.lab.local/ then POST deployment test"}`)
	res, err = plannerTS.addIntent().Call(t.Context(), proseOnly, nil)
	if err != nil || !res.IsError || !strings.Contains(res.Flatten(), "active mutation lease") {
		t.Fatalf("expected prose-only wait_for_lease mention to be rejected without structured field, got err=%v res=%s", err, res.Flatten())
	}

	// Mutating intent with structured wait_for_lease: true is allowed.
	waitIntent := json.RawMessage(`{"summary":"POST deployment test on https://edge.lab.local/","wait_for_lease":true}`)
	res, err = plannerTS.addIntent().Call(t.Context(), waitIntent, nil)
	if err != nil || res.IsError {
		t.Fatalf("expected structured wait_for_lease=true mutating intent allowed, got err=%v res=%s", err, res.Flatten())
	}

	// Seed + planner overlap: lease acquired on same task blocks a competing planner mutating intent even if held by a seed intent.
	seedID, err := store.AddIntent(map[string]any{"summary": "Seed stateful probe on https://seed.lab.local/"}, 9, nil, "seed")
	if err != nil {
		t.Fatal(err)
	}
	if ok, _ := sg.AcquireMutationLease(taskStr, "seed.lab.local", seedID); !ok {
		t.Fatal("failed to acquire seed lease")
	}
	seedOverlap := json.RawMessage(`{"summary":"PUT config update on https://seed.lab.local/api/config"}`)
	res, err = plannerTS.addIntent().Call(t.Context(), seedOverlap, nil)
	if err != nil || !res.IsError || !strings.Contains(res.Flatten(), "active mutation lease") {
		t.Fatalf("expected seed-held lease to block competing planner mutating intent, got err=%v res=%s", err, res.Flatten())
	}

	// 3. End-to-end Worker.Execute includes [task_brief] in the worker launch prompt.
	intentNode, err := store.GetNode(runningID)
	if err != nil || intentNode == nil {
		t.Fatal(err)
	}
	capProv := &captureLaunchPromptProvider{}
	wk := NewWorker(capProv, "test-model", t.TempDir(), nil, 0, 1)
	wCtx := intercept.WithStatefulActor(intercept.WithStatefulGuard(t.Context(), sg), taskStr, runningID)
	if _, _, err := wk.Execute(wCtx, "work#2", task.ID, as, store, intentNode, nil, nil, nil, nil); err != nil {
		t.Fatalf("Worker.Execute failed: %v", err)
	}
	userMsg := capProv.firstUserText()
	for _, want := range []string{"[task_brief", "Capture flag 2", "edge.lab.local", "Confirmed IDOR on supersedes"} {
		if !strings.Contains(userMsg, want) {
			t.Fatalf("worker launch prompt missing %q: %s", want, userMsg)
		}
	}
}

func TestTaskBriefBoundsTruncatesAndReportsOmissions(t *testing.T) {
	d := testDB(t)
	t.Cleanup(func() { _ = d.Close() })
	task, err := d.CreateTaskWithOptions("task-brief-bounds-test", "Exploit https://edge.lab.local/api", db.TaskCreateOptions{})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = d.DeleteTask(task.ID) })

	store := d.Exploration(task.ExplorationID)
	long := func(prefix string) string { return prefix + strings.Repeat("界", 220) }

	const (
		goalCount      = 35
		intentCount    = 55
		hypCount       = 40
		capPerGroup    = 40
		expectGoals    = taskBriefMaxGoals
		expectIntents  = taskBriefMaxIntents
		expectHyps     = taskBriefMaxOpenHypotheses
		expectCaps     = taskBriefMaxCapabilities
		omittedGoals   = goalCount - expectGoals
		omittedIntents = intentCount - expectIntents
	)

	for i := 0; i < goalCount; i++ {
		if _, err := store.AddGoal(map[string]any{"text": long("Goal " + itoa(int64(i)) + " ")}, "operator"); err != nil {
			t.Fatal(err)
		}
	}
	for i := 0; i < intentCount; i++ {
		if _, err := store.AddIntent(map[string]any{"summary": long("Intent " + itoa(int64(i)) + " ")}, 5, nil, "planner"); err != nil {
			t.Fatal(err)
		}
	}
	for i := 0; i < hypCount; i++ {
		if _, err := store.AddNode(db.KindFact, map[string]any{
			"subtype":    db.FactSubtypeHypothesis,
			"status":     "open",
			"hypothesis": long("Hypothesis " + itoa(int64(i)) + " "),
			"direction":  long("Direction " + itoa(int64(i)) + " "),
		}, 0, "confirmed", "planner", nil); err != nil {
			t.Fatal(err)
		}
	}
	for i := 0; i < capPerGroup; i++ {
		for _, status := range []string{"held", "required"} {
			if _, err := store.AddNode(db.KindFact, map[string]any{
				"subtype":      db.FactSubtypeCapability,
				"status":       status,
				"holder":       long("Holder " + itoa(int64(i)) + " "),
				"verb":         long("Verb " + itoa(int64(i)) + " "),
				"object":       long("Object " + itoa(int64(i)) + " "),
				"precondition": long("Precondition " + itoa(int64(i)) + " "),
				"evidence":     long("Evidence " + itoa(int64(i)) + " "),
				"confidence":   "observed",
				"verified":     status == "held",
			}, 0, "confirmed", "planner", nil); err != nil {
				t.Fatal(err)
			}
		}
	}

	ts := NewToolSet(store, "work#2")
	brief := ts.taskBriefData(t.Context())

	if len(brief.ActiveGoals) != expectGoals || brief.OmittedGoals != omittedGoals {
		t.Fatalf("active goals = %d omitted=%d, want %d/%d", len(brief.ActiveGoals), brief.OmittedGoals, expectGoals, omittedGoals)
	}
	if len(brief.OpenAndRunningIntents) != expectIntents || brief.OmittedIntents != omittedIntents {
		t.Fatalf("intents = %d omitted=%d, want %d/%d", len(brief.OpenAndRunningIntents), brief.OmittedIntents, expectIntents, omittedIntents)
	}
	if len(brief.OpenHypotheses) != expectHyps || brief.LedgerTotals["open_hypotheses"] != hypCount {
		t.Fatalf("open hypotheses = %d total=%d, want %d/%d", len(brief.OpenHypotheses), brief.LedgerTotals["open_hypotheses"], expectHyps, hypCount)
	}
	if len(brief.CapabilitiesHeld) != expectCaps || brief.LedgerTotals["capabilities_held"] != capPerGroup {
		t.Fatalf("held capabilities = %d total=%d, want %d/%d", len(brief.CapabilitiesHeld), brief.LedgerTotals["capabilities_held"], expectCaps, capPerGroup)
	}
	if len(brief.CapabilitiesRequired) != expectCaps || brief.LedgerTotals["capabilities_required"] != capPerGroup {
		t.Fatalf("required capabilities = %d total=%d, want %d/%d", len(brief.CapabilitiesRequired), brief.LedgerTotals["capabilities_required"], expectCaps, capPerGroup)
	}

	checkField := func(label string, v any) {
		t.Helper()
		s, ok := v.(string)
		if !ok {
			t.Fatalf("%s = %#v, want string", label, v)
		}
		if !utf8.ValidString(s) {
			t.Fatalf("%s is not valid UTF-8: %q", label, s)
		}
		if r := []rune(s); len(r) != taskBriefMaxFieldRunes {
			t.Fatalf("%s has %d runes, want %d: %q", label, len(r), taskBriefMaxFieldRunes, s)
		}
		if !strings.HasSuffix(s, "…") {
			t.Fatalf("%s missing truncation ellipsis: %q", label, s)
		}
		if strings.Contains(s, "get_worker_output") {
			t.Fatalf("%s contains misleading get_worker_output hint: %q", label, s)
		}
	}

	for i, g := range brief.ActiveGoals {
		checkField("active_goals["+itoa(int64(i))+"]", g["summary"])
	}
	for i, in := range brief.OpenAndRunningIntents {
		checkField("intents["+itoa(int64(i))+"]", in["summary"])
	}
	for i, h := range brief.OpenHypotheses {
		checkField("open_hypotheses["+itoa(int64(i))+"].hypothesis", h["hypothesis"])
		checkField("open_hypotheses["+itoa(int64(i))+"].direction", h["direction"])
	}
	for i, c := range brief.CapabilitiesHeld {
		checkField("capabilities_held["+itoa(int64(i))+"].holder", c["holder"])
		checkField("capabilities_held["+itoa(int64(i))+"].verb", c["verb"])
		checkField("capabilities_held["+itoa(int64(i))+"].object", c["object"])
		checkField("capabilities_held["+itoa(int64(i))+"].precondition", c["precondition"])
	}
	for i, c := range brief.CapabilitiesRequired {
		checkField("capabilities_required["+itoa(int64(i))+"].holder", c["holder"])
		checkField("capabilities_required["+itoa(int64(i))+"].verb", c["verb"])
		checkField("capabilities_required["+itoa(int64(i))+"].object", c["object"])
		checkField("capabilities_required["+itoa(int64(i))+"].precondition", c["precondition"])
	}

	// Bounding must never mutate the caller's slice/maps, including evidence.
	srcLong := long("Evidence ")
	src := []map[string]any{{"id": int64(7), "evidence": srcLong, "verified": true}}
	kept, omitted := taskBriefBoundEntries(src, taskBriefMaxCapabilities, "holder", "verb", "object", "precondition", "evidence")
	if omitted != 0 || len(kept) != 1 {
		t.Fatalf("bound entries len=%d omitted=%d, want 1/0", len(kept), omitted)
	}
	if src[0]["evidence"] != srcLong {
		t.Fatalf("source map was mutated: %q", src[0]["evidence"])
	}
	checkField("evidence", kept[0]["evidence"])
	if kept[0]["verified"] != true || kept[0]["id"] != int64(7) {
		t.Fatalf("non-string fields lost in copy: %#v", kept[0])
	}

	// Short strings and the exact boundary stay untouched.
	exact := strings.Repeat("é", taskBriefMaxFieldRunes)
	if got := taskBriefTruncateRunes(exact, taskBriefMaxFieldRunes); got != exact {
		t.Fatalf("exact boundary should be unchanged, got %q", got)
	}
	if got := taskBriefTruncateRunes(exact+"z", taskBriefMaxFieldRunes); !utf8.ValidString(got) || len([]rune(got)) != taskBriefMaxFieldRunes || !strings.HasSuffix(got, "…") {
		t.Fatalf("utf8 truncation wrong: %q", got)
	}

	// Envelope framing: goals/leases/omitted_goals outside; derived lists and
	// their omission counts inside env.wrap("task_brief", ...).
	env := newDataEnvelope()
	rendered := renderWorkerTaskBrief(brief, env)
	if strings.Contains(rendered, "get_worker_output") {
		t.Fatalf("rendered task_brief contains misleading get_worker_output hint: %s", rendered)
	}
	marker := "\n" + dataOpenPrefix + env.nonce + " field=task_brief]]\n"
	headerPart, wrappedPart, ok := strings.Cut(rendered, marker)
	if !ok {
		t.Fatalf("rendered task_brief missing task_brief data envelope marker: %s", rendered)
	}
	_, headerJSON, ok := strings.Cut(headerPart, "]:\n")
	if !ok {
		t.Fatalf("rendered task_brief missing header JSON delimiter: %s", headerPart)
	}
	bodyJSON, _, ok := strings.Cut(wrappedPart, "\n"+dataClosePrefix+env.nonce+"]]")
	if !ok {
		t.Fatalf("rendered task_brief missing closing envelope marker: %s", wrappedPart)
	}

	var header, derived map[string]any
	if err := json.Unmarshal([]byte(headerJSON), &header); err != nil {
		t.Fatalf("decode header JSON: %v (%s)", err, headerJSON)
	}
	if err := json.Unmarshal([]byte(bodyJSON), &derived); err != nil {
		t.Fatalf("decode derived JSON: %v (%s)", err, bodyJSON)
	}
	for _, want := range []string{"active_goals", "lease_status", "omitted_goals"} {
		if _, ok := header[want]; !ok {
			t.Fatalf("header missing %q: %v", want, header)
		}
	}
	for _, forbidden := range []string{"open_and_running_intents", "open_hypotheses", "capabilities_held", "capabilities_required", "last_facts", "last_findings", "omitted_intents", "ledger_totals"} {
		if _, ok := header[forbidden]; ok {
			t.Fatalf("header unexpectedly contains derived field %q", forbidden)
		}
	}
	if got := len(header["active_goals"].([]any)); got != expectGoals {
		t.Fatalf("header active_goals len = %d, want %d", got, expectGoals)
	}
	if got := int(header["omitted_goals"].(float64)); got != omittedGoals {
		t.Fatalf("header omitted_goals = %d, want %d", got, omittedGoals)
	}
	for _, want := range []string{"open_and_running_intents", "open_hypotheses", "capabilities_held", "capabilities_required", "last_facts", "last_findings", "omitted_intents", "ledger_totals"} {
		if _, ok := derived[want]; !ok {
			t.Fatalf("derived missing %q: %v", want, derived)
		}
	}
	if _, ok := derived["active_goals"]; ok {
		t.Fatalf("derived unexpectedly contains operator field active_goals")
	}
	if _, ok := derived["omitted_goals"]; ok {
		t.Fatalf("derived unexpectedly contains operator field omitted_goals")
	}
	if got := int(derived["omitted_intents"].(float64)); got != omittedIntents {
		t.Fatalf("derived omitted_intents = %d, want %d", got, omittedIntents)
	}
	totals, _ := derived["ledger_totals"].(map[string]any)
	for key, want := range map[string]int{"open_hypotheses": hypCount, "capabilities_held": capPerGroup, "capabilities_required": capPerGroup} {
		if got, _ := totals[key].(float64); int(got) != want {
			t.Fatalf("derived ledger_totals[%s] = %v, want %d", key, totals[key], want)
		}
	}

	// Zero omission counts stay backwards-compatible: omitted from JSON and render.
	empty := TaskBrief{
		ActiveGoals:           []map[string]any{},
		OpenAndRunningIntents: []map[string]any{},
		LeaseStatus:           []intercept.LeaseStatus{},
		OpenHypotheses:        []map[string]any{},
		CapabilitiesHeld:      []map[string]any{},
		CapabilitiesRequired:  []map[string]any{},
		LastFacts:             []map[string]any{},
		LastFindings:          []map[string]any{},
	}
	emptyJSON, err := json.Marshal(empty)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(emptyJSON), "omitted_") {
		t.Fatalf("zero-value TaskBrief should omit omission counts: %s", emptyJSON)
	}
	if renderedEmpty := renderWorkerTaskBrief(empty, newDataEnvelope()); strings.Contains(renderedEmpty, "omitted_") {
		t.Fatalf("zero-omission render should not emit omitted counts: %s", renderedEmpty)
	}
}

func TestTaskBriefExcludesAbandonedGoalsAndCountsBlankOmissions(t *testing.T) {
	d := testDB(t)
	t.Cleanup(func() { _ = d.Close() })
	task, err := d.CreateTaskWithOptions("task-brief-goal-state-test", "https://edge.lab.local", db.TaskCreateOptions{})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = d.DeleteTask(task.ID) })

	store := d.Exploration(task.ExplorationID)
	rootID, err := store.AddGoal(map[string]any{"text": "Original root goal"}, "operator")
	if err != nil {
		t.Fatal(err)
	}
	// Blank open goal must be excluded from both ActiveGoals and OmittedGoals.
	if _, err := store.AddGoal(map[string]any{"text": "   "}, "operator"); err != nil {
		t.Fatal(err)
	}
	// 20 newer abandoned (settled) goals must NOT displace the open goal.
	for i := 0; i < 20; i++ {
		gid, err := store.AddGoal(map[string]any{"text": "Waived goal " + itoa(int64(i))}, "operator")
		if err != nil {
			t.Fatal(err)
		}
		if err := store.SetNodeState(gid, "abandoned"); err != nil {
			t.Fatal(err)
		}
	}

	ts := NewToolSet(store, "work#3")
	brief := ts.taskBriefData(t.Context())
	if len(brief.ActiveGoals) != 1 || brief.ActiveGoals[0]["id"] != rootID {
		t.Fatalf("ActiveGoals = %+v, want only root open goal #%d", brief.ActiveGoals, rootID)
	}
	if brief.OmittedGoals != 0 {
		t.Fatalf("OmittedGoals = %d, want 0 (blank open goal excluded from count)", brief.OmittedGoals)
	}

	// Adding 20 more open sub-goals must still retain the original root goal
	// first and report exact OmittedGoals across non-empty open goals.
	for i := 0; i < 20; i++ {
		if _, err := store.AddGoal(map[string]any{"text": "Sub-goal " + itoa(int64(i))}, "planner"); err != nil {
			t.Fatal(err)
		}
	}
	brief2 := ts.taskBriefData(t.Context())
	if len(brief2.ActiveGoals) != taskBriefMaxGoals {
		t.Fatalf("len(ActiveGoals) = %d, want %d", len(brief2.ActiveGoals), taskBriefMaxGoals)
	}
	if brief2.ActiveGoals[0]["id"] != rootID {
		t.Fatalf("ActiveGoals[0] = %+v, want original root goal #%d preserved first", brief2.ActiveGoals[0], rootID)
	}
	if wantOmitted := 21 - taskBriefMaxGoals; brief2.OmittedGoals != wantOmitted {
		t.Fatalf("OmittedGoals = %d, want %d", brief2.OmittedGoals, wantOmitted)
	}
}

type captureLaunchPromptProvider struct {
	mu       sync.Mutex
	userText string
}

func (p *captureLaunchPromptProvider) record(req llm.CompletionRequest) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.userText != "" {
		return
	}
	var b strings.Builder
	for _, m := range req.Messages {
		if m.Role == llm.RoleUser {
			for _, cb := range m.Content {
				b.WriteString(cb.Text)
			}
			b.WriteByte('\n')
		}
	}
	p.userText = b.String()
}

func (p *captureLaunchPromptProvider) firstUserText() string {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.userText
}

func (p *captureLaunchPromptProvider) Complete(_ context.Context, req llm.CompletionRequest) (llm.Message, string, llm.Usage, error) {
	p.record(req)
	return llm.Message{Role: llm.RoleAssistant, Content: []llm.ContentBlock{llm.TextBlock("done")}}, "end_turn", llm.Usage{}, nil
}

func (p *captureLaunchPromptProvider) Stream(_ context.Context, req llm.CompletionRequest) iter.Seq2[llm.StreamEvent, error] {
	p.record(req)
	return func(yield func(llm.StreamEvent, error) bool) {
		yield(llm.StreamEvent{Type: llm.SETextDelta, Text: "done"}, nil)
		yield(llm.StreamEvent{Type: llm.SEMessageDelta, StopReason: "end_turn"}, nil)
	}
}
