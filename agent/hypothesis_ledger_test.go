package agent

import (
	"context"
	"encoding/json"
	"strings"
	"testing"

	"github.com/Autumn-27/artex/db"
)

func TestHypothesisLedgerOverviewAndClosedVariantRejection(t *testing.T) {
	ts := guardTaskStore(t)
	tsx := NewToolSet(ts, "planner")

	// 1. Create an open hypothesis and close it with close_reason.
	res, err := tsx.upsertHypothesis().Call(context.Background(), json.RawMessage(`{
		"hypothesis":"X-Estate-Peer accepts seed fingerprint",
		"direction":"Probe X-Estate-Peer with seed fingerprints",
		"status":"open"
	}`), nil)
	if err != nil || res.IsError {
		t.Fatalf("create hypothesis failed: %v %s", err, res.Flatten())
	}
	var created struct {
		ID int64 `json:"id"`
	}
	if err := json.Unmarshal([]byte(res.Flatten()), &created); err != nil || created.ID <= 0 {
		t.Fatalf("parse created hypothesis: %v (%s)", err, res.Flatten())
	}

	closeBody, _ := json.Marshal(map[string]any{
		"id":           created.ID,
		"status":       "closed",
		"close_reason": "negative_sweep_identical_responses",
	})
	if res := callGuardTool(t, tsx.upsertHypothesis(), string(closeBody)); res.IsError {
		t.Fatalf("close hypothesis failed: %s", res.Flatten())
	}

	// 2. graph_overview surfaces closed_hypotheses.
	ov := tsx.graphOverviewData()
	closed, _ := ov["closed_hypotheses"].([]map[string]any)
	if len(closed) != 1 || closed[0]["close_reason"] != "negative_sweep_identical_responses" {
		t.Fatalf("expected 1 closed hypothesis in overview, got %+v", ov["closed_hypotheses"])
	}

	// 3. add_intent rejects variants matching by hypothesis_id OR normalized direction.
	byID, _ := json.Marshal(map[string]any{
		"summary":       "Try another X-Estate-Peer header",
		"hypothesis_id": created.ID,
	})
	if res := callGuardTool(t, tsx.addIntent(), string(byID)); !res.IsError || !strings.Contains(res.Flatten(), "is closed") {
		t.Fatalf("expected closed hypothesis_id rejection, got: %s", res.Flatten())
	}

	byDir := `{"summary":"Probe X-Estate-Peer with seed fingerprints"}`
	if res := callGuardTool(t, tsx.addIntent(), byDir); !res.IsError || !strings.Contains(res.Flatten(), "is closed") {
		t.Fatalf("expected closed normalized-direction rejection, got: %s", res.Flatten())
	}

	// 4. Providing both new_evidence and reopen_reason reopens the hypothesis and creates the intent.
	reopen, _ := json.Marshal(map[string]any{
		"summary":       "Test X-Estate-Peer with enrolment token from contract",
		"hypothesis_id": created.ID,
		"new_evidence":  "GET /api/v1/contract returned enrolment_token",
		"reopen_reason": "enrolment record format differs from seed fingerprint",
	})
	if res := callGuardTool(t, tsx.addIntent(), string(reopen)); res.IsError {
		t.Fatalf("reopen add_intent failed: %s", res.Flatten())
	}
	ov2 := tsx.graphOverviewData()
	if openH, _ := ov2["open_hypotheses"].([]map[string]any); len(openH) != 1 {
		t.Fatalf("expected reopened hypothesis in open_hypotheses, got %+v", ov2["open_hypotheses"])
	}
}

func TestClosedHypothesisEnforcedBeyondMixedFactWindow(t *testing.T) {
	ts := guardTaskStore(t)
	tsx := NewToolSet(ts, "planner")

	res, err := tsx.upsertHypothesis().Call(context.Background(), json.RawMessage(`{
		"hypothesis":"X-Estate-Peer accepts seed fingerprint",
		"direction":"Probe X-Estate-Peer with seed fingerprints",
		"status":"open"
	}`), nil)
	if err != nil || res.IsError {
		t.Fatalf("create hypothesis failed: %v %s", err, res.Flatten())
	}
	var created struct {
		ID int64 `json:"id"`
	}
	if err := json.Unmarshal([]byte(res.Flatten()), &created); err != nil || created.ID <= 0 {
		t.Fatalf("parse created hypothesis: %v (%s)", err, res.Flatten())
	}
	closeBody, _ := json.Marshal(map[string]any{
		"id":           created.ID,
		"status":       "closed",
		"close_reason": "negative_sweep_identical_responses",
	})
	if res := callGuardTool(t, tsx.upsertHypothesis(), string(closeBody)); res.IsError {
		t.Fatalf("close hypothesis failed: %s", res.Flatten())
	}

	// Push the closed hypothesis out of ListByKind(KindFact, 500)'s window with
	// ordinary facts (newest-first by id) so only subtype-filtered paths can see it.
	for i := 0; i < 520; i++ {
		if _, err := ts.AddNode(db.KindFact, map[string]any{
			"summary": "ordinary exploration fact",
			"source":  "target_response",
		}, 0, "confirmed", "worker", nil); err != nil {
			t.Fatalf("add ordinary fact %d: %v", i, err)
		}
	}
	recent, err := ts.ListByKind(db.KindFact, 500)
	if err != nil {
		t.Fatal(err)
	}
	for _, n := range recent {
		if n.ID == created.ID {
			t.Fatalf("test setup invalid: hypothesis #%d still inside mixed 500-fact window", created.ID)
		}
	}
	hyps, err := ts.FactsBySubtype(db.FactSubtypeHypothesis)
	if err != nil || len(hyps) != 1 || hyps[0].ID != created.ID {
		t.Fatalf("FactsBySubtype(hypothesis) = %+v, err=%v; want hypothesis #%d", hyps, err, created.ID)
	}
	if _, closed := tsx.hypothesisOverview(); len(closed) != 1 || closed[0]["id"] != created.ID {
		t.Fatalf("hypothesisOverview lost closed hypothesis beyond mixed-fact window: %+v", closed)
	}

	// Explicit hypothesis_id must be enforced via direct node lookup even with an
	// unrelated summary and the hypothesis outside the mixed-fact window.
	byID, _ := json.Marshal(map[string]any{
		"summary":       "Inspect robots.txt for hidden paths",
		"hypothesis_id": created.ID,
	})
	if res := callGuardTool(t, tsx.addIntent(), string(byID)); !res.IsError || !strings.Contains(res.Flatten(), "is closed") {
		t.Fatalf("expected closed hypothesis_id rejection, got: %s", res.Flatten())
	}

	// Direction matching must also see the subtype-filtered closed hypothesis.
	byDir := `{"summary":"Probe X-Estate-Peer with seed fingerprints"}`
	if res := callGuardTool(t, tsx.addIntent(), byDir); !res.IsError || !strings.Contains(res.Flatten(), "is closed") {
		t.Fatalf("expected closed normalized-direction rejection beyond mixed-fact window, got: %s", res.Flatten())
	}

	// Reopening with evidence updates the hypothesis back to open.
	reopen, _ := json.Marshal(map[string]any{
		"summary":       "Inspect robots.txt for hidden paths",
		"hypothesis_id": created.ID,
		"new_evidence":  "GET /api/v1/contract returned enrolment_token",
		"reopen_reason": "enrolment record format differs from seed fingerprint",
	})
	if res := callGuardTool(t, tsx.addIntent(), string(reopen)); res.IsError {
		t.Fatalf("reopen add_intent failed: %s", res.Flatten())
	}
	open, closed := tsx.hypothesisOverview()
	if len(open) != 1 || open[0]["id"] != created.ID || len(closed) != 0 {
		t.Fatalf("reopened hypothesis overview wrong: open=%+v closed=%+v", open, closed)
	}
	node, err := ts.GetNode(created.ID)
	if err != nil || node == nil {
		t.Fatalf("get reopened hypothesis: %v", err)
	}
	var payload map[string]any
	if err := json.Unmarshal(node.Payload, &payload); err != nil || payload["status"] != "open" {
		t.Fatalf("reopened hypothesis payload status = %v, want open (err=%v)", payload["status"], err)
	}
}
