package agent

import (
	"context"
	"fmt"
	"os"
	"sort"
	"strings"
)

// PlannerCompactViewEnv enables the experimental compact planner context. It
// implements the "blackboard as dashboard, not reasoning interface" direction:
// the planner still gets the control state (goals, queue, frontier counts,
// findings, gate constants, leases), while historical graph lists are requested
// on demand through the existing read tools.
const PlannerCompactViewEnv = "ARTEX_PLANNER_COMPACT_VIEW"

// plannerCompactViewLeadSuffix tells the planner why some fields are absent so
// the missing lists are not read as an empty graph.
const plannerCompactViewLeadSuffix = "\n\n[Compact control-state view]: historical graph lists (recent facts, finished intents, cold digests, related tasks, planning continuations) are omitted from this round. Use graph_overview, list_facts, list_findings, list_planning_continuations or node_detail when you need historical detail."

func plannerCompactViewEnabled() bool {
	switch strings.ToLower(strings.TrimSpace(os.Getenv(PlannerCompactViewEnv))) {
	case "1", "true", "on", "yes":
		return true
	}
	return false
}

// plannerCompactSystemSuffix is appended to the code-owned tail of the planner
// system prompt when compact view mode is active so even customized prompts
// explicitly note that historical lists must be fetched on demand.
const plannerCompactSystemSuffix = "\n\n## Compact Control-State View\nThis round attaches only the compact control-state subset of graph_overview (task, goals, queue and frontier counts, active/paused intents, findings, coverage, guard state, and error flags), not the full snapshot. Historical lists (recent_facts, recent_done_intents, cold_digests, related_tasks, planning_continuations) are omitted from the launch message even if earlier instructions assume a full attached overview. Call graph_overview for the full snapshot, or use list_facts, list_findings, list_planning_continuations, or node_detail when you need historical detail."

// plannerControlOverviewKeys is the allowlist retained in compact mode. It keeps
// the task contract, goals, queue state, coverage signals, findings and guard
// state, and drops the growing history lists that the planner can query on demand.
var plannerControlOverviewKeys = []string{
	"task", "goals", "hints", "task_credentials", "task_credentials_note",
	"frontier_ready", "goals_total", "open_goals_total", "goals_order", "goals_count_error",
	"planning_continuations_error",
	"open_intents", "running_intents",
	"paused_intents", "paused_intents_total", "paused_intents_error", "paused_work_instruction",
	"frontier_open", "done_intents_total",
	"findings_total", "finding_list", "facts", "stagnation_warning", "unlocked_chains", "hypothesis_reassessment", "coverage",
	"capabilities_held", "capabilities_required", "capabilities_closed",
	"capabilities_held_total", "capabilities_required_total", "capabilities_closed_total",
	"gate_constants", "open_hypotheses", "closed_hypotheses", "mutation_leases",
	"gate_constants_total", "open_hypotheses_total", "closed_hypotheses_total",
}

// Compact planner display limits. The full graph_overview stays unchanged for
// workers and task_brief; compactPlannerControlOverview only diets what the
// planner receives each round so large graphs cannot bloat every planner call.
const (
	compactPlannerMaxClosedHypotheses     = 30
	compactPlannerMaxOpenHypotheses       = 30
	compactPlannerMaxCapabilitiesPerGroup = 30
	compactPlannerMaxHypothesisFieldRunes = 150
	compactPlannerMaxCapabilityFieldRunes = 150
	compactPlannerMaxCredentials          = 25
)

const compactPlannerCredentialsNote = "test accounts for this task; passwords are redacted in this compact planner view — workers retrieve full credentials via list_task_credentials; has_password=false / needs_registration=true means the account is not registered yet: register it with a strong unique password, then record it via save_task_credential before dispatching authenticated work"

// compactPlannerTruncateRunes UTF-8-safely caps s to max runes including the
// trailing ellipsis. Never use truncOutput here: its get_worker_output hint is
// misleading for graph fields.
func compactPlannerTruncateRunes(s string, max int) string {
	if max <= 0 {
		return ""
	}
	r := []rune(s)
	if len(r) <= max {
		return s
	}
	if max == 1 {
		return "…"
	}
	return string(r[:max-1]) + "…"
}

func compactPlannerMapSlice(v any) ([]map[string]any, bool) {
	switch xs := v.(type) {
	case []map[string]any:
		return xs, true
	case []any:
		out := make([]map[string]any, 0, len(xs))
		for _, item := range xs {
			if m, ok := item.(map[string]any); ok {
				out = append(out, m)
			}
		}
		return out, true
	case nil:
		return nil, true
	}
	return nil, false
}

func compactPlannerID(v any) (int64, bool) {
	switch n := v.(type) {
	case int:
		return int64(n), true
	case int32:
		return int64(n), true
	case int64:
		return n, true
	case float64:
		return int64(n), true
	}
	return 0, false
}

// compactPlannerBoundedRecords copies and diets a list of graph records
// (hypotheses or capabilities) without mutating the input maps: newest maxItems
// by id (input order fallback), with the named string fields UTF-8-truncated to
// maxFieldRunes.
func compactPlannerBoundedRecords(v any, maxItems, maxFieldRunes int, truncFields map[string]bool) ([]map[string]any, int) {
	entries, ok := compactPlannerMapSlice(v)
	if !ok {
		return nil, 0
	}
	total := len(entries)
	type indexedEntry struct {
		entry map[string]any
		id    int64
		hasID bool
	}
	ordered := make([]indexedEntry, len(entries))
	for i, entry := range entries {
		id, hasID := compactPlannerID(entry["id"])
		ordered[i] = indexedEntry{entry: entry, id: id, hasID: hasID}
	}
	allHaveIDs := true
	for _, e := range ordered {
		if !e.hasID {
			allHaveIDs = false
			break
		}
	}
	// The store returns newest first already; sorting stable-descending by id
	// keeps "newest N" true even for callers that assembled the list differently.
	if allHaveIDs {
		sort.SliceStable(ordered, func(i, j int) bool {
			return ordered[i].id > ordered[j].id
		})
	}
	keep := total
	if keep > maxItems {
		keep = maxItems
	}
	out := make([]map[string]any, 0, keep)
	for i := 0; i < keep; i++ {
		src := ordered[i].entry
		dst := make(map[string]any, len(src))
		for k, val := range src {
			if truncFields[k] {
				if s, ok := val.(string); ok {
					dst[k] = compactPlannerTruncateRunes(s, maxFieldRunes)
					continue
				}
			}
			dst[k] = val
		}
		out = append(out, dst)
	}
	return out, total
}

var (
	compactHypothesisTruncFields = map[string]bool{
		"hypothesis":   true,
		"direction":    true,
		"close_reason": true,
	}
	compactCapabilityTruncFields = map[string]bool{
		"holder":       true,
		"verb":         true,
		"object":       true,
		"precondition": true,
		"evidence":     true,
		"close_reason": true,
	}
)

// compactPlannerClosedHypotheses copies and diets closed_hypotheses entries
// without mutating the input maps: newest 30 by id (input order fallback),
// hypothesis/direction/close_reason capped at 150 runes.
func compactPlannerClosedHypotheses(v any) ([]map[string]any, int) {
	return compactPlannerBoundedRecords(v, compactPlannerMaxClosedHypotheses, compactPlannerMaxHypothesisFieldRunes, compactHypothesisTruncFields)
}

// compactPlannerTaskCredentials redacts plaintext passwords and free-form notes
// for the planner compact view while preserving source so origin framing still
// splits operator and agent credentials. Operator credentials are preserved
// ahead of agent ones when the list must be capped.
func compactPlannerTaskCredentials(v any) ([]map[string]any, int) {
	entries, ok := compactPlannerMapSlice(v)
	if !ok {
		return nil, 0
	}
	total := len(entries)
	ordered := make([]map[string]any, 0, total)
	nonAgent := make([]map[string]any, 0, total)
	agent := make([]map[string]any, 0, total)
	for _, src := range entries {
		password, hasRawPassword := src["password"].(string)
		hasPassword := password != ""
		if !hasRawPassword {
			if existing, ok := src["has_password"].(bool); ok {
				hasPassword = existing
			}
		}
		source, _ := src["source"].(string)
		// Free-form notes (both agent-authored and operator-authored) can carry
		// bearer tokens, cookies, or passwords; omit them completely from the
		// planner compact view. Workers still receive full credentials and notes
		// via list_task_credentials and worker_projection.
		dst := map[string]any{
			"domain":             src["domain"],
			"username":           src["username"],
			"source":             src["source"],
			"has_password":       hasPassword,
			"needs_registration": !hasPassword,
		}
		if source == agentCredentialSource {
			agent = append(agent, dst)
		} else {
			nonAgent = append(nonAgent, dst)
		}
		ordered = append(ordered, dst)
	}
	if total > compactPlannerMaxCredentials {
		prioritized := make([]map[string]any, 0, total)
		prioritized = append(prioritized, nonAgent...)
		prioritized = append(prioritized, agent...)
		return prioritized[:compactPlannerMaxCredentials], total
	}
	return ordered, total
}

// compactLedgerTotal returns the size of a ledger whose overview list putLedger
// may already have cut: its recorded total, or the length of the list.
func compactLedgerTotal(full map[string]any, key string, listed int) int {
	if total, ok := full[key+"_total"].(int); ok && total > listed {
		return total
	}
	return listed
}

// compactPlannerControlOverview returns the allowlisted control-state subset of a
// full graph overview, with the planner-facing hypothesis and credential blocks
// compacted/redacted into newly allocated maps and slices. It never mutates the
// input map or its nested maps/slices.
func compactPlannerControlOverview(full map[string]any) map[string]any {
	out := make(map[string]any, len(plannerControlOverviewKeys))
	for _, key := range plannerControlOverviewKeys {
		value, ok := full[key]
		if !ok {
			continue
		}
		switch key {
		case "closed_hypotheses":
			list, total := compactPlannerClosedHypotheses(value)
			total = compactLedgerTotal(full, key, total)
			out[key] = list
			out["closed_hypotheses_total"] = total
			if total > compactPlannerMaxClosedHypotheses {
				omitted := total - compactPlannerMaxClosedHypotheses
				out["closed_hypotheses_omitted"] = omitted
				out["closed_hypotheses_note"] = fmt.Sprintf("showing newest %d of %d closed hypotheses (%d omitted); kept entries retain id for node_detail(id) or graph_overview", compactPlannerMaxClosedHypotheses, total, omitted)
			}
		case "open_hypotheses":
			list, total := compactPlannerBoundedRecords(value, compactPlannerMaxOpenHypotheses, compactPlannerMaxHypothesisFieldRunes, compactHypothesisTruncFields)
			total = compactLedgerTotal(full, key, total)
			out[key] = list
			out["open_hypotheses_total"] = total
			if total > compactPlannerMaxOpenHypotheses {
				omitted := total - compactPlannerMaxOpenHypotheses
				out["open_hypotheses_omitted"] = omitted
				out["open_hypotheses_note"] = fmt.Sprintf("showing newest %d of %d open hypotheses (%d omitted); kept entries retain id for node_detail(id) or graph_overview", compactPlannerMaxOpenHypotheses, total, omitted)
			}
		case "capabilities_held", "capabilities_required", "capabilities_closed":
			list, total := compactPlannerBoundedRecords(value, compactPlannerMaxCapabilitiesPerGroup, compactPlannerMaxCapabilityFieldRunes, compactCapabilityTruncFields)
			total = compactLedgerTotal(full, key, total)
			out[key] = list
			out[key+"_total"] = total
			if total > compactPlannerMaxCapabilitiesPerGroup {
				omitted := total - compactPlannerMaxCapabilitiesPerGroup
				out[key+"_omitted"] = omitted
				out[key+"_note"] = fmt.Sprintf("showing newest %d of %d %s (%d omitted); kept entries retain id for node_detail(id) or graph_overview", compactPlannerMaxCapabilitiesPerGroup, total, key, omitted)
			}
		case "task_credentials":
			list, total := compactPlannerTaskCredentials(value)
			out[key] = list
			out["task_credentials_total"] = total
			if total > compactPlannerMaxCredentials {
				out["task_credentials_omitted"] = total - compactPlannerMaxCredentials
			}
			out["task_credentials_note"] = compactPlannerCredentialsNote
		case "task_credentials_note":
			if _, hasCreds := full["task_credentials"]; !hasCreds {
				out[key] = value
			}
		default:
			out[key] = value
		}
	}
	return out
}

// compactPlanningFocusOverview keeps the control-state goal counts and
// continuation error flag from planningFocusOverview while discarding the
// planning_continuations list itself in compact planner mode.
func (t *ToolSet) compactPlanningFocusOverview(ctx context.Context, out map[string]any) {
	total, open, err := t.ts.PlanningGoalCounts(ctx)
	if err != nil {
		out["goals_count_error"] = "Goal counts unavailable; do not infer completion from the recent window."
	} else {
		out["goals_total"] = total
		out["open_goals_total"] = open
		out["goals_order"] = "open goals first; if open_goals_total exceeds visible open entries, use list_goals with state=open and pagination"
	}
	if _, err := t.planningContinuations(ctx, 0, 1, ""); err != nil {
		out["planning_continuations_error"] = "Continuation candidates unavailable; a missing view is not completion."
	}
}

// plannerOverviewData selects the planner's overview payload for one round and
// reports whether compact mode was used.
func plannerOverviewData(ctx context.Context, tsx *ToolSet) (map[string]any, bool) {
	if !plannerCompactViewEnabled() {
		return compactPlannerOverviewHistory(tsx.graphOverviewDataFor(ctx, true)), false
	}
	return compactPlannerControlOverview(tsx.graphOverviewDataCompact(ctx)), true
}

func appendCompactPlannerLead(lead string, compact bool) string {
	if !compact {
		return lead
	}
	return lead + plannerCompactViewLeadSuffix
}

func plannerCompactSystemNote(compact bool) string {
	if !compact {
		return ""
	}
	return plannerCompactSystemSuffix
}
