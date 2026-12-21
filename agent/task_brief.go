package agent

import (
	"context"
	"encoding/json"
	"fmt"
	"net/url"
	"regexp"
	"strconv"
	"strings"

	"github.com/Autumn-27/artex/db"
	"github.com/Autumn-27/artex/intercept"
	actool "github.com/Autumn-27/norma/tool"
)

// TaskBrief is a compact coordination snapshot giving a worker immediate visibility
// into active goals, live intents and their worker holders, host mutation leases,
// open hypotheses/capabilities, and the latest 5 facts/findings — eliminating turns
// spent reading peer worker traces just to coordinate.
type TaskBrief struct {
	ActiveGoals           []map[string]any        `json:"active_goals"`
	OpenAndRunningIntents []map[string]any        `json:"open_and_running_intents"`
	LeaseStatus           []intercept.LeaseStatus `json:"lease_status"`
	OpenHypotheses        []map[string]any        `json:"open_hypotheses"`
	CapabilitiesHeld      []map[string]any        `json:"capabilities_held"`
	CapabilitiesRequired  []map[string]any        `json:"capabilities_required"`
	LedgerTotals          map[string]int          `json:"ledger_totals"` // size of the lists above shown only in part
	LastFacts             []map[string]any        `json:"last_facts"`
	LastFindings          []map[string]any        `json:"last_findings"`

	// Omission counts keep display caps truthful without bloating the brief.
	// All are omitempty so zero-valued briefs render identically to before.
	// The hypothesis and capability lists report their size in LedgerTotals.
	OmittedGoals   int `json:"omitted_goals,omitempty"`
	OmittedIntents int `json:"omitted_intents,omitempty"`
}

const (
	taskBriefRecentCap         = 5
	taskBriefMaxGoals          = 15
	taskBriefMaxIntents        = 20
	taskBriefMaxOpenHypotheses = 15
	taskBriefMaxCapabilities   = 15
	taskBriefMaxFieldRunes     = 150
)

// taskBriefTruncateRunes UTF-8-safely caps s to max runes including the
// trailing ellipsis. Unlike truncOutput it never appends a get_worker_output
// hint, which is misleading for graph and task_brief fields.
func taskBriefTruncateRunes(s string, max int) string {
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

// taskBriefBoundEntries copies up to limit entries without mutating the caller's
// slice or maps, truncating only the named string fields to taskBriefMaxFieldRunes.
// It returns the copied entries and the number of omitted entries.
func taskBriefBoundEntries(entries []map[string]any, limit int, fields ...string) ([]map[string]any, int) {
	if limit < 0 {
		limit = 0
	}
	kept := len(entries)
	if kept > limit {
		kept = limit
	}
	out := make([]map[string]any, 0, kept)
	fieldSet := make(map[string]struct{}, len(fields))
	for _, f := range fields {
		fieldSet[f] = struct{}{}
	}
	for _, src := range entries[:kept] {
		dst := make(map[string]any, len(src))
		for k, v := range src {
			if _, ok := fieldSet[k]; ok {
				if s, ok := v.(string); ok {
					v = taskBriefTruncateRunes(s, taskBriefMaxFieldRunes)
				}
			}
			dst[k] = v
		}
		out = append(out, dst)
	}
	omitted := len(entries) - kept
	return out, omitted
}

func (t *ToolSet) taskBriefData(ctx context.Context) TaskBrief {
	brief := TaskBrief{
		ActiveGoals:           []map[string]any{},
		OpenAndRunningIntents: []map[string]any{},
		LeaseStatus:           []intercept.LeaseStatus{},
		OpenHypotheses:        []map[string]any{},
		CapabilitiesHeld:      []map[string]any{},
		CapabilitiesRequired:  []map[string]any{},
		LedgerTotals:          map[string]int{},
		LastFacts:             []map[string]any{},
		LastFindings:          []map[string]any{},
	}

	sg := t.statefulGuard
	if sg == nil {
		sg = intercept.StatefulGuardFromContext(ctx)
	}
	taskIDStr := ""
	if t.taskID > 0 {
		taskIDStr = strconv.FormatInt(t.taskID, 10)
	}
	if actor, ok := intercept.StatefulActorFromContext(ctx); ok && actor.TaskID != "" {
		taskIDStr = actor.TaskID
	}
	if intercept.StatefulGuardEnabled() && sg != nil && taskIDStr != "" {
		brief.LeaseStatus = sg.LeaseStatuses(taskIDStr, "")
	}

	if t.ts == nil {
		return brief
	}

	if goals, totalGoals, err := t.ts.NodesPage(db.NodeFilter{Kinds: []string{db.KindGoal}, States: []string{"open"}}, 1, taskBriefMaxGoals); err == nil {
		for _, g := range goals {
			var p map[string]any
			_ = json.Unmarshal(g.Payload, &p)
			txt, _ := p["text"].(string)
			txt = strings.TrimSpace(txt)
			if txt == "" {
				continue
			}
			brief.ActiveGoals = append(brief.ActiveGoals, map[string]any{
				"id":      g.ID,
				"state":   g.State,
				"summary": taskBriefTruncateRunes(txt, taskBriefMaxFieldRunes),
			})
		}
		if totalGoals > len(brief.ActiveGoals) {
			brief.OmittedGoals = totalGoals - len(brief.ActiveGoals)
		}
	}

	if intents, totalIntents, err := t.ts.NodesPage(db.NodeFilter{Kinds: []string{db.KindIntent}, States: []string{"open", "running", "paused"}}, 1, taskBriefMaxIntents); err == nil {
		for _, in := range intents {
			var p map[string]any
			_ = json.Unmarshal(in.Payload, &p)
			summ, _ := p["summary"].(string)
			entry := map[string]any{
				"id":      in.ID,
				"state":   in.State,
				"summary": taskBriefTruncateRunes(strings.TrimSpace(summ), taskBriefMaxFieldRunes),
			}
			if in.Owner != "" {
				entry["holder"] = taskBriefTruncateRunes(in.Owner, taskBriefMaxFieldRunes)
			}
			brief.OpenAndRunningIntents = append(brief.OpenAndRunningIntents, entry)
		}
		if totalIntents > len(intents) {
			brief.OmittedIntents = totalIntents - len(intents)
		}
	}

	put := func(key string, dst *[]map[string]any, list []map[string]any, limit int, fields ...string) {
		if len(list) == 0 {
			return
		}
		shown, omitted := taskBriefBoundEntries(list, limit, fields...)
		*dst = shown
		if omitted > 0 {
			brief.LedgerTotals[key] = len(list)
		}
	}
	openHyp, _ := t.hypothesisOverview()
	put("open_hypotheses", &brief.OpenHypotheses, openHyp, taskBriefMaxOpenHypotheses, "hypothesis", "direction")
	heldCap, reqCap, _ := t.capabilityOverview()
	put("capabilities_held", &brief.CapabilitiesHeld, heldCap, taskBriefMaxCapabilities, "holder", "verb", "object", "precondition", "evidence")
	put("capabilities_required", &brief.CapabilitiesRequired, reqCap, taskBriefMaxCapabilities, "holder", "verb", "object", "precondition", "evidence")

	if facts, err := t.ts.ListByKind(db.KindFact, 100); err == nil {
		for _, f := range facts {
			if len(brief.LastFacts) >= taskBriefRecentCap {
				break
			}
			if _, ok := isHypothesisNode(f); ok {
				continue
			}
			if _, ok := isCapabilityNode(f); ok {
				continue
			}
			cf := compactFact(f)
			summ, _ := cf["summary"].(string)
			entry := map[string]any{
				"id":      f.ID,
				"summary": taskBriefTruncateRunes(strings.TrimSpace(summ), taskBriefMaxFieldRunes),
			}
			if outcome, ok := cf["outcome"]; ok {
				entry["outcome"] = outcome
			}
			if scope, ok := cf["observation_scope"]; ok {
				entry["observation_scope"] = scope
			}
			if warn, ok := cf["scope_warning"]; ok {
				entry["scope_warning"] = warn
			}
			brief.LastFacts = append(brief.LastFacts, entry)
		}
	}

	if findings, err := t.ts.ListByKind(db.KindFinding, 25); err == nil {
		for _, fd := range findings {
			if len(brief.LastFindings) >= taskBriefRecentCap {
				break
			}
			var fp map[string]any
			_ = json.Unmarshal(fd.Payload, &fp)
			summ, _ := fp["summary"].(string)
			brief.LastFindings = append(brief.LastFindings, map[string]any{
				"id":      fd.ID,
				"summary": taskBriefTruncateRunes(strings.TrimSpace(summ), taskBriefMaxFieldRunes),
			})
		}
	}

	return brief
}

func renderWorkerTaskBrief(brief TaskBrief, env dataEnvelope) string {
	// Keep operator goals and guard lease statuses structured; wrap agent/target
	// summaries inside env so derived content never leaves the data envelope.
	headerData := map[string]any{
		"active_goals": brief.ActiveGoals,
		"lease_status": brief.LeaseStatus,
	}
	if brief.OmittedGoals > 0 {
		headerData["omitted_goals"] = brief.OmittedGoals
	}
	derivedData := map[string]any{
		"open_and_running_intents": brief.OpenAndRunningIntents,
		"open_hypotheses":          brief.OpenHypotheses,
		"capabilities_held":        brief.CapabilitiesHeld,
		"capabilities_required":    brief.CapabilitiesRequired,
		"ledger_totals":            brief.LedgerTotals,
		"last_facts":               brief.LastFacts,
		"last_findings":            brief.LastFindings,
	}
	if brief.OmittedIntents > 0 {
		derivedData["omitted_intents"] = brief.OmittedIntents
	}
	hb, err1 := json.Marshal(headerData)
	dbBytes, err2 := json.Marshal(derivedData)
	if err1 != nil || err2 != nil {
		return ""
	}
	return "\n\n[task_brief (live coordination summary — avoid reading peer traces unless debugging)]:\n" +
		string(hb) + "\n" +
		env.wrap("task_brief", string(dbBytes))
}

func (t *ToolSet) taskBriefTool() actool.CoreTool {
	return readTool("task_brief",
		"Read a compact task coordination summary: active goals, open/running intents and holders, live host lease_status, open hypotheses and capabilities, and the latest 5 facts and findings with ids and one-line summaries. Use this instead of reading peer worker traces to coordinate.",
		obj(map[string]any{}),
		func(ctx context.Context, _ json.RawMessage) (actool.Result, error) {
			return jsonResult(t.taskBriefData(ctx))
		})
}

var mutatingIntentSummaryRe = regexp.MustCompile(`(?i)\b(post|put|patch|delete|mutate|upload|deploy|create|update|modify|submit|register|renew|retire|rotate|revoke|write|overwrite|tamper|exploit|trigger)\b`)

func intentLooksMutating(summary string) bool {
	return mutatingIntentSummaryRe.MatchString(summary)
}

func (t *ToolSet) extractIntentTargetHosts(it intentItem) []string {
	seen := map[string]bool{}
	var hosts []string
	add := func(h string) {
		h = strings.ToLower(strings.TrimSuffix(strings.TrimSpace(h), "."))
		if h == "" || seen[h] {
			return
		}
		seen[h] = true
		hosts = append(hosts, h)
	}
	for _, raw := range probeURLRe.FindAllString(it.Summary, 8) {
		if u, err := url.Parse(strings.TrimRight(raw, `.,;:'")`)); err == nil && u.Hostname() != "" {
			add(u.Hostname())
		}
	}
	if t.as != nil {
		if ids := pidList(it.AssetIDs); len(ids) > 0 {
			if assets, err := t.as.GetByIDs(ids); err == nil {
				for _, a := range assets {
					if a == nil {
						continue
					}
					if a.Domain != "" {
						add(a.Domain)
					}
					if a.URL != "" {
						if u, perr := url.Parse(a.URL); perr == nil && u.Hostname() != "" {
							add(u.Hostname())
						}
					}
					if a.IP != "" {
						add(a.IP)
					}
				}
			}
		}
	}
	return hosts
}

// checkActiveLeaseForNewIntent prevents the planner from queuing a competing
// mutating intent against a host with an active (non-stale) mutation lease,
// unless the intent is read-only or explicitly sets wait_for_lease=true.
func (t *ToolSet) checkActiveLeaseForNewIntent(it intentItem) error {
	if !intercept.StatefulGuardEnabled() || t.statefulGuard == nil || t.taskID <= 0 {
		return nil
	}
	if !intentLooksMutating(it.Summary) {
		return nil
	}
	if it.WaitForLease {
		return nil
	}
	taskIDStr := strconv.FormatInt(t.taskID, 10)
	hosts := t.extractIntentTargetHosts(it)
	for _, h := range hosts {
		for _, ls := range t.statefulGuard.LeaseStatuses(taskIDStr, h) {
			if ls.Stale {
				continue
			}
			return fmt.Errorf(
				"host %s has an active mutation lease held by intent #%d (held %ds, last heartbeat %ds ago): pick a read-only direction, wait for intent #%d to finish, or set wait_for_lease: true on add_intent",
				ls.Host, ls.HolderIntentID, ls.AgeSeconds, ls.LastHeartbeatAgeSeconds, ls.HolderIntentID,
			)
		}
	}
	return nil
}
