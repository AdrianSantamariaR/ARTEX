package agent

import (
	"os"
	"slices"
	"strings"

	"github.com/Autumn-27/artex/intercept"
	actool "github.com/Autumn-27/norma/tool"
)

// DeferRareToolsEnv toggles deferring rarely-used worker tools behind Norma's
// DeferredTools/ExecuteExtraTool mechanism (schema withheld, name listed in the
// cached static <available-deferred-tools> block). On by default; set to "0",
// "false", "off", or "no" to restore eager schemas.
const DeferRareToolsEnv = "ARTEX_DEFER_RARE_TOOLS"

// rareWorkerToolNames are the worker tools whose full JSON schemas are withheld
// from every request unless the model discovers and invokes them on demand.
// Core write-back/exploration tools are intentionally never listed here, nor are
// the worker trace tools: workers call them often enough that the discovery turn
// would cost more than their schemas save.
var rareWorkerToolNames = intercept.DeferredPlatformTools

func deferRareToolsEnabled() bool {
	switch strings.ToLower(strings.TrimSpace(os.Getenv(DeferRareToolsEnv))) {
	case "0", "false", "off", "no":
		return false
	}
	return true
}

// deferRareWorkerTools moves the rarely-used worker tool schemas into Norma's
// deferred-tool mechanism. It merges the matched names into def.Deferred and
// def.GlobalNames (deduplicated, sorted, without mutating the caller's slices)
// and unlocks them immediately when a shared UnlockSet exists. When def.Unlock
// is nil, Norma seeds a fresh UnlockSet with every DeferredTools entry unlocked.
func deferRareWorkerTools(tools []actool.CoreTool, def DeferredInfo) DeferredInfo {
	if !deferRareToolsEnabled() {
		return def
	}
	rare := make(map[string]bool, len(rareWorkerToolNames))
	for _, name := range rareWorkerToolNames {
		rare[name] = true
	}
	present := make(map[string]bool, len(rareWorkerToolNames))
	var matched []string
	for _, t := range tools {
		if t == nil {
			continue
		}
		name := t.Name()
		if rare[name] && !present[name] {
			present[name] = true
			matched = append(matched, name)
		}
	}
	if len(matched) == 0 {
		return def
	}
	slices.Sort(matched)
	def.Deferred = mergeDeferredNames(def.Deferred, matched)
	def.GlobalNames = mergeDeferredNames(def.GlobalNames, matched)
	if def.Unlock != nil {
		def.Unlock.Add(matched...)
	}
	return def
}

// mergeDeferredNames returns a new deduplicated, sorted slice containing existing
// plus added. The existing slice is never appended to or modified in place.
func mergeDeferredNames(existing, added []string) []string {
	if len(existing) == 0 && len(added) == 0 {
		return nil
	}
	out := make([]string, 0, len(existing)+len(added))
	seen := make(map[string]bool, len(existing)+len(added))
	add := func(name string) {
		if seen[name] {
			return
		}
		seen[name] = true
		out = append(out, name)
	}
	for _, name := range existing {
		add(name)
	}
	for _, name := range added {
		add(name)
	}
	slices.Sort(out)
	return out
}
