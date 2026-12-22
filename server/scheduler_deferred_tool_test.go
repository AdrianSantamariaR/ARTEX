package server

import (
	"testing"

	"github.com/Autumn-27/artex/db"
)

// A deferred or MCP tool is recorded under its wrapper: a trigger on the tool
// that ran must still fire, and one on the wrapper keeps firing.
func TestToolCallTriggerMatchesDeferredTool(t *testing.T) {
	wrapped := db.TaskEvent{Tool: "ExecuteExtraTool", ToolInput: `{"tool_name":"ingest_scan_output","params":{"path":"scan.xml"}}`}
	for _, tc := range []struct {
		name  string
		event db.TaskEvent
		tools []string
		tool  string
		want  bool
	}{
		{"inner tool", wrapped, []string{"Ingest_Scan_Output"}, "ingest_scan_output", true},
		{"wrapper", wrapped, []string{"ExecuteExtraTool"}, "ingest_scan_output", true},
		{"another tool", wrapped, []string{"ingest_bbot"}, "ingest_scan_output", false},
		{"direct call", db.TaskEvent{Tool: "Bash", ToolInput: `{"command":"id"}`}, []string{"bash"}, "Bash", true},
		{"input not recorded", db.TaskEvent{Tool: "ExecuteExtraTool"}, []string{"ExecuteExtraTool"}, "ExecuteExtraTool", true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if got := calledTool(tc.event); got != tc.tool {
				t.Errorf("calledTool = %q, want %q", got, tc.tool)
			}
			if got := toolCallMatches(tc.tools, tc.event); got != tc.want {
				t.Errorf("toolCallMatches(%v) = %v, want %v", tc.tools, got, tc.want)
			}
		})
	}
}
