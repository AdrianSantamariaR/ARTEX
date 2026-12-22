package agent

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/Autumn-27/artex/db"
	"github.com/Autumn-27/artex/sandbox"
)

func TestArtifactSpecUsesContainerWorkdirInSandbox(t *testing.T) {
	SetSandboxExecutor(&SandboxExecutor{Mode: sandbox.ModeRequired})
	t.Cleanup(func() { SetSandboxExecutor(nil) })
	got := artifactSpec("/app/data/tasks/t1/main")
	if !strings.Contains(got, "/workspace/main") {
		t.Fatalf("artifactSpec = %q, want the container work dir", got)
	}
	if strings.Contains(got, "/app/data/tasks") {
		t.Fatalf("artifactSpec leaks the host path: %q", got)
	}
}

func TestArtifactSpecKeepsHostPathOutsideSandbox(t *testing.T) {
	SetSandboxExecutor(nil)
	got := artifactSpec("/app/data/tasks/t1/main")
	if !strings.Contains(got, "/app/data/tasks/t1/main") {
		t.Fatalf("artifactSpec = %q, want the host work dir", got)
	}
	if strings.Contains(got, "container path") {
		t.Fatalf("artifactSpec claims a container path outside sandbox mode: %q", got)
	}
}

func TestWorkerArtifactSpecUsesContainerWorkdirInSandbox(t *testing.T) {
	SetSandboxExecutor(&SandboxExecutor{Mode: sandbox.ModeRequired})
	t.Cleanup(func() { SetSandboxExecutor(nil) })
	got := workerArtifactSpec("/app/data/tasks/t1/i10")
	if !strings.Contains(got, "/workspace/i10") {
		t.Fatalf("workerArtifactSpec = %q, want the container work dir", got)
	}
	if !strings.Contains(got, "container path for shell commands only") {
		t.Fatalf("workerArtifactSpec missing container-path caveat: %q", got)
	}
	if strings.Contains(got, "/app/data/tasks") {
		t.Fatalf("workerArtifactSpec leaks the host path: %q", got)
	}
}

// With the cache prefix on (default), the per-intent artifact rules are part of
// the SystemReminderFunc mandate, never the task-static system prompt, so the
// system prompt stays identical across sibling workers.
func TestWorkerArtifactSpecLivesInReminderNotStaticSystem(t *testing.T) {
	for _, sandboxOn := range []bool{false, true} {
		if sandboxOn {
			SetSandboxExecutor(&SandboxExecutor{Mode: sandbox.ModeRequired})
		} else {
			SetSandboxExecutor(nil)
		}
		t.Cleanup(func() { SetSandboxExecutor(nil) })

		runDir := "/app/data/tasks/t1/i10"
		intent := &db.Node{ID: 10, Payload: json.RawMessage(`{"summary":"probe auth"}`)}
		staticSys := workerStaticSystem("", "", "/app/data", nil, false)
		reminder := workerIntentReminder(runDir, intent)

		wantDir := "/app/data/tasks/t1/i10"
		if sandboxOn {
			wantDir = "/workspace/i10"
		}
		if !strings.Contains(reminder, "Intermediate artifact output rules") || !strings.Contains(reminder, wantDir) {
			t.Errorf("sandbox=%v reminder missing artifact rules for %q: %q", sandboxOn, wantDir, reminder)
		}
		if strings.Contains(staticSys, "Intermediate artifact output rules") || strings.Contains(staticSys, wantDir) || strings.Contains(staticSys, "/app/data/tasks") {
			t.Errorf("sandbox=%v static system unexpectedly contains per-intent artifact paths", sandboxOn)
		}
		if sandboxOn && strings.Contains(reminder, "/app/data/tasks") {
			t.Errorf("sandbox=%v reminder leaks host path: %q", sandboxOn, reminder)
		}
	}
}
