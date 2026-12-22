package agent

import (
	"strings"
	"testing"
)

// The Grep schema offers globs such as "*.{ts,tsx}" and "**/*.tsx".
func TestConfinedGrepGlobForms(t *testing.T) {
	f := newConfinedFixture(t)
	for _, p := range []string{"top.ts", "web/app.tsx", "web/lib/util.ts", "web/lib/util.js"} {
		if res := f.call(t, "Write", map[string]any{"file_path": p, "content": "needle\n"}); res.IsError {
			t.Fatal(res.Flatten())
		}
	}
	for _, c := range []struct {
		glob, path, want string
	}{
		{glob: "*.ts", want: "top.ts web/lib/util.ts"},
		{glob: "*.{ts,tsx}", want: "top.ts web/app.tsx web/lib/util.ts"},
		{glob: "**/*.tsx", want: "web/app.tsx"},
		{glob: "web/**/*.ts", want: "web/lib/util.ts"},
		{glob: "lib/*.{js,ts}", path: "web", want: "lib/util.js lib/util.ts"},
	} {
		res := f.call(t, "Grep", map[string]any{"pattern": "needle", "glob": c.glob, "path": c.path})
		if got := strings.Join(strings.Fields(res.Flatten()), " "); got != c.want {
			t.Errorf("Grep glob %q path %q = %q, want %q", c.glob, c.path, got, c.want)
		}
	}
}

func TestExpandBraces(t *testing.T) {
	for pattern, want := range map[string]string{
		"*.go":            "*.go",
		"*.{ts,tsx}":      "*.ts *.tsx",
		"{a,b}/*.{js,ts}": "a/*.js a/*.ts b/*.js b/*.ts",
		"README{,.md}":    "README README.md",
		"unclosed{a,b":    "unclosed{a,b",
	} {
		if got := strings.Join(expandBraces(pattern), " "); got != want {
			t.Errorf("expandBraces(%q) = %q, want %q", pattern, got, want)
		}
	}
}
