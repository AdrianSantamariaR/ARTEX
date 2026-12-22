package sandbox

import (
	"slices"
	"testing"
)

// Devanagari, Thai and many other scripts write vowels as combining marks, so
// their domain labels hold runes that are neither letters nor numbers.
func TestValidateExecRequestKeepsDomainsWithCombiningMarks(t *testing.T) {
	domains := []string{
		"भारत.example",
		"=www.भारत.example",
		"*.ไม้.example",
		"mu\u0308nchen.example", // "münchen" in decomposed form
	}
	req := &ExecRequest{Argv: []string{"true"}, ScopeDomains: slices.Clone(domains)}
	if err := ValidateExecRequest(req); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(req.ScopeDomains, domains) {
		t.Fatalf("scope domains = %q, want %q", req.ScopeDomains, domains)
	}
}
