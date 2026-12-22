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

func TestValidateExecRequestDropsMalformedDomainsWithCombiningMarks(t *testing.T) {
	domains := []string{
		"\u093e.example",        // a label cannot start with a mark
		"example.\u093e",        // the same in a later label
		"भारत..example",         // empty label
		"भारत.example,evil.com", // never split into two entries
		"भारत example",
	}
	req := &ExecRequest{Argv: []string{"true"}, ScopeDomains: slices.Clone(domains)}
	if err := ValidateExecRequest(req); err != nil {
		t.Fatal(err)
	}
	if len(req.ScopeDomains) != 0 {
		t.Fatalf("kept %q, want nothing", req.ScopeDomains)
	}
}
