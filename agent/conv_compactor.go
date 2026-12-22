package agent

import (
	"context"
	"errors"
	"iter"
	"os"
	"reflect"
	"regexp"
	"strings"
	"sync"

	"github.com/Autumn-27/artex/llmrec"
	"github.com/Autumn-27/norma/agentcore"
	"github.com/Autumn-27/norma/compaction"
	"github.com/Autumn-27/norma/harness"
	"github.com/Autumn-27/norma/llm"
)

// CacheAwareCompactionEnv toggles the cache-aware compaction wrapper (Phase 2,
// workstream 5). ON by default; set it to "0", "false", "off", or "no" to keep
// Norma's built-in compaction untouched.
const CacheAwareCompactionEnv = "ARTEX_CACHE_AWARE_COMPACTION"

// cacheAwareCompactionEnabled reports whether the cache-aware compactor is on.
// Default true; only an explicit falsy value turns it off.
func cacheAwareCompactionEnabled() bool {
	switch strings.ToLower(strings.TrimSpace(os.Getenv(CacheAwareCompactionEnv))) {
	case "0", "false", "off", "no":
		return false
	}
	return true
}

// installCacheAwareCompactor upgrades a built-in compaction setup to:
//
//  1. micro-compaction hysteresis — clear stale tool results at most once per
//     hysteresis window instead of evicting one result on every turn (which
//     otherwise breaks the provider's KV cache every turn);
//  2. cache-safe autocompaction — fork the summary request with the live
//     session's exact System, DynamicBoundary, Tools, and leading
//     <system-reminder> prefix, so almost the entire conversation prefix is a
//     KV cache hit instead of paying a cold summary call.
//
// It only installs when the caller configured Norma's built-in Compaction (and
// not a host Compactor such as NOA), and when a Provider is available. It copies
// the config (caller's pointer is not mutated), aligns MaxOutputTokens with the
// session output cap, and clears Compaction after setting Compactor so Norma
// never warns about two context managers being set at once.
func installCacheAwareCompactor(opts *agentcore.Options) {
	if opts == nil || opts.Compactor != nil || opts.Compaction == nil || opts.Provider == nil {
		return
	}
	if !cacheAwareCompactionEnabled() {
		return
	}
	cfg := *opts.Compaction
	if cfg.MaxOutputTokens == 0 && opts.MaxTokens > 0 {
		cfg.MaxOutputTokens = opts.MaxTokens
	}
	rawProv := opts.Provider
	snapProv := &prefixSnapshotProvider{inner: rawProv}
	opts.Provider = snapProv
	// Callers such as attachSideCapture pre-bind opts.Deps.CallModel/CallModelSync
	// before newSession runs; Norma preserves existing Deps callbacks instead of
	// routing them through opts.Provider. Wrap any pre-bound callbacks so live
	// calls still capture the exact cached prefix while summary calls continue
	// hitting rawProv directly (never overwriting side-question checkpoints).
	if prev := opts.Deps.CallModel; prev != nil {
		opts.Deps.CallModel = func(ctx context.Context, req llm.CompletionRequest) iter.Seq2[llm.StreamEvent, error] {
			snapProv.capture(ctx, req)
			return prev(ctx, req)
		}
	}
	if prev := opts.Deps.CallModelSync; prev != nil {
		opts.Deps.CallModelSync = func(ctx context.Context, req llm.CompletionRequest) (llm.Message, string, llm.Usage, error) {
			snapProv.capture(ctx, req)
			return prev(ctx, req)
		}
	}
	summarizer := newCacheSafeSummarizer(rawProv, snapProv, cfg, opts.NonStreaming)
	inner := compaction.New(cfg, summarizer)
	opts.Compactor = newCacheAwareCompactor(cfg, inner)
	opts.Compaction = nil
}

// --- live prefix snapshot ---

type prefixSnapshot struct {
	Valid           bool
	System          []string
	DynamicBoundary int
	Tools           []llm.ToolSchema
	Reminder        *llm.Message
	Thinking        string
	Temperature     *float64
}

func cloneFloat64Ptr(v *float64) *float64 {
	if v == nil {
		return nil
	}
	cp := *v
	return &cp
}

func (s prefixSnapshot) clone() prefixSnapshot {
	out := prefixSnapshot{
		Valid:           s.Valid,
		System:          cloneStringSlice(s.System),
		DynamicBoundary: s.DynamicBoundary,
		Tools:           cloneToolSchemas(s.Tools),
		Thinking:        s.Thinking,
		Temperature:     cloneFloat64Ptr(s.Temperature),
	}
	if s.Reminder != nil {
		m := cloneMessage(*s.Reminder)
		out.Reminder = &m
	}
	return out
}

// prefixSnapshotProvider records the cacheable request prefix of every live
// (non-summary) provider call. The cache-safe summarizer replays that exact
// prefix when forking its summary request, maximizing the provider KV cache hit.
type prefixSnapshotProvider struct {
	inner llm.Provider
	mu    sync.RWMutex
	snap  prefixSnapshot
}

func (p *prefixSnapshotProvider) capture(ctx context.Context, req llm.CompletionRequest) {
	if p == nil || llmrec.CallKindFrom(ctx) == "summary" {
		return
	}
	snap := prefixSnapshot{
		Valid:           true,
		System:          cloneStringSlice(req.System),
		DynamicBoundary: req.DynamicBoundary,
		Tools:           cloneToolSchemas(req.Tools),
		Thinking:        req.Thinking,
		Temperature:     cloneFloat64Ptr(req.Temperature),
	}
	if len(req.Messages) > 0 {
		first := req.Messages[0]
		if first.Role == llm.RoleUser && strings.HasPrefix(first.Text(), "<system-reminder>") {
			m := cloneMessage(first)
			snap.Reminder = &m
		}
	}
	p.mu.Lock()
	p.snap = snap
	p.mu.Unlock()
}

func (p *prefixSnapshotProvider) snapshot() (prefixSnapshot, bool) {
	if p == nil {
		return prefixSnapshot{}, false
	}
	p.mu.RLock()
	defer p.mu.RUnlock()
	if !p.snap.Valid {
		return prefixSnapshot{}, false
	}
	return p.snap.clone(), true
}

func (p *prefixSnapshotProvider) Stream(ctx context.Context, req llm.CompletionRequest) iter.Seq2[llm.StreamEvent, error] {
	p.capture(ctx, req)
	return p.inner.Stream(ctx, req)
}

func (p *prefixSnapshotProvider) Complete(ctx context.Context, req llm.CompletionRequest) (llm.Message, string, llm.Usage, error) {
	p.capture(ctx, req)
	return p.inner.Complete(ctx, req)
}

// --- clone helpers ---

func cloneStringSlice(in []string) []string {
	if in == nil {
		return nil
	}
	return append([]string(nil), in...)
}

func cloneAnyValue(v any) any {
	switch x := v.(type) {
	case map[string]any:
		if x == nil {
			return map[string]any(nil)
		}
		out := make(map[string]any, len(x))
		for k, val := range x {
			out[k] = cloneAnyValue(val)
		}
		return out
	case []any:
		if x == nil {
			return []any(nil)
		}
		out := make([]any, len(x))
		for i := range x {
			out[i] = cloneAnyValue(x[i])
		}
		return out
	case []string:
		if x == nil {
			return []string(nil)
		}
		return append([]string(nil), x...)
	case []map[string]any:
		if x == nil {
			return []map[string]any(nil)
		}
		out := make([]map[string]any, len(x))
		for i := range x {
			if m, ok := cloneAnyValue(x[i]).(map[string]any); ok {
				out[i] = m
			}
		}
		return out
	default:
		return v
	}
}

func cloneToolSchemas(in []llm.ToolSchema) []llm.ToolSchema {
	if in == nil {
		return nil
	}
	out := make([]llm.ToolSchema, len(in))
	for i, t := range in {
		out[i] = t
		if t.InputSchema != nil {
			if m, ok := cloneAnyValue(t.InputSchema).(map[string]any); ok {
				out[i].InputSchema = m
			}
		}
	}
	return out
}

func cloneContentBlock(b llm.ContentBlock) llm.ContentBlock {
	out := b
	if b.Input != nil {
		out.Input = append([]byte(nil), b.Input...)
	}
	if b.Content != nil {
		out.Content = make([]llm.ContentBlock, len(b.Content))
		for i, c := range b.Content {
			out.Content[i] = cloneContentBlock(c)
		}
	}
	return out
}

func cloneMessage(m llm.Message) llm.Message {
	out := llm.Message{Role: m.Role}
	if m.Content != nil {
		out.Content = make([]llm.ContentBlock, len(m.Content))
		for i, b := range m.Content {
			out.Content[i] = cloneContentBlock(b)
		}
	}
	return out
}

// --- cache-safe summarizer ---

// cacheSafeSummaryPrompt mirrors Norma's no-tools summary contract so the model
// emits plain text with the same <analysis>/<summary> shape.
const cacheSafeSummaryPrompt = `CRITICAL: Respond with TEXT ONLY. Do NOT call any tools.

- Do NOT use Read, Bash, Grep, Glob, Edit, Write, or ANY other tool.
- You already have all the context you need in the conversation above.
- Tool calls will be REJECTED and will waste your only turn — you will fail the task.
- Your entire response must be plain text: an <analysis> block followed by a <summary> block.

Your task is to create a detailed summary of the conversation so far, paying close attention to the user's explicit requests and your previous actions. This summary should be thorough in capturing technical details, code patterns, and architectural decisions that would be essential for continuing work without losing context.

Before providing your final summary, wrap your analysis in <analysis> tags to organize your thoughts and ensure you've covered all necessary points. In your analysis process:

1. Chronologically analyze each message and section of the conversation, identifying user requests, your approach, key decisions, technical concepts, code patterns, file names, function signatures, errors and how you fixed them, and any user feedback.
2. Double-check for technical accuracy and completeness.

Your summary should include the following sections:
1. Primary Request and Intent
2. Key Technical Concepts
3. Files and Code Sections
4. Errors and fixes
5. Problem Solving
6. All user messages
7. Pending Tasks
8. Current Work
9. Optional Next Step

Wrap the final summary in <summary>...</summary> tags.

Output ONLY plain text wrapped in <analysis>...</analysis> and <summary>...</summary> summarizing the conversation for continuation.

REMINDER: Do NOT call any tools. Respond with plain text only — an <analysis> block followed by a <summary> block. Tool calls will be rejected and you will fail the task.`

var (
	cacheAwareAnalysisRe = regexp.MustCompile(`(?s)<analysis>.*?</analysis>`)
	cacheAwareSummaryRe  = regexp.MustCompile(`(?s)<summary>(.*?)</summary>`)
	cacheAwareBlankRe    = regexp.MustCompile(`\n{2,}`)
)

// formatCacheAwareSummary mirrors Norma's formatCompactSummary while rejecting
// empty or truncated outputs:
//   - an unclosed <analysis> or <summary> (truncated mid-generation) returns ok=false,
//     unless a complete <summary> is present, which is usable on its own;
//   - empty/whitespace <summary></summary> returns ok=false instead of bare "Summary:";
//   - empty text after stripping <analysis> returns ok=false.
func formatCacheAwareSummary(raw string) (string, bool) {
	s := cacheAwareAnalysisRe.ReplaceAllString(raw, "")
	if m := cacheAwareSummaryRe.FindStringSubmatch(s); m != nil {
		body := strings.TrimSpace(m[1])
		if body == "" {
			return "", false
		}
		s = "Summary:\n" + body
	} else if strings.Contains(s, "<analysis>") || strings.Contains(s, "<summary>") {
		return "", false
	}
	s = cacheAwareBlankRe.ReplaceAllString(s, "\n\n")
	s = strings.TrimSpace(s)
	if s == "" {
		return "", false
	}
	return s, true
}

func isRejectedSummaryStopReason(sr string) bool {
	switch strings.ToLower(strings.TrimSpace(sr)) {
	case "max_tokens", "length", "model_context_window_exceeded", "refusal", "content_filter":
		return true
	default:
		return false
	}
}

// isTruncatedSummaryStopReason reports an output-limit stop (the summary ran
// out of max_tokens), as opposed to a refusal or a context-window overflow.
func isTruncatedSummaryStopReason(sr string) bool {
	switch strings.ToLower(strings.TrimSpace(sr)) {
	case "max_tokens", "length":
		return true
	default:
		return false
	}
}

// salvageTruncatedSummary keeps what a summary cut off by the output limit
// already wrote, so the last-resort fallback still compacts when the session's
// max_tokens is small (the cap is kept because providers reject a larger one).
// It prefers the <summary> body, else the <analysis> body, else the raw text,
// and marks the result as truncated. ok=false when nothing usable remains.
func salvageTruncatedSummary(raw string) (string, bool) {
	// after returns the text that follows the tag at i, up to its closing tag.
	after := func(i int, tag string) string {
		if i < 0 {
			return ""
		}
		body, _, _ := strings.Cut(raw[i+len("<"+tag+">"):], "</"+tag+">")
		return strings.TrimSpace(body)
	}
	summary, analysis := strings.LastIndex(raw, "<summary>"), strings.Index(raw, "<analysis>")
	body := after(summary, "summary")
	if body == "" {
		body = after(analysis, "analysis")
	}
	if summary < 0 && analysis < 0 {
		body = strings.TrimSpace(raw)
	}
	if body == "" {
		return "", false
	}
	return "<summary>\n" + body + "\n\n[Summary truncated at the output token limit.]\n</summary>", true
}

// rejectedSummaryStopError describes a rejected stop reason. A context-window
// stop is worded as a context length overflow so that Norma's IsOverflow sees it
// and the fallback retries without the oldest messages.
func rejectedSummaryStopError(sr string) error {
	if strings.EqualFold(strings.TrimSpace(sr), "model_context_window_exceeded") {
		return errors.New("compaction fallback exceeded the context length: " + sr)
	}
	return errors.New("compaction fallback stopped with rejected reason: " + sr)
}

func isSummaryStreamTerminal(ev llm.StreamEvent) bool {
	return ev.Type == llm.SEMessageStop || (ev.Type == llm.SEMessageDelta && strings.TrimSpace(ev.StopReason) != "")
}

// validatingSummaryProvider wraps the provider passed into Norma's fallback
// compaction.ProviderSummarizer so empty <summary></summary> tags, unclosed
// tags, tool calls, refused stop reasons, and abruptly terminated streams are
// rejected BEFORE Norma formats or accepts them (an output-limit truncation is
// salvaged via salvageTruncatedSummary when it holds usable text), while provider
// errors (such as prompt-too-long overflow) still propagate untouched to
// preserve Norma's PTL retry loop.
type validatingSummaryProvider struct {
	inner llm.Provider
}

func (p *validatingSummaryProvider) Complete(ctx context.Context, req llm.CompletionRequest) (llm.Message, string, llm.Usage, error) {
	msg, sr, usage, err := p.inner.Complete(ctx, req)
	if err != nil {
		return llm.Message{}, sr, usage, err
	}
	if messageHasToolUse(msg) {
		return llm.Message{}, sr, usage, errors.New("compaction fallback attempted tool use")
	}
	if isTruncatedSummaryStopReason(sr) {
		if salvaged, ok := salvageTruncatedSummary(msg.Text()); ok {
			return llm.Message{Role: llm.RoleAssistant, Content: []llm.ContentBlock{llm.TextBlock(salvaged)}}, sr, usage, nil
		}
	}
	if isRejectedSummaryStopReason(sr) {
		return llm.Message{}, sr, usage, rejectedSummaryStopError(sr)
	}
	if _, valid := formatCacheAwareSummary(msg.Text()); !valid {
		return llm.Message{}, sr, usage, errors.New("compaction fallback returned empty or malformed summary")
	}
	return msg, sr, usage, nil
}

func (p *validatingSummaryProvider) Stream(ctx context.Context, req llm.CompletionRequest) iter.Seq2[llm.StreamEvent, error] {
	return func(yield func(llm.StreamEvent, error) bool) {
		acc := llm.NewAccumulator()
		var buffered []llm.StreamEvent
		completed := false
		for ev, err := range p.inner.Stream(ctx, req) {
			if err != nil {
				yield(ev, err)
				return
			}
			if isSummaryStreamTerminal(ev) {
				completed = true
			}
			acc.Add(ev)
			buffered = append(buffered, ev)
		}
		if !completed {
			yield(llm.StreamEvent{}, errors.New("compaction fallback stream ended without terminal event"))
			return
		}
		msg := acc.Message()
		if messageHasToolUse(msg) {
			yield(llm.StreamEvent{}, errors.New("compaction fallback attempted tool use"))
			return
		}
		if isTruncatedSummaryStopReason(acc.StopReason) {
			if salvaged, ok := salvageTruncatedSummary(msg.Text()); ok {
				if yield(llm.StreamEvent{Type: llm.SETextDelta, Text: salvaged}, nil) {
					yield(llm.StreamEvent{Type: llm.SEMessageStop, StopReason: acc.StopReason}, nil)
				}
				return
			}
		}
		if isRejectedSummaryStopReason(acc.StopReason) {
			yield(llm.StreamEvent{}, rejectedSummaryStopError(acc.StopReason))
			return
		}
		if _, valid := formatCacheAwareSummary(msg.Text()); !valid {
			yield(llm.StreamEvent{}, errors.New("compaction fallback returned empty or malformed summary"))
			return
		}
		for _, ev := range buffered {
			if !yield(ev, nil) {
				return
			}
		}
	}
}

func messageHasToolUse(m llm.Message) bool {
	for _, b := range m.Content {
		if b.Type == llm.BlockToolUse {
			return true
		}
	}
	return false
}

func messagesEqual(a, b llm.Message) bool {
	return reflect.DeepEqual(a, b)
}

func summaryMaxOutputTokens(cfg compaction.Config) int {
	maxOut := 20000
	if cfg.MaxOutputTokens > 0 && cfg.MaxOutputTokens < maxOut {
		maxOut = cfg.MaxOutputTokens
	}
	return maxOut
}

// newCacheSafeSummarizer builds a compaction.Summarizer that forks the summary
// request onto the live session's cached prefix. Any failure (provider error,
// overflow, output-limit truncation, refusal, incomplete stream, empty/malformed
// summary, or tool_use output) falls back to Norma's ProviderSummarizer wrapped
// in validatingSummaryProvider (which disables thinking, preserves PTL retries,
// rejects empty, malformed or refused fallback responses, and salvages an
// output-limit truncation instead of failing compaction outright).
func newCacheSafeSummarizer(rawProv llm.Provider, snapProv *prefixSnapshotProvider, cfg compaction.Config, nonStreaming bool) compaction.Summarizer {
	fallback := compaction.ProviderSummarizer(&validatingSummaryProvider{inner: rawProv}, cfg.MaxOutputTokens, nonStreaming)
	maxOut := summaryMaxOutputTokens(cfg)
	runFallback := func(ctx context.Context, msgs []llm.Message) (string, error) {
		sum, err := fallback(llmrec.WithCallKind(ctx, "summary"), msgs)
		if err != nil {
			return "", err
		}
		if strings.TrimSpace(sum) == "" {
			return "", errors.New("compaction fallback returned empty summary")
		}
		return sum, nil
	}
	return func(ctx context.Context, msgs []llm.Message) (string, error) {
		snap, ok := snapProv.snapshot()
		if !ok {
			return runFallback(ctx, msgs)
		}
		text, stopReason, toolUse, err := runCacheSafeSummary(ctx, rawProv, snap, msgs, maxOut, nonStreaming)
		if err != nil || toolUse || isRejectedSummaryStopReason(stopReason) {
			return runFallback(ctx, msgs)
		}
		formatted, valid := formatCacheAwareSummary(text)
		if !valid {
			return runFallback(ctx, msgs)
		}
		return formatted, nil
	}
}

func runCacheSafeSummary(ctx context.Context, p llm.Provider, snap prefixSnapshot, msgs []llm.Message, maxOut int, nonStreaming bool) (string, string, bool, error) {
	paired := llm.PairToolBlocks(msgs)
	reqMsgs := make([]llm.Message, 0, len(paired)+2)
	if snap.Reminder != nil && (len(paired) == 0 || !messagesEqual(paired[0], *snap.Reminder)) {
		reqMsgs = append(reqMsgs, cloneMessage(*snap.Reminder))
	}
	for _, m := range paired {
		reqMsgs = append(reqMsgs, cloneMessage(m))
	}
	reqMsgs = append(reqMsgs, llm.UserText(cacheSafeSummaryPrompt))
	// Thinking and Temperature are replayed verbatim from the live prefix
	// snapshot (inheriting the live provider's configuration when empty/nil) so
	// reasoning models match the exact cached KV prefix. If reasoning exhausts
	// MaxTokens or produces an incomplete tag, newCacheSafeSummarizer rejects
	// the truncated response and falls back to Norma's ProviderSummarizer (which
	// explicitly sets Thinking: "disabled").
	req := llm.CompletionRequest{
		System:          cloneStringSlice(snap.System),
		DynamicBoundary: snap.DynamicBoundary,
		Messages:        reqMsgs,
		Tools:           cloneToolSchemas(snap.Tools),
		MaxTokens:       maxOut,
		Thinking:        snap.Thinking,
		Temperature:     cloneFloat64Ptr(snap.Temperature),
	}
	callCtx := llmrec.WithCallKind(ctx, "summary")
	if nonStreaming {
		msg, sr, _, err := p.Complete(callCtx, req)
		if err != nil {
			return "", sr, false, err
		}
		if messageHasToolUse(msg) {
			return "", sr, true, nil
		}
		return msg.Text(), sr, false, nil
	}
	acc := llm.NewAccumulator()
	completed := false
	for ev, err := range p.Stream(callCtx, req) {
		if err != nil {
			return "", acc.StopReason, false, err
		}
		if isSummaryStreamTerminal(ev) {
			completed = true
		}
		acc.Add(ev)
	}
	if !completed {
		return "", acc.StopReason, false, errors.New("compaction summary stream ended without terminal event")
	}
	msg := acc.Message()
	if messageHasToolUse(msg) {
		return "", acc.StopReason, true, nil
	}
	return msg.Text(), acc.StopReason, false, nil
}

// --- micro-compaction hysteresis ---

type cacheAwareCompactor struct {
	cfg           compaction.Config
	inner         *compaction.Compactor
	nextMicroTok  int
	boundaryCount int
}

var _ harness.Compactor = (*cacheAwareCompactor)(nil)

func applyCompactionDefaults(cfg *compaction.Config) {
	if cfg.ContextWindow == 0 {
		cfg.ContextWindow = 200000
	}
	if cfg.MaxOutputTokens == 0 {
		cfg.MaxOutputTokens = 8000
	}
	if cfg.KeepRecent == 0 {
		cfg.KeepRecent = 8
	}
}

func newCacheAwareCompactor(cfg compaction.Config, inner *compaction.Compactor) *cacheAwareCompactor {
	applyCompactionDefaults(&cfg)
	return &cacheAwareCompactor{cfg: cfg, inner: inner}
}

// threshold math mirrors Norma's compaction.Compactor.
func (c *cacheAwareCompactor) reservedForSummary() int {
	r := c.cfg.MaxOutputTokens
	if r > 20000 || r == 0 {
		r = 20000
	}
	return r
}

func (c *cacheAwareCompactor) effectiveWindow() int {
	return c.cfg.ContextWindow - c.reservedForSummary()
}

func (c *cacheAwareCompactor) buffer() int {
	switch ew := c.effectiveWindow(); {
	case ew >= 800000:
		return 50000
	case ew >= 400000:
		return 30000
	default:
		return 13000
	}
}

func (c *cacheAwareCompactor) autoThreshold() int {
	return c.effectiveWindow() - c.buffer()
}

func (c *cacheAwareCompactor) microThreshold() int {
	return c.effectiveWindow() * 6 / 10
}

func (c *cacheAwareCompactor) maxTurnGrowth() int {
	return c.reservedForSummary() + 15000
}

func (c *cacheAwareCompactor) predictiveOver(tok int) bool {
	return tok+c.maxTurnGrowth() > c.effectiveWindow()
}

func (c *cacheAwareCompactor) hysteresisStep() int {
	return max(c.effectiveWindow()*12/100, 25000)
}

func countBoundaries(msgs []llm.Message) int {
	n := 0
	for _, m := range msgs {
		if llm.IsBoundaryMarker(m) {
			n++
		}
	}
	return n
}

func (c *cacheAwareCompactor) Pre(ctx context.Context, msgs []llm.Message, lastInputTokens int) []llm.Message {
	if c == nil || c.inner == nil || c.cfg.ContextWindow <= 0 {
		return msgs
	}
	tok := lastInputTokens
	if tok <= 0 {
		tok = compaction.EstimateTokens(llm.MessagesForAPI(msgs)) * 4 / 3
	}
	microThreshold := c.microThreshold()
	autoThreshold := c.autoThreshold()
	beforeBoundaries := countBoundaries(msgs)
	if beforeBoundaries != c.boundaryCount {
		// The history was reset by a new boundary outside Pre (e.g. resumed
		// transcript) — drop pending hysteresis.
		c.nextMicroTok = 0
		c.boundaryCount = beforeBoundaries
	}

	if tok <= microThreshold {
		return msgs
	}

	if tok < autoThreshold && !c.predictiveOver(tok) && c.nextMicroTok > 0 && tok < c.nextMicroTok {
		// Hysteresis: skip micro-compaction this turn so the cleared prefix
		// stays cacheable across several turns.
		return msgs
	}

	beforeEst := compaction.EstimateTokens(llm.MessagesForAPI(msgs)) * 4 / 3
	out := c.inner.Pre(ctx, msgs, lastInputTokens)
	afterBoundaries := countBoundaries(out)
	c.boundaryCount = afterBoundaries
	if afterBoundaries > beforeBoundaries {
		c.nextMicroTok = 0
		return out
	}
	afterEst := compaction.EstimateTokens(llm.MessagesForAPI(out)) * 4 / 3
	// Preserve provider-reported System+Tools overhead when lastInputTokens
	// was supplied: subtract only the message tokens actually cleared so a
	// partial clear cannot immediately re-trigger on the next turn.
	saved := max(0, beforeEst-afterEst)
	effectiveAfter := max(afterEst, tok-saved)
	c.nextMicroTok = max(microThreshold+1, effectiveAfter+c.hysteresisStep())
	return out
}

func (c *cacheAwareCompactor) Reactive(ctx context.Context, msgs []llm.Message) ([]llm.Message, bool) {
	if c == nil || c.inner == nil {
		return msgs, false
	}
	out, ok := c.inner.Reactive(ctx, msgs)
	if ok {
		c.nextMicroTok = 0
		c.boundaryCount = countBoundaries(out)
	}
	return out, ok
}

func (c *cacheAwareCompactor) IsOverflow(err error) bool {
	if c == nil || c.inner == nil {
		return compaction.IsOverflow(err)
	}
	return c.inner.IsOverflow(err)
}
