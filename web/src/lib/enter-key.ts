// isSubmitEnter reports whether a key press is an Enter that should submit a
// text field. While an IME (Chinese, Japanese, Korean) is composing, Enter picks
// a candidate instead. keyCode 229 covers Safari, which ends the composition
// before the keydown.
export function isSubmitEnter(e: { key: string; nativeEvent: { isComposing: boolean; keyCode: number } }): boolean {
  return e.key === "Enter" && !e.nativeEvent.isComposing && e.nativeEvent.keyCode !== 229;
}
