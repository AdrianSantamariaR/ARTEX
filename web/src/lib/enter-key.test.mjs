import { isSubmitEnter } from "./enter-key.ts";
import assert from "node:assert/strict";
import { test } from "node:test";

const press = (key, isComposing = false, keyCode = 13) => ({ key, nativeEvent: { isComposing, keyCode } });

test("Enter submits", () => {
  assert.equal(isSubmitEnter(press("Enter")), true);
});

test("Enter that picks an IME candidate does not submit", () => {
  assert.equal(isSubmitEnter(press("Enter", true, 229)), false);
  assert.equal(isSubmitEnter(press("Enter", false, 229)), false);
});

test("other keys do not submit", () => {
  assert.equal(isSubmitEnter(press("a")), false);
});
