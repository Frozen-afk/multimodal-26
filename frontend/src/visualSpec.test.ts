import { expect, test } from "vitest";
import { evalAst, safeText, validateVisual, type VisualSpec } from "./visualSpec";

const spec: VisualSpec = {
  version: 1, type: "slider_demo", title: "Linear relationship", objective: "See how k changes the result",
  alt: "A slider and a numeric result", fallback_text: "The result is twice k plus one.",
  claim_ids: [0], source_claims: [0], enrichment_claims: [], figure: null,
  nodes: [], edges: [], items: [], table: null, axis: null, truth: null, series: [], formulas: [], step_ms: 1500,
  controls: [{ id: "k", type: "slider", label: "k", min: 0, max: 5, step: 1, default: 2 }],
  outputs: [{ label: "Result", expr: "2 * k + 1", unit: "", ast: ["+", ["*", 2, "k"], 1] }],
};

test("approved controls compute changing values without executing expression strings", () => {
  expect(validateVisual(spec, 1)).not.toBeNull();
  expect(evalAst(spec.outputs[0].ast, { k: 2 })).toBe(5);
  expect(evalAst(spec.outputs[0].ast, { k: 4 })).toBe(9);
});

test("unsafe operators, unknown claims, properties and excessive controls fail closed", () => {
  expect(validateVisual({ ...spec, onclick: "alert(1)" }, 1)).toBeNull();
  expect(validateVisual({ ...spec, claim_ids: [99] }, 1)).toBeNull();
  expect(validateVisual({ ...spec, outputs: [{ ...spec.outputs[0], ast: ["constructor", 1] }] }, 1)).toBeNull();
  expect(validateVisual({ ...spec, controls: [{ ...spec.controls[0], step: 0.000001 }] }, 1)).toBeNull();
  expect(safeText("<img src=x onerror=alert(1)>", 100)).toBe(false);
  expect(safeText("javascript:alert(1)", 100)).toBe(false);
});
