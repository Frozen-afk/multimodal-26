import { expect, test } from "vitest";
import { animationFrames, evalAst, safeText, validateVisual, type VisualSpec } from "./visualSpec";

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

const anim: VisualSpec = {
  ...spec, type: "point_animation", controls: [], outputs: [],
  points: [{ id: "a", x: 1, y: 1, group: 0, kind: "point", label: "" }, { id: "b", x: 9, y: 9, group: 0, kind: "point", label: "" },
           { id: "c0", x: 4, y: 4, group: 0, kind: "center", label: "Centre 1" }, { id: "c1", x: 6, y: 6, group: 1, kind: "center", label: "Centre 2" }],
  items: [{ title: "Start", text: "Two centres.", marker: "", highlight: [], claim_ids: [0], moves: [], links: false },
          { title: "Assign", text: "Nearest centre.", marker: "", highlight: [], claim_ids: [0], links: true,
            moves: [{ id: "b", x: null, y: null, group: 1 }] },
          { title: "Update", text: "Centres move.", marker: "", highlight: [], claim_ids: [0], links: true,
            moves: [{ id: "c0", x: 1, y: 1, group: null }, { id: "c1", x: 9, y: 9, group: null }] }],
  scene: { x_min: 0, x_max: 10, y_min: 0, y_max: 10, x_label: "x", y_label: "y" },
};

test("a point animation validates and its frames apply each step's moves in order", () => {
  expect(validateVisual(anim, 1)).not.toBeNull();
  const frames = animationFrames(anim.points!, anim.items);
  expect(frames.map((f) => f.get("b")!.group)).toEqual([0, 1, 1]);
  expect(frames.map((f) => [f.get("c0")!.x, f.get("c1")!.x])).toEqual([[4, 6], [4, 6], [1, 9]]);
  expect(anim.points![2].x).toBe(4);                                     // the starting points are not changed
});

test("a point animation that moves an unknown point, has no drawing area or a bad group fails closed", () => {
  const moved = anim.items.map((it, i) => (i === 1 ? { ...it, moves: [{ id: "zz", x: 1, y: 1, group: null }] } : it));
  expect(validateVisual({ ...anim, items: moved }, 1)).toBeNull();
  expect(validateVisual({ ...anim, scene: null }, 1)).toBeNull();
  expect(validateVisual({ ...anim, points: [{ ...anim.points![0], group: 7 }, anim.points![1]] }, 1)).toBeNull();
});

test("a visual stored before animations existed still validates", () => {
  const old = { ...spec, type: "step_simulation" as const, controls: [], outputs: [],
    items: [{ title: "A", text: "a", marker: "", highlight: [], claim_ids: [0] }, { title: "B", text: "b", marker: "", highlight: [], claim_ids: [0] }] };
  expect(validateVisual(old, 1)).not.toBeNull();
});
