// Published evaluation numbers shown in the model card. tests/evaluation.test.ts checks them
// against models/onnx/private_test.json, the record of the one-time PrivateTest run.

export const TEST_SAMPLES = 3589;

/** FER2013 PublicTest, used for model selection; single models on the raw image only. */
export const PUBLIC_LADDER = [
  { key: 'baseline', correct: 1947 },
  { key: 't3', correct: 2453 },
  { key: 'w16', correct: 2459 },
  { key: 'w32', correct: 2511 },
  { key: 'ensemble', correct: 2606 },
] as const;

interface Evaluation {
  correct: number;
  macroF1: number;
  perClass: readonly { f1: number; support: number }[];
  confusion: readonly (readonly number[])[];
}

/** FER2013 PrivateTest, evaluated once after the ensemble was frozen. */
export const PRIVATE_TEST: Evaluation = {
  correct: 2653,
  macroF1: 0.7387,
  /** Per class, in EMOTIONS order. */
  perClass: [
    { f1: 0.67, support: 491 },
    { f1: 0.82, support: 55 },
    { f1: 0.591, support: 528 },
    { f1: 0.911, support: 879 },
    { f1: 0.618, support: 594 },
    { f1: 0.841, support: 416 },
    { f1: 0.72, support: 626 },
  ],
  /** Rows are the true label, columns the predicted label. */
  confusion: [
    [322, 2, 57, 9, 58, 3, 40],
    [8, 41, 3, 1, 1, 0, 1],
    [57, 0, 309, 12, 79, 30, 41],
    [11, 0, 14, 798, 15, 14, 27],
    [42, 1, 67, 15, 370, 3, 96],
    [7, 0, 39, 16, 6, 343, 5],
    [23, 1, 29, 21, 75, 7, 470],
  ],
};
