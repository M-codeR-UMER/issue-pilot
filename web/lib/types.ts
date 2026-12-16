export interface ArtifactManifest {
  synced_at: string;
  models_available: boolean;
  results_available: boolean;
  dataset_stats?: boolean;
  sample_issues?: number;
  trained_at?: string;
  device?: string;
  files?: string[];
}

export interface VocabConfig {
  word2idx: Record<string, number>;
  idx2label: string[];
  label2idx: Record<string, number>;
  vocab_size: number;
  max_seq_len: number;
  pad_idx: number;
  unk_idx: number;
  min_freq: number;
  max_vocab_size: number;
}

export interface ClassMetrics {
  precision: number;
  recall: number;
  f1: number;
  support: number;
}

export interface LengthBucketMetric {
  bucket: string;
  n: number;
  accuracy: number;
  macro_f1: number;
}

export interface OnnxVerificationInfo {
  file?: string;
  max_abs_logit_diff?: number;
  argmax_agreement?: number;
  n_checked?: number;
  size_mb?: number;
  error?: string;
}

export interface SingleModelMetrics {
  display_name: string;
  best_epoch: number;
  best_val_macro_f1: number;
  train_time_sec: number;
  params: number;
  onnx?: OnnxVerificationInfo;
  test: {
    accuracy: number;
    macro_f1: number;
    weighted_f1: number;
    macro_precision: number;
    macro_recall: number;
    per_class: Record<string, ClassMetrics>;
    confusion_matrix: number[][];
    confusion_matrix_normalized: number[][];
    length_buckets: LengthBucketMetric[];
  };
}

export interface MetricsComparison {
  generated_at: string;
  quick_run?: boolean;
  environment: {
    torch: string;
    device: string;
    python: string;
  };
  config: Record<string, number>;
  classes: string[];
  dataset: {
    n_train: number;
    n_val: number;
    n_test: number;
    vocab_size: number;
    oov_rate_test_pct: number;
    class_weights: Record<string, number>;
  };
  primary_metric: string;
  models: {
    rnn: SingleModelMetrics;
    lstm: SingleModelMetrics;
  };
  winner_by_macro_f1: "rnn" | "lstm";
}

export interface EpochRecord {
  epoch: number;
  train_loss: number;
  train_acc: number;
  train_macro_f1: number;
  val_loss: number;
  val_acc: number;
  val_macro_f1: number;
  lr: number;
  time_sec: number;
}

export interface TrainingHistory {
  rnn: EpochRecord[];
  lstm: EpochRecord[];
}

export interface ModelPredDetail {
  pred: string;
  confidence: number;
  correct: boolean;
  probs: Record<string, number>;
}

export type ExampleGroup =
  | "both_correct"
  | "lstm_correct_rnn_wrong"
  | "rnn_correct_lstm_wrong"
  | "both_wrong";

export interface ExamplePrediction {
  group: ExampleGroup;
  id: string;
  url: string;
  repo: string;
  title: string;
  body: string;
  text_preview: string;
  true_label: string;
  raw_labels: string;
  n_tokens: number;
  length_bucket: string;
  rnn: ModelPredDetail;
  lstm: ModelPredDetail;
  analysis: string;
}

export interface ExamplePredictionsPayload {
  classes: string[];
  group_counts: Record<ExampleGroup, number>;
  examples: ExamplePrediction[];
}

export interface SampleIssue {
  id: string;
  url: string;
  repo: string;
  title: string;
  body: string;
  true_label: string;
  n_tokens: number;
}

export interface SampleIssuesPayload {
  source: string;
  samples: SampleIssue[];
}

export interface LengthStat {
  mean: number;
  median: number;
  p95: number;
  min: number;
  max: number;
}

export interface DatasetStats {
  generated_at: string;
  seed: number;
  split_fractions: { train: number; val: number; test: number };
  classes: string[];
  label2id: Record<string, number>;
  n_total: number;
  n_per_split: { train: number; val: number; test: number };
  class_distribution: {
    train: Record<string, number>;
    val: Record<string, number>;
    test: Record<string, number>;
  };
  class_distribution_total: Record<string, number>;
  token_length: {
    overall: LengthStat;
    per_class: Record<string, LengthStat>;
    pct_longer_than_256: number;
  };
  per_repo: Record<string, { n: number; classes: Record<string, number> }>;
  filtering_counts: Record<string, number>;
  warnings: string[];
  preprocessing: {
    unicode_normalization: string;
    max_raw_chars: number;
    steps: string[];
    tokenizer: { lowercase: boolean; token_pattern: string };
  };
}

export interface SingleInferenceOutput {
  predictedLabel: string;
  confidence: number;
  probabilities: Array<{ label: string; prob: number }>;
  latencyMs: number;
}

export interface DualInferenceResult {
  cleanedText: string;
  tokens: string[];
  totalTokens: number;
  usedTokens: number;
  wasTruncated: boolean;
  oovCount: number;
  rnn: SingleInferenceOutput;
  lstm: SingleInferenceOutput;
}
