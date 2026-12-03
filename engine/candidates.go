package engine

// CandidateStep is a recorded batched step that can read each row's most
// likely tokens and their logits instead of every logit (MEMDOORLLM_GGML_TOPK):
// ids and vals hold n a row, rows one after another, in no order. ok false,
// nothing run, when it was recorded without them.
type CandidateStep interface {
	// Candidates is how many a row the step was recorded with, 0 for none.
	Candidates() int
	RunRowsCandidates(toks []int32, offs []int) (ids []int32, vals []float32, n int, ok bool)
}

// HeldCandidateStep is a CandidateStep that runs with rows held: on[j]
// false keeps row j as it was, and its candidates are not to be read.
type HeldCandidateStep interface {
	CandidateStep
	RunRowsCandidatesOn(toks []int32, offs []int, on []bool) (ids []int32, vals []float32, n int, ok bool)
}
