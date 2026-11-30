package engine

// CandidateStep is a recorded batched step that can read each row's most
// likely tokens and their logits instead of every logit (JANIS_GGML_TOPK):
// ids and vals hold n a row, rows one after another, in no order. ok false,
// nothing run, when it was recorded without them.
type CandidateStep interface {
	// Candidates is how many a row the step was recorded with, 0 for none.
	Candidates() int
	RunRowsCandidates(toks []int32, offs []int) (ids []int32, vals []float32, n int, ok bool)
}
