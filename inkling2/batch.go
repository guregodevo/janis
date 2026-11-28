package inkling2

import (
	"fmt"

	"github.com/guregodevo/janis/engine"
	"github.com/guregodevo/janis/qwen"
)

// BatchDecoder runs decode steps of several conversations, one token each,
// in one forward (qwen.BatchStepper): every weight, the routed experts
// above all, is read once a step for all of them.
//
// On a backend that pools a batch's rows (engine.RelRows, ggml) the
// conversations are lent to a rowBatch: the attention, the cache writes
// and the convolutions are then a few operations for all the rows, and
// the step is recorded once (engine.BatchStepReplayer) and run again,
// with each run's tokens, positions and masks as its inputs, while the
// same conversations decode in the same order and their next token stays
// inside the slots the recording reads. A change of rows takes every row
// back and pools the new ones; a row's next token past the slots read
// records the step again; a pool with no slot left is made again. On any
// other backend every step is computed as usual, the attention and the
// convolutions per conversation.
type BatchDecoder struct {
	m    *Model
	rows *rowBatch
	rp   engine.BatchStepReplayer
	step engine.BatchStep
	// limit is the batch's step (rowBatch.t) the recorded step runs to.
	limit  int
	off    bool // the backend does not record, or recordings keep failing
	failed int
	// Last is how the last Step ran: "replay" (the recorded step run
	// again), "record" (recorded, then run) or "plain" (computed as
	// usual), as qwen35.BatchDecoder names its steps.
	Last string
}

// NewBatchDecoder is a batch decoder for the model. The conversations it
// decodes are sessions of NewBatchSession: their caches hold no draft
// head's.
func (m *Model) NewBatchDecoder() *BatchDecoder { return &BatchDecoder{m: m} }

// Step computes one decode step: conversation j reads toks[j] at
// offsets[j] on caches[j]. It returns B rows of UnpaddedVocab logits, row
// j conversation j's.
func (d *BatchDecoder) Step(b engine.Backend, toks []int32, offsets []int, caches [][]qwen.LayerCache) []float32 {
	m := d.m
	visits := m.Cfg.Visits()
	for j, cs := range caches {
		if len(cs) != visits {
			panic(fmt.Sprintf("inkling2: conversation %d of a batch has %d caches, want %d: a batch decodes sessions of NewBatchSession", j, len(cs), visits))
		}
	}
	if d.step != nil {
		if d.rows.holds(caches, offsets) && d.rows.t < d.limit {
			floats := d.step.RunRows(toks, offsets)
			d.rows.advance()
			d.Last = "replay"
			return floats
		}
		d.Settle()
	}
	if d.rows != nil && (!d.rows.holds(caches, offsets) || d.rows.full()) {
		d.rows.release() // a row left, or one joined, or the pools are full
		d.rows = nil
	}
	if d.rows == nil {
		d.rows = m.poolRows(caches)
	}
	if d.rows != nil {
		if floats := d.record(b, toks, offsets, caches); floats != nil {
			d.Last = "record"
			return floats
		}
		d.rows.beginStep(offsets, false)
	}
	c := m.c
	B := len(toks)
	h := m.hiddenRows(c.FromInt32(toks, B), B, offsets, caches, nil)
	floats := c.Floats(m.logits(h))
	if d.rows != nil {
		d.rows.t++
	}
	d.Last = "plain"
	return floats
}

// record records the step and computes it, or returns nil when the
// backend does not record.
func (d *BatchDecoder) record(b engine.Backend, toks []int32, offsets []int, caches [][]qwen.LayerCache) []float32 {
	if d.off {
		return nil
	}
	rp, ok := b.(engine.BatchStepReplayer)
	if !ok {
		d.off = true
		return nil
	}
	moved := rp.BeginBatchStep(offsets, d.rows.convs())
	if moved == nil {
		d.off = true
		return nil
	}
	d.rows.setConvs(moved)
	d.rows.beginStep(offsets, true)
	m := d.m
	idsT := b.FromInt32(toks, len(toks))
	logits := m.logits(m.hiddenRows(idsT, len(toks), offsets, caches, nil))
	step, floats := rp.EndBatchStep(idsT, logits, d.rows.convs())
	d.rows.t++
	if step == nil {
		// Computed as usual: the windows are the step's results.
		d.failed++
		d.off = d.failed >= 3
		return floats
	}
	d.rows.setConvs(moved) // the step writes the new windows into its inputs
	d.rp, d.step, d.failed = rp, step, 0
	d.limit = d.rows.limit()
	d.rows.onRelease = d.Settle
	return floats
}

// Ran is how the last Step ran (Last).
func (d *BatchDecoder) Ran() string { return d.Last }

// Settle ends the recorded step. The rows stay lent to the batch, which a
// next step of the same conversations reads on; anything else that uses
// a cache takes them back (qwen.Release, or the cache itself).
func (d *BatchDecoder) Settle() {
	if d.step != nil {
		d.step.Close()
		d.step = nil
	}
	if d.rows != nil {
		d.rows.onRelease = nil
	}
}

// Drop ends the recorded step, as Settle, for caches about to be dropped
// (Engine.ResetSessions).
func (d *BatchDecoder) Drop() {
	d.Settle()
	d.rows = nil
}
