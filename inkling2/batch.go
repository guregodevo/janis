package inkling2

import (
	"fmt"

	"github.com/guregodevo/janis/engine"
	"github.com/guregodevo/janis/qwen"
)

// BatchDecoder runs decode steps of several conversations, one token each,
// in one forward (qwen.BatchStepper): every weight, the routed experts
// above all, is read once a step for all of them. Each step is computed as
// usual; none is recorded to run again.
type BatchDecoder struct {
	m *Model
	// Last is how the last Step ran: "plain" (computed as usual), as
	// qwen35.BatchDecoder names its steps.
	Last string
}

// NewBatchDecoder is a batch decoder for the model. The conversations it
// decodes are sessions of NewBatchSession: their caches hold no draft
// head's.
func (m *Model) NewBatchDecoder() *BatchDecoder { return &BatchDecoder{m: m} }

// Step computes one decode step: conversation j reads toks[j] at
// offsets[j] on caches[j]. It returns B rows of UnpaddedVocab logits, row
// j conversation j's.
func (d *BatchDecoder) Step(_ engine.Backend, toks []int32, offsets []int, caches [][]qwen.LayerCache) []float32 {
	m := d.m
	visits := m.Cfg.Visits()
	for j, cs := range caches {
		if len(cs) != visits {
			panic(fmt.Sprintf("inkling2: conversation %d of a batch has %d caches, want %d: a batch decodes sessions of NewBatchSession", j, len(cs), visits))
		}
	}
	c := m.c
	B := len(toks)
	h := m.hiddenRows(c.FromInt32(toks, B), B, offsets, caches, nil)
	d.Last = "plain"
	return c.Floats(m.logits(h))
}

// Ran is how the last Step ran (Last).
func (d *BatchDecoder) Ran() string { return d.Last }

// Settle does nothing: no step is recorded, and the caches are always at
// their lengths.
func (d *BatchDecoder) Settle() {}

// Drop does nothing, as Settle.
func (d *BatchDecoder) Drop() {}
