package qwen35

import (
	"os"

	"github.com/guregodevo/janis/engine"
	"github.com/guregodevo/janis/qwen"
)

// moveRows is JANIS_MOVE_ROWS=1 (janis#95): conversations joining a batch
// are stacked and pooled ahead of its first step (joinAhead).
var moveRows = os.Getenv("JANIS_MOVE_ROWS") == "1"

// joinAhead stacks the conversations' recurrent states and pools their keys
// and values before a batched step, one layer at a time, and frees each
// row's own copy once its layer's stack or pool holds it. The step then
// reads the stacks and pools as they are, and is recorded on them at once.
// Built inside the step, every row was held twice until the step's graph
// had run (its own copy beside its row of the stack or pool), with the
// step's new states beside both: 16 conversations of the 27B on a 32 GB
// card ran out of memory there. A layer whose rows are already stacked or
// pooled in this order is left as it is.
func (d *BatchDecoder) joinAhead(b engine.Backend, caches [][]qwen.LayerCache, offsets []int) {
	sw, ok := b.(engine.Sweeper)
	if !ok || len(caches) < 2 {
		return
	}
	kp, pools := b.(engine.KVPooler)
	if _, ok := b.(engine.RowAttention); !ok {
		pools = false
	}
	B := len(caches)
	for i, blk := range d.m.Blocks {
		var old, kept []engine.Tensor
		switch {
		case blk.Linear != nil:
			col := make([]*LinearCache, B)
			for j := range caches {
				col[j] = caches[j][i].(*LinearCache)
			}
			if col[0].lentStack(col) != nil {
				continue
			}
			for _, c := range col {
				old = append(old, c.Tensors()...)
				c.own()
			}
			conv, state := blk.Linear.stackTails(b, col), blk.Linear.stackStates(b, col)
			sw.Pin(conv, state)
			for j, c := range col {
				c.Conv, c.State = nil, nil
				c.lent = &lentRow{b: b, conv: conv, state: state, row: j}
				kept = append(kept, c.Tensors()...)
			}
		case blk.Attn != nil && pools:
			col := make([]*qwen.KVCache, B)
			for j := range caches {
				col[j] = caches[j][i].(*qwen.KVCache)
			}
			if sharedPool(col, offsets) != nil {
				continue
			}
			for _, c := range col {
				old = append(old, c.Tensors()...)
			}
			pool := blk.Attn.pooled(kp, col, offsets)
			sw.Pin(pool.Tensors()...)
			kept = pool.Tensors()
		default:
			continue
		}
		live := make(map[engine.Tensor]bool, len(kept))
		for _, t := range kept {
			live[t] = true
		}
		for _, t := range old {
			if !live[t] {
				sw.Unpin(t)
			}
		}
		sw.Sweep() // the layer's copies run, then its rows' own copies are freed
	}
}
