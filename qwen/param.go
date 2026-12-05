package qwen

import "github.com/guregodevo/memdoorllm/engine"

// Param is one weight an edit may replace, by its checkpoint name: Quant is
// set for an affine-quantized matrix (named by its ".weight"), Plain for a
// tensor the model uses as stored.
type Param struct {
	Name  string
	Quant *QuantLinear
	Plain *engine.Tensor
}

// QuantParam is the Param of the quantized matrix l stored under prefix.
func QuantParam(prefix string, l *QuantLinear) Param {
	return Param{Name: prefix + ".weight", Quant: l}
}

// NormParam is the Param of the norm weight stored under prefix.
func NormParam(prefix string, n *RMSNorm) Param {
	return Param{Name: prefix + ".weight", Plain: &n.Weight}
}

// Reset drops what the session holds, so the next prompt is read from its
// first token: after a weight edit the caches were computed by other weights.
func (s *Session) Reset(b engine.Backend) {
	if sw, ok := b.(engine.Sweeper); ok {
		sw.Unpin(cacheTensors(s.Caches)...)
	}
	s.IDs, s.Caches, s.marks, s.uses = nil, nil, nil, 0
}

// GiveUp drops the conversation and returns the tensors its caches held, for
// a backend out of room to free (engine.RoomMaker). Unlike Reset it calls
// nothing of the backend, which is in the middle of an allocation. It gives
// nothing, and keeps the conversation, when the session holds none or a
// cache of its is a row of a batch's stack or pool.
func (s *Session) GiveUp() []engine.Tensor {
	if s.Caches == nil {
		return nil
	}
	for _, c := range s.Caches {
		if c == nil {
			continue
		}
		if l, ok := c.(interface{ Lent() bool }); ok && l.Lent() {
			return nil
		}
		if kv, ok := c.(*KVCache); ok {
			if p, _ := kv.Lent(); p != nil {
				return nil
			}
		}
	}
	ts := cacheTensors(s.Caches)
	s.IDs, s.Caches, s.marks, s.uses = nil, nil, nil, 0
	return ts
}
