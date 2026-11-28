//go:build ggml

package ggml

import "time"

// Stats is what the graphs computed since the last TakeStats were, for
// measuring a decode step: how many graphs ran (flushes and runs of a
// recorded step), their nodes, the results recorded and how many of those
// were held past their graph, the largest buffer a graph's intermediates
// took, the bytes its results would take with no reuse, and the time the
// device computed.
type Stats struct {
	Graphs, Nodes, Results, Held int
	Peak, Unreused               int64
	Compute                      time.Duration
}

// TakeStats returns the stats gathered since the last call and starts
// again.
func (b *Backend) TakeStats() Stats {
	b.mu.Lock()
	defer b.mu.Unlock()
	s := b.stats
	b.stats = Stats{}
	return s
}

// addGraph counts one computed graph. Called with b.mu held, or by a
// recorded step's run (one generation at a time, as every call).
func (s *Stats) addGraph(nodes, results, held int, bytes, unreused int64, compute time.Duration) {
	s.Graphs++
	s.Nodes += nodes
	s.Results += results
	s.Held += held
	s.Peak = max(s.Peak, bytes)
	s.Unreused += unreused
	s.Compute += compute
}
