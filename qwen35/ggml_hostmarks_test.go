//go:build ggml

package qwen35

import (
	"fmt"
	"math"
	"testing"

	"github.com/guregodevo/janis/qwen"
)

// JANIS_HOST_MARKS=1: A MARK KEPT IN HOST MEMORY GIVES THE NEXT TURN'S LOGITS,
// on ggml.
//
// A conversation's first turn is generated, then a second prompt that
// parts from it after the first prompt is prefilled: it returns to the mark
// at the end of the first prompt but its last token. Once with the marks on
// the device, once in host memory: the same marks and the same logits, and
// with the flag no mark of a recurrent layer is left on the device. A third
// run zeroes one layer's mark in host memory and the logits change: the
// second prompt was read from the mark, not prefilled again.
//
//	JANIS_BATCH_E2E=1 go test -tags ggml ./qwen35 -run HostMemory -v
func TestAMarkKeptInHostMemoryGivesTheNextTurnsLogits(t *testing.T) {
	b, m := ggmlModel(t)
	defer b.Close()
	defer func(old bool) { hostMarks = old }(hostMarks)
	first := []int32{785, 6722, 315, 9625, 374, 40, 1079, 264, 2632, 315, 279, 1879, 13}
	second := append(append([]int32{}, first...), 9707, 11, 1879)
	turn := func(host, zero bool) (logits []float32, marks string, onHost, onDevice int) {
		hostMarks = host
		s := m.NewSession()
		s.Generate(b, first, 4, qwen.SampleParams{})
		for _, c := range s.Caches {
			if lc, ok := c.(*LinearCache); ok {
				for at, mk := range lc.marks {
					if mk.hstate != nil {
						onHost++
					}
					if mk.state != nil {
						onDevice++
					}
					if zero && mk.hstate != nil {
						st := b.FromHost(mk.hstate)
						mk.hstate = b.ToHost(b.FromFloats(make([]float32, mk.hstate.Size()/4), st.Shape()...))
						lc.marks[at], zero = mk, false
					}
				}
			}
		}
		return s.Prefill(b, second, nil), fmt.Sprint(s.Marks()), onHost, onDevice
	}
	want, wantMarks, _, devMarks := turn(false, false)
	got, gotMarks, onHost, onDevice := turn(true, false)
	zeroed, _, _, _ := turn(true, true)
	if devMarks == 0 {
		t.Fatal("the first turn left no mark on the device without the flag: nothing to move")
	}
	if onHost != devMarks || onDevice != 0 {
		t.Fatalf("with JANIS_HOST_MARKS=1: %d marks in host memory, %d on the device; want %d and 0", onHost, onDevice, devMarks)
	}
	if gotMarks != wantMarks {
		t.Fatalf("marks %s, want %s", gotMarks, wantMarks)
	}
	worst := 0.0
	for i := range want {
		worst = math.Max(worst, math.Abs(float64(got[i]-want[i])))
	}
	if worst != 0 || len(got) != len(want) {
		t.Fatalf("the second prompt's logits differ by up to %g", worst)
	}
	moved := 0.0
	for i := range want {
		moved = math.Max(moved, math.Abs(float64(zeroed[i]-want[i])))
	}
	if moved == 0 {
		t.Fatal("a zeroed mark in host memory left the logits as they were: the second prompt did not read the mark")
	}
	t.Logf("%d recurrent-layer marks in host memory; marks %s; the second prompt's logits equal; one zeroed mark moves them by up to %.3g", onHost, gotMarks, moved)
}

// JANIS_HOST_MARKS_LATER=1: A MARK COPIED TO HOST MEMORY OFF THE ENGINE'S
// THREAD GIVES THE NEXT TURN'S LOGITS, on ggml.
//
// The scenario above with the copies made later. Read at once, while a copy
// may still be on its way, the second prompt returns to the mark on the
// device; read after the copies are made and settled, no recurrent layer's
// mark is left on the device and it returns to the mark in host memory.
// Both give the logits of the marks kept on the device.
//
//	JANIS_BATCH_E2E=1 go test -tags ggml ./qwen35 -run HostMemory -v
func TestAMarkCopiedToHostMemoryLaterGivesTheNextTurnsLogits(t *testing.T) {
	b, m := ggmlModel(t)
	defer b.Close()
	defer func(old bool) { hostMarks = old }(hostMarks)
	defer SetHostMarksLater(SetHostMarksLater(false))
	first := []int32{785, 6722, 315, 9625, 374, 40, 1079, 264, 2632, 315, 279, 1879, 13}
	second := append(append([]int32{}, first...), 9707, 11, 1879)
	turn := func(host, later, settle bool) (logits []float32, onHost, onDevice, pending int) {
		hostMarks = host
		SetHostMarksLater(later)
		s := m.NewSession()
		s.Generate(b, first, 4, qwen.SampleParams{})
		if settle {
			for _, c := range s.Caches {
				if lc, ok := c.(*LinearCache); ok {
					for _, mk := range lc.marks {
						if mk.copied[0] != nil {
							<-mk.copied[0]
							<-mk.copied[1]
						}
					}
				}
			}
			qwen.SettleMarks(b, []*qwen.Session{s})
		}
		for _, c := range s.Caches {
			if lc, ok := c.(*LinearCache); ok {
				for _, mk := range lc.marks {
					if mk.copied[0] != nil {
						pending++
					} else if mk.hstate != nil {
						onHost++
					}
					if mk.state != nil {
						onDevice++
					}
				}
			}
		}
		return s.Prefill(b, second, nil), onHost, onDevice, pending
	}
	want, _, devMarks, _ := turn(false, false, false)
	atOnce, _, _, pending := turn(true, true, false)
	settled, onHost, onDevice, left := turn(true, true, true)
	if devMarks == 0 || pending == 0 {
		t.Fatalf("%d marks on the device without the flags, %d copies asked for with them: nothing to compare", devMarks, pending)
	}
	if onHost != devMarks || onDevice != 0 || left != 0 {
		t.Fatalf("settled: %d marks in host memory, %d on the device, %d still waiting; want %d, 0 and 0", onHost, onDevice, left, devMarks)
	}
	for name, got := range map[string][]float32{"read at once": atOnce, "read once settled": settled} {
		worst := 0.0
		for i := range want {
			worst = math.Max(worst, math.Abs(float64(got[i]-want[i])))
		}
		if worst != 0 || len(got) != len(want) {
			t.Fatalf("%s: the second prompt's logits differ by up to %g", name, worst)
		}
	}
	t.Logf("%d marks copied later: the second prompt's logits equal read at once (the mark on the device) and once settled (in host memory)", devMarks)
}
