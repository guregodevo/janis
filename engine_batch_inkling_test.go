package llm

import (
	"fmt"
	"path/filepath"
	"testing"

	"github.com/guregodevo/janis/chat"
	"github.com/guregodevo/janis/engine"
	"github.com/guregodevo/janis/inkling2"
	"github.com/guregodevo/janis/qwen"
	"github.com/guregodevo/janis/safetensors"
)

// inklingEngine is an Engine on the tiny Inkling 2 model of inkling2's
// tests, on this build's backend (JANIS_BACKEND=ggml with -tags ggml for
// ggml on a Mac), with no tokenizer: the slots are driven by their sessions.
func inklingEngine(t *testing.T) (*Engine, *inkling2.Model) {
	t.Helper()
	dir := filepath.Join("inkling2", "testdata", "tiny-f32")
	cfg, err := inkling2.LoadConfig(dir)
	if err != nil {
		t.Fatal(err)
	}
	st, err := safetensors.OpenModel(dir)
	if err != nil {
		t.Fatal(err)
	}
	b := newBackend()
	if c, ok := b.(interface{ Close() }); ok {
		t.Cleanup(c.Close)
	}
	m, err := inkling2.LoadModel(b, st, cfg)
	if err != nil {
		t.Skip(err)
	}
	pinAll(b)
	return &Engine{bk: b, ink2: m, ink: &chat.InklingMarks{}, session: m.NewSession()}, m
}

func withParallel(t *testing.T, n int) {
	old := parallel
	parallel = n
	t.Cleanup(func() { parallel = old })
}

// INKLING 2 DECODES ITS SLOTS TOGETHER.
//
// JANIS_PARALLEL unset, Inkling 2 decodes one reply at a time, as before.
// At 3 it has three slots and its own batch decoder; slot 0 is the main
// session, unless that session reads pictures. Three replies begun on the
// slots and stepped by StepChats, each dropped from the batch when done as
// the server's loop drops it, are the replies of sessions decoding alone.
// JANIS_FIXED_ROWS=1 is Qwen3.5's: on Inkling 2 the slots decode as
// without it. The same with JANIS_INKLING_ROWS=1, the rows pooled on a
// backend that pools them (ggml): each change of the replies takes them
// back from the batch (Engine.settleSlots); and with the steps recorded
// as well (JANIS_GGML_REPLAY=cpu), where the backend records them: each
// set of replies records its step and runs it again.
func TestInklingDecodesItsSlotsTogether(t *testing.T) {
	for _, tc := range []struct{ rows, replay string }{{"", ""}, {"1", ""}, {"1", "cpu"}} {
		t.Run("JANIS_INKLING_ROWS="+tc.rows+",JANIS_GGML_REPLAY="+tc.replay, func(t *testing.T) {
			t.Setenv("JANIS_INKLING_ROWS", tc.rows)
			t.Setenv("JANIS_GGML_REPLAY", tc.replay)
			inklingSlotsTogether(t, tc.replay != "")
		})
	}
}

// inklingSlotsTogether is TestInklingDecodesItsSlotsTogether's check; with
// replay a step of several replies may be recorded and run again.
func inklingSlotsTogether(t *testing.T, replay bool) {
	e, m := inklingEngine(t)
	if got := e.Slots(); got != 1 {
		t.Fatalf("JANIS_PARALLEL unset: %d slots, want 1", got)
	}
	withParallel(t, 3)
	if got := e.Slots(); got != 3 {
		t.Fatalf("JANIS_PARALLEL=3: %d slots, want 3", got)
	}
	old := fixedRows
	fixedRows = true
	t.Cleanup(func() { fixedRows = old })
	if e.fixedRowsOn() {
		t.Error("fixed rows are on for Inkling 2")
	}
	e.slotSessions()
	if _, ok := e.slotDecoder.(*inkling2.BatchDecoder); !ok {
		t.Fatalf("the slots decode with %T", e.slotDecoder)
	}
	if e.slots[0] != e.session {
		t.Error("slot 0 is not the main session")
	}

	prompts := []struct {
		ids []int32
		gen int
	}{
		{[]int32{5, 17, 3}, 4},
		{[]int32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}, 7},
		{[]int32{9, 40, 3, 99, 42, 7}, 10},
	}
	var live []Reply
	gens := make([]*qwen.Gen, len(prompts))
	ran := map[string]int{}
	for i, p := range prompts {
		g := e.slots[i].Begin(e.bk, p.ids, p.gen, qwen.SampleParams{})
		if g == nil {
			t.Fatalf("reply %d did not begin", i)
		}
		gens[i] = g
		live = append(live, &chatGen{slot: i, g: g})
	}
	for steps := 0; len(live) > 0; steps++ {
		if steps > 20 {
			t.Fatal("the replies do not end")
		}
		e.StepChats(live)
		got := e.slotDecoder.Ran()
		if got != "plain" && !(replay && len(live) > 1 && (got == "record" || got == "replay")) {
			t.Errorf("a step of %d replies ran %q", len(live), got)
		}
		ran[got]++
		for j := len(live) - 1; j >= 0; j-- {
			if live[j].Done() {
				live = append(live[:j], live[j+1:]...)
			}
		}
	}
	if _, ok := e.bk.(engine.RelRows); ok && replay && ran["replay"] == 0 {
		t.Errorf("the steps ran %v: none replayed", ran)
	}
	for i, p := range prompts {
		got := gens[i].Finish()
		want := m.NewBatchSession().Generate(e.bk, p.ids, p.gen, qwen.SampleParams{})
		if fmt.Sprint(got) != fmt.Sprint(want) {
			t.Errorf("reply %d: together %v, alone %v", i, got, want)
		}
	}

	// A model that reads pictures, or whose main session speculates, keeps
	// that session out of the slots; no slot speculates.
	for name, set := range map[string]func(){
		"a vision tower": func() { e.vision = &visionState{} },
		"the draft head": func() { e.session.Speculator = noDrafts{} },
	} {
		e.slots, e.vision, e.session.Speculator = nil, nil, nil
		set()
		e.slotSessions()
		for i, s := range e.slots {
			if s == e.session || s.Speculator != nil {
				t.Errorf("with %s slot %d is the main session or speculates", name, i)
			}
		}
	}
}

// noDrafts is a speculator that proposes nothing.
type noDrafts struct{}

func (noDrafts) Propose(engine.Backend, int32, []qwen.LayerCache) []int32 { return nil }
