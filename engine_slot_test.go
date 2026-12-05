package llm

import (
	"testing"

	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/qwen"
)

func seq(from, n int) []int32 {
	ids := make([]int32, n)
	for i := range ids {
		ids[i] = int32(from + i)
	}
	return ids
}

// slotsOf is an engine whose slots hold convs, each begun with a prompt of
// first tokens (0: the slot holds nothing), used in their order.
func slotsOf(convs [][]int32, first []int) *Engine {
	e := &Engine{slotBusy: make([]bool, len(convs)), slotUsed: make([]int, len(convs)), slotFirst: first}
	for i, c := range convs {
		e.slots = append(e.slots, &qwen.Session{IDs: c})
		if len(c) > 0 {
			e.slotClock++
			e.slotUsed[i] = e.slotClock
		}
	}
	return e
}

// Two agents share a system prompt of 80 tokens. Agent B's prompt took agent
// A's free slot for the 80 tokens it shares, an empty slot beside it, and
// wrote over A's conversation: A's next call read it all again and took
// B's slot the same way.
func TestAPromptOfAnotherConversationLeavesTheSlotOfTheFirst(t *testing.T) {
	system := seq(0, 80)
	a := append(append([]int32{}, system...), seq(1000, 40)...) // A's prompt, 100, and its reply, 20
	b := append(append([]int32{}, system...), seq(2000, 20)...)
	e := slotsOf([][]int32{a, nil, nil}, []int{100, 0, 0})
	if got := e.pickSlot(b); got != 1 {
		t.Fatalf("another conversation sharing the system prompt: slot %d, want the empty slot 1", got)
	}
}

func TestAConversationStaysOnItsSlot(t *testing.T) {
	system := seq(0, 80)
	a := append(append([]int32{}, system...), seq(1000, 40)...)
	other := append(append([]int32{}, system...), seq(3000, 60)...)
	e := slotsOf([][]int32{other, a, nil}, []int{140, 100, 0})
	for name, prompt := range map[string][]int32{
		"its next turn":      append(append([]int32{}, a...), seq(5000, 30)...),
		"its reply again":    a[:100],
		"its turn rewritten": append(append([]int32{}, a[:100]...), seq(6000, 10)...),
	} {
		if got := e.pickSlot(prompt); got != 1 {
			t.Errorf("%s: slot %d, want its slot 1", name, got)
		}
	}
}

// With no empty slot the least recently used conversation goes, not the one
// sharing most.
func TestWithNoEmptySlotTheLeastRecentlyUsedGoes(t *testing.T) {
	system := seq(0, 80)
	old := seq(9000, 50) // shares nothing
	a := append(append([]int32{}, system...), seq(1000, 40)...)
	e := slotsOf([][]int32{old, a}, []int{50, 100})
	b := append(append([]int32{}, system...), seq(2000, 20)...)
	if got := e.pickSlot(b); got != 0 {
		t.Fatalf("slot %d, want the least recently used slot 0", got)
	}
	e.slotBusy[0] = true
	if got := e.pickSlot(b); got != 1 {
		t.Fatalf("the only free slot: %d, want 1", got)
	}
	e.slotBusy[1] = true
	if got := e.pickSlot(b); got != -1 {
		t.Fatalf("every slot busy: %d, want -1", got)
	}
}

type heldTensor []int

func (h *heldTensor) Shape() []int { return *h }

// oneCache is a cache of one tensor, a row of a stack or its own.
type oneCache struct {
	t    *heldTensor
	lent bool
}

func (c *oneCache) Len() int                     { return 1 }
func (c *oneCache) CanTruncate(int) bool         { return true }
func (c *oneCache) Truncate(engine.Backend, int) {}
func (c *oneCache) Mark()                        {}
func (c *oneCache) Forget(int)                   {}
func (c *oneCache) Tensors() []engine.Tensor     { return []engine.Tensor{c.t} }
func (c *oneCache) Lent() bool                   { return c.lent }

// A backend out of room is given the least recently used conversation that
// waits for its next call: not a reply decoding, not the slot a prompt is
// read on, not a conversation whose caches are rows of a stack. With none
// left it is given nothing, and the allocation fails as before.
func TestABackendOutOfRoomIsGivenTheLeastRecentlyUsedWaitingConversation(t *testing.T) {
	e := slotsOf([][]int32{seq(0, 10), seq(100, 10), seq(200, 10), seq(300, 10), seq(400, 10)}, []int{5, 5, 5, 5, 5})
	held := make([]*heldTensor, len(e.slots))
	for i, s := range e.slots {
		held[i] = &heldTensor{i}
		s.Caches = []qwen.LayerCache{&oneCache{t: held[i], lent: i == 1}}
	}
	e.slotUsed = []int{1, 2, 3, 4, 5}
	e.slotBusy[0] = true // the oldest decodes
	e.beginning = 2      // a prompt is read on the third
	// Slot 1 is a row of a stack: slot 3 goes, then slot 4, then nothing.
	for _, want := range []int{3, 4} {
		ts := e.giveUpWaiting()
		if len(ts) != 1 || ts[0] != engine.Tensor(held[want]) {
			t.Fatalf("given %v, want the caches of slot %d", ts, want)
		}
		if e.slots[want].Caches != nil || len(e.slots[want].IDs) != 0 || e.slotFirst[want] != 0 {
			t.Fatalf("slot %d still holds its conversation", want)
		}
	}
	if ts := e.giveUpWaiting(); ts != nil {
		t.Fatalf("given %v with no conversation left to give", ts)
	}
	for _, i := range []int{0, 1, 2} {
		if e.slots[i].Caches == nil || len(e.slots[i].IDs) != 10 {
			t.Errorf("slot %d lost its conversation", i)
		}
	}
}
