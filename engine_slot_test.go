package llm

import (
	"testing"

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
