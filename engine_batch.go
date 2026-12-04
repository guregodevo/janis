package llm

import (
	"errors"
	"fmt"
	"github.com/guregodevo/memdoorllm/envvar"
	"log"
	"os"
	"runtime"
	"slices"
	"strings"
	"time"

	"github.com/guregodevo/memdoorllm/engine"
	"github.com/guregodevo/memdoorllm/qwen"
	"github.com/guregodevo/memdoorllm/qwen35"
)

// parallel is how many replies a server decodes together (MEMDOORLLM_PARALLEL).
// 1, the default, decodes one at a time, as before.
var parallel = envInt("MEMDOORLLM_PARALLEL", 1)

// fixedRows (MEMDOORLLM_FIXED_ROWS=1) decodes every slot as a row of its own,
// held while the slot has no reply: a reply that ends leaves its row in
// place, and a new one is written into its slot's row after its prefill.
// The batch's stacks and its recorded step then stay while replies come
// and go, where otherwise each change takes every row back, stacks them
// again and records the step again. Off, the batch is the replies, as before.
// Qwen3.5, and Inkling 2 on pooled rows (fixedRowsOn).
var fixedRows = envvar.Getenv("MEMDOORLLM_FIXED_ROWS") == "1"

// prefillSlice (MEMDOORLLM_PREFILL_SLICE=N, on fixed rows) reads a prompt N
// tokens at a time and decodes a step of the running replies between the
// slices: a prompt of the 27B stopped every stream for its ~400 ms on an
// RTX 5090, 0.54 s at an arrival against vLLM's 0.17, which reads prompt
// chunks in the forwards that decode (r61). Fixed rows keep the batch's
// stacks and its recorded step while a slot is prefilled, which is what a
// step between slices needs. 0, unset: the prompt in one piece.
var prefillSlice = envInt("MEMDOORLLM_PREFILL_SLICE", 0)

// stepBetween decodes one token of the replies of the last StepChats that
// are not done, between two slices of a prompt (prefillSlice).
func (e *Engine) stepBetween() {
	var live []Reply
	for _, r := range e.stepReplies {
		if !r.Done() {
			live = append(live, r)
		}
	}
	if len(live) == 0 {
		return
	}
	t := time.Now()
	e.stepChats(live)
	e.stepsBetween += time.Since(t)
}

// beginLate (MEMDOORLLM_BEGIN_LATE=1) leaves a prompt's last token to the next
// batched step on moving rows too, as fixed rows do: a prompt read its
// last token in a forward of its own, ~20 ms of a 27B prompt on an
// RTX 5090 (r59: 3.7 ms to build and ~15 to compute), every weight read
// for one token. The reply's first token then comes with the step.
var beginLate = envvar.Getenv("MEMDOORLLM_BEGIN_LATE") == "1"

// residentLogger is a backend that prints what its buffers hold
// (ggml with MEMDOORLLM_GGML_MEMLOG=1).
type residentLogger interface{ LogResident(after string) }

// ErrNoSlot is BeginChat's answer when every slot holds a reply.
var ErrNoSlot = errors.New("llm: every slot holds a reply")

// tokensHeld is what the busy slots hold against tokenBudget.
func (e *Engine) tokensHeld() int {
	n := 0
	for i, busy := range e.slotBusy {
		if busy {
			n += e.slotTokens[i]
		}
	}
	return n
}

// ErrNoRoom is BeginChat's answer when a prompt's prefill found no room on
// the device. Only that prompt's slot is dropped: the replies decoding keep
// their rows, and the prompt can begin again once one of them ends. Four
// coder conversations of ~19k tokens on an RTX 5090: one prefill out of
// room failed the three replies decoding beside it as well (#141).
var ErrNoRoom = errors.New("llm: no room on the device for this prompt")

// A Reply is a chat reply in progress: BeginChat makes one, StepChats
// advances it a token, FinishChat ends it.
type Reply interface{ Done() bool }

// chatGen is the Engine's Reply: a generation on one slot's session.
type chatGen struct {
	slot   int
	g      *qwen.Gen
	opened bool // the prompt ended inside the think block
	// pend: the prompt is being read on the second backend (asyncPrompt);
	// g is set when it joins (joinPending).
	pend *pendingBegin
}

// pendingBegin is a prompt read by a goroutine on the second backend: g
// its reply begun, or failed what its read panicked with.
type pendingBegin struct {
	done   chan struct{}
	g      *qwen.Gen
	failed any
	ids    []int32
	maxTok int
	p      qwen.SampleParams
}

func (c *chatGen) Done() bool { return c.pend == nil && (c.g == nil || c.g.Done()) }

// asyncPrompt (MEMDOORLLM_ASYNC_PROMPT=1, moving rows, the Qwen3.5 family on
// the ggml backend) reads a prompt on a second backend instance of the
// device, its own CUDA stream, by a goroutine of its own, while the replies
// decoding step on: the GPU runs both, so their streams slow during the
// prompt instead of stopping (a spike on the 27B: a stream's longest stall
// ~404 -> ~166 ms, the prompt 404 -> 591 ms, the two together 16% sooner).
var asyncPrompt = envvar.Getenv("MEMDOORLLM_ASYNC_PROMPT") == "1"

// asyncPromptFirst (MEMDOORLLM_ASYNC_PROMPT_PRIORITY, default on) makes the
// second backend's stream the device's highest priority: the prompt's
// kernels go first, the steps' fill the gaps. Off, the two share the GPU
// evenly and a new request's first token waits longer (staggered first
// token p50 0.54 -> 0.70 s, a stream's longest gap 0.49 -> 0.24 s).
var asyncPromptFirst = envvar.Getenv("MEMDOORLLM_ASYNC_PROMPT_PRIORITY") != "0"

// asyncPromptGap (MEMDOORLLM_ASYNC_PROMPT_GAP_MS=N) spaces the decode steps
// at least N ms apart while a prompt is read on the second backend, giving
// the prompt more of the GPU: the replies decoding slow more, its first
// token comes sooner. 0 (the default): the steps run as they come.
var asyncPromptGap = time.Duration(envInt("MEMDOORLLM_ASYNC_PROMPT_GAP_MS", 0)) * time.Millisecond

// asyncOn is whether this prompt is read on the second backend.
func (e *Engine) asyncOn() bool {
	if !asyncPrompt || e.q35 == nil || !e.moveRowsOn() || e.fixedRowsOn() || beginLate || prefillSlice > 0 || ggmlBackend == nil {
		return false
	}
	if c, ok := e.bk.(interface{ IsCUDA() bool }); !ok || !c.IsCUDA() {
		return false
	}
	if e.bk2 == nil {
		e.bk2 = ggmlBackend()
		first := false
		if hp, ok := e.bk2.(interface{ HighPriority() bool }); ok && asyncPromptFirst {
			first = hp.HighPriority()
		}
		log.Printf("memdoorllm: prompts read on a second backend instance beside the steps (MEMDOORLLM_ASYNC_PROMPT); its stream first: %v", first)
	}
	return true
}

// slotsView is the slots by index, nil where a prompt is being read on the
// second backend: that session is its goroutine's until it joins.
func (e *Engine) slotsView() []*qwen.Session {
	if e.slotPending == nil {
		return e.slots
	}
	out := append([]*qwen.Session(nil), e.slots...)
	for i, p := range e.slotPending {
		if p {
			out[i] = nil
		}
	}
	return out
}

// readySlots is the slots whose prompt is not being read on the second
// backend: the others belong to their goroutine until they join.
func (e *Engine) readySlots() []*qwen.Session {
	out := make([]*qwen.Session, 0, len(e.slots))
	for i, s := range e.slots {
		if e.slotPending == nil || !e.slotPending[i] {
			out = append(out, s)
		}
	}
	return out
}

// Slots is how many replies StepChats decodes together: MEMDOORLLM_PARALLEL on a
// Qwen3.5 text model or on Inkling 2, whose batch decoders read the weights
// once for every reply; 1 on any other model, and with MEMDOORLLM_PARALLEL unset.
func (e *Engine) Slots() int {
	if parallel < 2 || (e.q35 == nil && e.ink2 == nil) {
		return 1
	}
	return parallel
}

// slotDecoder is the model's batch decoder (qwen35.BatchDecoder,
// inkling2.BatchDecoder): one decode step of every reply in one forward.
type slotDecoder interface {
	qwen.BatchStepper
	// Settle ends the batch's recorded step, the caches set at their
	// lengths; Drop ends it for caches about to be dropped.
	Settle()
	Drop()
	// Ran is how the last Step ran: "replay", "record" or "plain".
	Ran() string
}

// drainSteps collects the batched step launched ahead, if any
// (qwen.DrainSteps, engine.GPUPipe): every entry to the engine but
// StepChats calls it under mlxComputeMu, before it reads or changes a
// session, a row or a cache.
func (e *Engine) drainSteps() {
	if e.slotDecoder != nil {
		qwen.DrainSteps(e.bk, e.slotDecoder)
	}
}

// fixedRowsOn is whether the slots decode as fixed rows (MEMDOORLLM_FIXED_ROWS):
// on a Qwen3.5 model, and on Inkling 2 when its rows are pooled
// (MEMDOORLLM_INKLING_ROWS=1 on ggml). Inkling 2's per-conversation batch holds
// no row, and decodes as with MEMDOORLLM_FIXED_ROWS unset.
func (e *Engine) fixedRowsOn() bool {
	return fixedRows && (e.q35 != nil || (e.ink2 != nil && e.ink2.PoolsRows()))
}

// padForSlots turns padded cache reads on when replies decode together
// (MEMDOORLLM_GGML_PADDECODE=1 for the process): a batched step, plain or
// recorded, then reads every cache padded to the recorded step's bucket, as
// a reply decoded alone with replay does, and greedy replies decoded
// together are the replies decoded alone. Exact reads round a few logits
// differently and can flip a near tie. MEMDOORLLM_PARALLEL unset leaves the
// reads as they were.
func (e *Engine) padForSlots() {
	if e.Slots() > 1 && envvar.Getenv("MEMDOORLLM_GGML_PADDECODE") == "" {
		os.Setenv("MEMDOORLLM_GGML_PADDECODE", "1")
	}
}

// slotSessions makes the slots' sessions once. Slot 0 is the main session,
// so a server that decoded one reply at a time before keeps its prefix.
func (e *Engine) slotSessions() {
	if e.slots != nil {
		return
	}
	n := e.Slots()
	e.slots = make([]*qwen.Session, n)
	e.slotBusy = make([]bool, n)
	e.slotTokens = make([]int, n)
	e.slotUsed = make([]int, n)
	newSession := e.newSlotSession()
	e.slots[0] = e.session
	if e.ink2 != nil && (e.vision != nil || e.session.Speculator != nil) {
		// Inkling 2's main session is no slot when it reads pictures, which
		// a batch does not (a request with one is served alone, on the main
		// session, between the batch's steps), or when it speculates with
		// the draft head, whose cache a batched step does not feed.
		e.slots[0] = newSession()
	}
	for i := 1; i < n; i++ {
		e.slots[i] = newSession()
	}
	if e.ink2 != nil {
		e.slotDecoder = e.ink2.NewBatchDecoder()
	} else {
		e.slotDecoder = e.q35.NewBatchDecoder()
	}
	if e.fixedRowsOn() && e.q35 != nil && envvar.Getenv("MEMDOORLLM_POOL_SPARE") == "" {
		// A pool with room for a few more turns: a reply that joins a
		// pool with no room for it stacks every row again. Inkling 2's
		// full visits are rings on fixed rows, which a reply joins at any
		// step: their spare stays the default, 32 KiB a slot a row of
		// Inkling 2 Mini.
		os.Setenv("MEMDOORLLM_POOL_SPARE", "2048")
	}
	e.slotStats = newBatchStats()
}

// newSlotSession is how a slot's session is made: Inkling 2's without the
// draft head, whose cache a batched step does not feed.
func (e *Engine) newSlotSession() func() *qwen.Session {
	if e.ink2 != nil {
		return e.ink2.NewBatchSession
	}
	return e.q35.NewSession
}

// settleSlots ends the batch's recorded step and takes back the rows the
// slots lent to it: before a slot is used alone or the batch changes.
func (e *Engine) settleSlots() {
	e.slotDecoder.Settle()
	qwen.Release(e.bk, e.slots)
	e.slotStep = nil
}

// moveRowsOn: rows stay in the batch's stacks across a change of the batch
// (engine.MoveRows, Qwen3.5 without fixed rows): the next step builds its
// stacks from the old ones, and only a reply that ends takes its row back.
func (e *Engine) moveRowsOn() bool {
	return engine.MoveRows && e.ink2 == nil && !e.fixedRowsOn()
}

// settleStep ends the batch's recorded step and takes back slot's rows
// alone (moveRowsOn): the other rows stay in the stacks. slot -1 takes
// none back.
func (e *Engine) settleStep(slot int) {
	e.slotDecoder.Settle()
	if slot >= 0 {
		qwen.Reclaim(e.bk, e.slotsView(), slot)
		if f, ok := e.bk.(interface{ FlushOwned() }); ok {
			f.FlushOwned() // the row's copies run before the stacks change
		}
	}
	e.slotStep = nil
}

// restackSlots takes every row back from the batch and frees the old
// stacks, for the next step to stack the rows again (fixed rows: a reply
// that could not join, or a pool with no room left). The next step's pool
// is made while the rows' copies are held; the old pool held too ran a
// 6-slot 27B out of a 48 GB card.
func (e *Engine) restackSlots(why string) {
	if e.slotStats != nil {
		// With MEMDOORLLM_BATCH_STATS=1: why, at once. A restack of many rows can
		// run out of memory before the stats' next line.
		busy := 0
		for _, b := range e.slotBusy {
			if b {
				busy++
			}
		}
		log.Printf("fixed rows: every row taken back and stacked again: %s (%d of %d slots busy)", why, busy, len(e.slots))
	}
	e.settleSlots()
	if sw, ok := e.bk.(engine.Sweeper); ok {
		sw.Sweep()
	}
}

// growPools gives the batch's pools of keys and values room for what
// every slot's reply reaches (qwen.GrowPools), the recorded step ended
// first: the rows stay in the stacks. A pool was sized for the replies
// known when it was made, and a later, longer one filled it mid-reply:
// every row was then taken back and stacked again, which 20 rows of the
// 27B had no memory for (r64). On a backend whose pools do not grow the
// rows are stacked again, as before.
func (e *Engine) growPools() {
	e.slotDecoder.Settle()
	if e.q35 != nil && qwen.GrowPools(e.slots, qwen35.PoolSpare()) {
		e.poolGrows++
		return
	}
	e.restackSlots(qwen.PoolFullAt(e.slots))
}

// pickSlot is the free slot whose tokens share the longest prefix with ids,
// the least recently used among equals; -1 when every slot is busy. An
// agent's next call lands on the slot that holds its conversation. With
// engine.RowPrefix on fixed rows the first among equals: the replies stay
// in the first slots, which are the ones a step computes.
func (e *Engine) pickSlot(ids []int32) int {
	best, bestLen := -1, -1
	firstSlots := engine.RowPrefix > 0 && e.fixedRowsOn()
	for i, s := range e.slots {
		if e.slotBusy[i] {
			continue
		}
		n := sharedPrefix(s.IDs, ids)
		if n > bestLen || (n == bestLen && !firstSlots && e.slotUsed[i] < e.slotUsed[best]) {
			best, bestLen = i, n
		}
	}
	return best
}

func sharedPrefix(a, b []int32) int {
	n := 0
	for n < len(a) && n < len(b) && a[n] == b[n] {
		n++
	}
	return n
}

// BeginChat prefills msgs on a free slot and samples the reply's first
// token: Chat's prompt, sampling and token budget. It returns ErrNoSlot when
// every slot is busy, and a nil Reply when opts.Cancel fired during the
// prefill. A message with images is refused: the slots read text only.
func (e *Engine) BeginChat(msgs []Message, opts Options, onDelta func(string)) (Reply, error) {
	for _, m := range msgs {
		if len(m.Images) > 0 {
			return nil, errors.New("llm: a batched reply reads text only")
		}
	}
	te := time.Now()
	ids := e.tok.Encode(e.prompt(msgs, opts))
	p, maxTok := e.sampleParams(opts, onDelta)
	maxTok = e.replyBudget(opts, maxTok, len(ids))
	encoded := time.Since(te)

	mlxComputeMu.Lock()
	defer mlxComputeMu.Unlock()
	e.drainSteps()
	e.slotSessions()
	e.slotStats.add("encode", encoded)
	slot := e.pickSlot(ids)
	if slot < 0 {
		return nil, ErrNoSlot
	}
	need := len(ids) + maxTok
	if held := e.tokensHeld(); tokenBudget > 0 && held > 0 && held+need > tokenBudget {
		// Beside the replies decoding, this one's tokens would pass what
		// the device holds: it waits for one of them to end, as a prompt
		// whose prefill found no room does.
		return nil, fmt.Errorf("%w: %d tokens beside %d, a budget of %d", ErrNoRoom, need, held, tokenBudget)
	}
	if e.asyncOn() {
		return e.beginAsync(slot, ids, maxTok, p, need, e.opensThinking(opts)), nil
	}
	g, err := e.beginSlotOrNoRoom(slot, ids, maxTok, p)
	if err == nil && g != nil {
		e.slotTokens[slot] = need
	}
	if err != nil {
		return nil, err
	}
	if g == nil {
		return nil, nil
	}
	return &chatGen{slot: slot, g: g, opened: e.opensThinking(opts)}, nil
}

// readyReplies is rs less the replies whose prompt is still being read,
// those read since joined; with none ready it waits for the first prompt.
func (e *Engine) readyReplies(rs []Reply) []Reply {
	var ready []Reply
	var waiting []*chatGen
	for _, r := range rs {
		c := r.(*chatGen)
		if c.pend != nil {
			select {
			case <-c.pend.done:
				e.joinPending(c)
			default:
				waiting = append(waiting, c)
				continue
			}
		}
		if !c.Done() {
			ready = append(ready, r)
		}
	}
	if len(ready) == 0 && len(waiting) > 0 {
		c := waiting[0]
		<-c.pend.done
		e.joinPending(c)
		if !c.Done() {
			ready = append(ready, c)
		}
	}
	return ready
}

// beginAsync takes the slot on the engine's thread (the last prompt's marks
// to host memory, the slot's rows out of the batch's stacks, as beginSlot
// does) and reads the prompt on the second backend by a goroutine. The
// reply joins the batch at the first step after its prompt is read
// (joinPending). Called under mlxComputeMu.
func (e *Engine) beginAsync(slot int, ids []int32, maxTok int, p qwen.SampleParams, need int, opened bool) Reply {
	t := time.Now()
	if qwen.MarksToHost(e.bk, e.readySlots(), true) > 0 {
		e.slotStats.add("marks to host", time.Since(t))
		t = time.Now()
	}
	e.settleStep(slot) // the prompt uses the slot alone; the others stay stacked
	e.slotStats.add("settle", time.Since(t))
	if e.slotStats != nil {
		e.slotStats.prefill += len(ids) - sharedPrefix(e.slots[slot].IDs, ids)
	}
	e.slotBusy[slot] = true
	e.slotTokens[slot] = need
	e.slotClock++
	e.slotUsed[slot] = e.slotClock
	if e.slotPending == nil {
		e.slotPending = make([]bool, len(e.slots))
	}
	e.slotPending[slot] = true
	pb := &pendingBegin{done: make(chan struct{}), ids: ids, maxTok: maxTok, p: p}
	s, bk2 := e.slots[slot], e.bk2
	if g, ok := e.bk.(interface {
		Give(engine.Backend, []engine.Tensor)
	}); ok {
		// The session's caches (a prefix the prompt may reuse, its marks)
		// are the second backend's while the prompt is read; it hands them
		// back with the rest at the prompt's end.
		g.Give(bk2, s.CacheTensors())
	}
	go func() {
		runtime.LockOSThread()
		defer runtime.UnlockOSThread()
		e.bk2Mu.Lock()
		defer e.bk2Mu.Unlock()
		defer close(pb.done)
		defer func() {
			if r := recover(); r != nil {
				pb.failed = r
			}
			// What the prompt made is the engine's backend's from here,
			// before another prompt reads on this one: the second backend
			// only ever tracks the prompt it reads, which the engine's
			// thread never touches, and only that thread pins and frees
			// the rest.
			if h, ok := bk2.(interface{ HandOver(engine.Backend) }); ok {
				h.HandOver(e.bk)
			}
		}()
		pb.g = s.Begin(bk2, ids, maxTok, p)
	}()
	return &chatGen{slot: slot, pend: pb, opened: opened}
}

// joinPending takes in a reply whose prompt was read on the second backend
// (done closed): its Gen, or on a prompt that found no room the prompt read
// again on the engine's own backend. Called under mlxComputeMu.
func (e *Engine) joinPending(c *chatGen) {
	pb := c.pend
	c.pend = nil
	e.slotPending[c.slot] = false
	if pb.failed != nil {
		if !noRoom(pb.failed) {
			panic(pb.failed)
		}
		e.slots[c.slot].Reset(e.bk)
		c.g = e.beginSlot(c.slot, pb.ids, pb.maxTok, pb.p)
		return
	}
	c.g = pb.g
}

// beginSlotOrNoRoom is beginSlot, or ErrNoRoom when the device had no room
// for the prefill: the slot's session is dropped (its caches may hold part
// of the prompt) and the device's dropped results swept. Any other failure
// goes on up, to the server's reset of every session. Called under
// mlxComputeMu.
func (e *Engine) beginSlotOrNoRoom(slot int, ids []int32, maxTok int, p qwen.SampleParams) (g *qwen.Gen, err error) {
	defer func() {
		r := recover()
		if r == nil {
			return
		}
		if !noRoom(r) {
			panic(r)
		}
		e.slots[slot].Reset(e.bk)
		e.slotBusy[slot] = false
		if sw, ok := e.bk.(engine.Sweeper); ok {
			sw.Sweep()
		}
		g, err = nil, fmt.Errorf("%w: %v", ErrNoRoom, r)
	}()
	return e.beginSlot(slot, ids, maxTok, p), nil
}

// noRoom is whether a panic is the ggml backend finding no room on the
// device (ggml.go: "ggml: no room on the device for ...").
func noRoom(r any) bool {
	s, ok := r.(string)
	return ok && strings.HasPrefix(s, "ggml: no room on the device")
}

// beginSlot prefills ids on the free slot and begins its reply: BeginChat
// once the slot is picked. Called under mlxComputeMu.
func (e *Engine) beginSlot(slot int, ids []int32, maxTok int, p qwen.SampleParams) *qwen.Gen {
	t := time.Now()
	if qwen.MarksToHost(e.bk, e.slots, true) > 0 {
		e.slotStats.add("marks to host", time.Since(t)) // the last prompt's, before this one is read
		t = time.Now()
	}
	if e.fixedRowsOn() {
		qwen.Reclaim(e.bk, e.slots, slot) // the prefill uses the slot alone
		e.slotStats.add("reclaim", time.Since(t))
	} else if e.moveRowsOn() {
		e.settleStep(slot) // the prefill uses the slot alone; the others stay stacked
		e.slotStats.add("settle", time.Since(t))
	} else {
		e.settleSlots() // the prefill uses the slot alone
		e.slotStats.add("settle", time.Since(t))
	}
	if e.slotStats != nil {
		e.slotStats.prefill += len(ids) - sharedPrefix(e.slots[slot].IDs, ids)
	}
	t = time.Now()
	var g *qwen.Gen
	if e.fixedRowsOn() || (beginLate && e.q35 != nil && e.Slots() > 1) {
		s := e.slots[slot]
		if prefillSlice > 0 && e.q35 != nil && e.fixedRowsOn() {
			chunk, between := s.PrefillChunk, s.BetweenChunks
			s.PrefillChunk, s.BetweenChunks = prefillSlice, e.stepBetween
			e.stepsBetween = 0
			defer func() { s.PrefillChunk, s.BetweenChunks = chunk, between }()
		}
		g = s.BeginLate(e.bk, ids, maxTok, p) // the last token in the next step
	} else {
		g = e.slots[slot].Begin(e.bk, ids, maxTok, p)
	}
	e.slotStats.add("prefill", time.Since(t)-e.stepsBetween)
	e.stepsBetween = 0
	memLog, _ := e.bk.(residentLogger)
	if memLog != nil {
		memLog.LogResident(fmt.Sprintf("slot %d prefill of %d tokens", slot, len(ids)))
	}
	if e.fixedRowsOn() {
		if qwen.PoolsShort(e.slots) {
			// The reply reaches past the pools' room: more room before it joins.
			t = time.Now()
			e.growPools()
			e.slotStats.add("grow", time.Since(t))
		}
		t = time.Now()
		if !qwen.Relend(e.bk, e.slots, slot) {
			e.restackSlots(fmt.Sprintf("slot %d could not join its row", slot))
			e.slotStats.add("relend failed", time.Since(t))
		} else {
			e.slotStats.add("relend", time.Since(t))
		}
		if memLog != nil {
			memLog.LogResident(fmt.Sprintf("slot %d join", slot))
		}
	}
	if g == nil {
		return nil
	}
	e.slotBusy[slot] = true
	e.slotClock++
	e.slotUsed[slot] = e.slotClock
	return g
}

// StepChats decodes one token of every reply not done, in one forward. Keep
// the replies' order from step to step: the model keeps the batch's stacked
// state while the rows stay the same.
func (e *Engine) StepChats(rs []Reply) {
	mlxComputeMu.Lock()
	defer mlxComputeMu.Unlock()
	e.stepChats(rs)
}

// stepChats is StepChats with the engine's lock held: a prefill in slices
// calls it between two slices (stepBetween).
func (e *Engine) stepChats(rs []Reply) {
	for _, r := range rs {
		if engine.GPUPipe && !e.fixedRowsOn() && r.Done() { // fixed rows step by StepRows, never launched ahead
			// A step launched ahead (engine.GPUPipe), collected by another
			// call, ended this reply: the caller finishes it, and settles its
			// row, before the batch steps again. A step over the replies
			// left would take the row out of the stacks behind the engine,
			// and the finish would then read freed stacks (r93b).
			return
		}
	}
	if e.slotPending != nil {
		rs = e.readyReplies(rs)
		if len(rs) == 0 {
			return
		}
		if asyncPromptGap > 0 && slices.Contains(e.slotPending, true) {
			if wait := asyncPromptGap - time.Since(e.lastStep); wait > 0 {
				time.Sleep(wait)
			}
		}
		e.lastStep = time.Now()
	}
	e.stepReplies = rs
	gens := make([]*qwen.Gen, 0, len(rs))
	set := make([]int, 0, len(rs))
	for _, r := range rs {
		c := r.(*chatGen)
		gens = append(gens, c.g)
		set = append(set, c.slot)
	}
	if !slices.Equal(set, e.slotStep) || e.fixedRowsOn() {
		e.drainSteps() // another set of rows: the step in flight is taken in first
	}
	if t := time.Now(); qwen.MarksToHost(e.bk, e.readySlots(), false) > 0 {
		e.slotStats.add("marks to host", time.Since(t))
	}
	if e.fixedRowsOn() {
		t0 := time.Now()
		if !slices.Equal(set, e.slotStep) && e.slotStats != nil {
			e.slotStats.changes++
		}
		if e.ink2 != nil {
			// The replies that ended: their rows back, the others' in
			// place (a held row's caches are not written).
			for _, i := range e.slotStep {
				if !slices.Contains(set, i) {
					t := time.Now()
					qwen.Reclaim(e.bk, e.slots, i)
					e.slotStats.add("take back", time.Since(t))
				}
			}
		}
		e.slotStep = set
		if qwen.PoolsShort(e.slots) {
			e.growPools()
			e.slotStats.add("grow", time.Since(t0))
		}
		if engine.RowPrefix > 0 && e.q35 != nil {
			e.packSlots(rs)
			for i, r := range rs {
				set[i] = r.(*chatGen).slot
			}
			e.slotStep = set
		}
		byslot := make([]*qwen.Gen, len(e.slots))
		for i, g := range gens {
			byslot[set[i]] = g
		}
		t := time.Now()
		qwen.StepRows(e.bk, e.slotDecoder.(qwen.RowStepper), e.slots, byslot)
		e.slotStats.step(e.slotDecoder.Ran(), len(gens), time.Since(t))
		e.slotStats.flush()
		return
	}
	if !slices.Equal(set, e.slotStep) {
		// Another set of rows than last step: a row that left still holds
		// its part of the old stack.
		t := time.Now()
		if e.moveRowsOn() {
			e.settleStep(-1) // the next step builds its stacks from the old ones
		} else {
			e.settleSlots()
		}
		e.slotStats.add("settle", time.Since(t))
		if e.slotStats != nil {
			e.slotStats.changes++
		}
		e.slotStep = set
	}
	t := time.Now()
	qwen.StepBatch(e.bk, e.slotDecoder, gens)
	qwen.LogPipe(fmt.Sprintf("engine: %d rows, slots %v, the step %s", len(gens), set, e.slotDecoder.Ran()))
	e.slotStats.step(e.slotDecoder.Ran(), len(gens), time.Since(t))
	e.slotStats.flush()
}

// packSlots moves the last replies into the free slots before them
// (engine.RowPrefix on fixed rows): the replies are then the first slots,
// the ones a step computes. A free slot's conversation moves to the slot
// the reply left, its rows with it. rs are the replies being decoded.
func (e *Engine) packSlots(rs []Reply) {
	sw, ok := e.slotDecoder.(interface{ SwapRows(i, j int) })
	if !ok {
		return
	}
	for {
		free, last := -1, -1
		for i, busy := range e.slotBusy {
			if busy {
				last = i
			} else if free < 0 {
				free = i
			}
		}
		if free < 0 || last < free {
			return
		}
		if !slices.ContainsFunc(rs, func(r Reply) bool { return r.(*chatGen).slot == last }) {
			return // a reply not in this step holds the slot: its slot is not ours to change
		}
		t := time.Now()
		swapped, joined := qwen.SwapRows(e.bk, e.slots, free, last)
		if !swapped {
			return
		}
		e.slotBusy[free], e.slotBusy[last] = true, false
		e.slotTokens[free], e.slotTokens[last] = e.slotTokens[last], 0
		e.slotUsed[free], e.slotUsed[last] = e.slotUsed[last], e.slotUsed[free]
		for _, r := range rs {
			if c := r.(*chatGen); c.slot == last {
				c.slot = free
			}
		}
		sw.SwapRows(free, last)
		if !joined {
			e.restackSlots(fmt.Sprintf("the conversation moved from slot %d could not join slot %d", free, last))
			e.slotStats.add("pack failed", time.Since(t))
			return
		}
		e.slotPacks++
		e.slotStats.add("pack", time.Since(t))
	}
}

// ResetSessions drops every session's conversation and the batch's
// recorded step, after an engine call failed partway (out of device
// memory): a session's caches may hold a prefill or a step that never
// ended. Each session reads its next prompt from the first token.
func (e *Engine) ResetSessions() {
	mlxComputeMu.Lock()
	defer mlxComputeMu.Unlock()
	e.drainSteps()
	if a, ok := e.bk.(interface{ AbortStep() }); ok {
		a.AbortStep()
	}
	if e.slotDecoder != nil {
		e.slotDecoder.Drop()
	}
	for _, s := range append([]*qwen.Session{e.session, e.utilSession}, e.slots...) {
		if s != nil {
			s.Reset(e.bk)
		}
	}
	for i := range e.slotBusy {
		e.slotBusy[i] = false
		e.slotTokens[i] = 0
	}
	e.slotStep = nil
	if sw, ok := e.bk.(engine.Sweeper); ok {
		sw.Sweep()
	}
}

// FinishChat ends a reply, done or not, frees its slot and returns its text.
func (e *Engine) FinishChat(r Reply) string {
	c := r.(*chatGen)
	text, _ := e.reply(e.finishSlot(c), c.opened)
	return text
}

// finishSlot is FinishChat's part on the engine: the reply's tokens.
func (e *Engine) finishSlot(c *chatGen) []int32 {
	mlxComputeMu.Lock()
	defer mlxComputeMu.Unlock()
	e.drainSteps()
	if c.pend != nil {
		// Finished before its prompt was read (a request cancelled): the
		// prompt is read to its end first, so the slot is the engine's again.
		<-c.pend.done
		e.joinPending(c)
	}
	if e.moveRowsOn() {
		t := time.Now()
		qwen.LogPipe(fmt.Sprintf("engine: finish slot %d", c.slot))
		e.settleStep(c.slot) // the batch loses this row; the others stay stacked
		e.slotStats.add("settle", time.Since(t))
	} else if !e.fixedRowsOn() {
		t := time.Now()
		e.settleSlots() // the batch loses a row
		e.slotStats.add("settle", time.Since(t))
	}
	e.slotBusy[c.slot] = false
	e.slotTokens[c.slot] = 0
	if c.g == nil {
		return nil
	}
	return c.g.Finish()
}
