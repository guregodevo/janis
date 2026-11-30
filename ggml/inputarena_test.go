//go:build ggml

package ggml

import "testing"

// A RECORDED STEP'S INPUTS ARE WRITTEN FROM ONE BUFFER.
//
// With JANIS_GGML_INPUT_ARENA=1 the inputs of a recorded step (the token,
// the position, the cache's rows and columns, the masks) are moved into one
// buffer and written with one copy a run. The step and its next run give
// what the CPU backend computes, as without it.
func TestARecordedStepsInputsAreWrittenFromOneBuffer(t *testing.T) {
	wasArena, wasCPU, wasTest := inputArenaOn, replayOnCPU, replayTest
	inputArenaOn, replayOnCPU, replayTest = true, true, true
	defer func() { inputArenaOn, replayOnCPU, replayTest = wasArena, wasCPU, wasTest }()
	before := inputArenas
	for _, dims := range [][5]int{{4, 2, 8, 30, 64}, {16, 8, 128, 31, 330}} {
		recordedAttention(t, false, dims[0], dims[1], dims[2], dims[3], dims[4])
	}
	if inputArenas-before < 2 {
		t.Fatalf("%d of 2 recorded steps had their inputs in one buffer", inputArenas-before)
	}
}
