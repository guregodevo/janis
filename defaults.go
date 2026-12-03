package llm

import (
	"fmt"
	"os"
	"sort"
	"strconv"
	"strings"

	"github.com/guregodevo/janis/engine"
	"github.com/guregodevo/janis/inkling2"
	"github.com/guregodevo/janis/qwen"
	"github.com/guregodevo/janis/qwen35"
)

// ggmlFastPath sets a switch the ggml package reads (ggml.SetFastPath); nil
// in a build without ggml.
var ggmlFastPath func(name string, on bool, n int)

// defaultFastPaths is the value each measured fast path takes when its env
// var is not set, for a model of modelType on a backend (cuda: ggml on an
// NVIDIA GPU) decoding up to parallel replies together (docs/flags.md). Each
// is on only where a GPU run measured it better: the Qwen3.5 family on CUDA
// (Qwen3.8-27B 4-bit on RTX 5090 hosts, 2026-11-29 to 2026-12-02). Rows kept
// stacked across joins, which the conv update needs, did 1.0 to 3.6% more
// at 2, 6 and 12 streams (r58): on whenever replies decode together. Prompt
// marks in host memory are what let 16 and more short conversations fit on
// a 32 GB card, and four of ~19k tokens (up to four marks a conversation,
// 150 MiB each on the 27B, #141); they add 25-30 ms to a prompt and take
// no tok/s (r58): on whenever replies decode together. Elsewhere (Metal, the
// CPU, other families) nothing was measured and nothing changes.
func defaultFastPaths(cuda bool, modelType string, parallel int) map[string]string {
	d := map[string]string{}
	if cuda && modelType == "inkling2_loop" {
		// Inkling 2 Mini, 40 streams on an RTX 5090 (r78): README's set
		// 475.4 / 473.2 tok/s in a burst; no flag 56.6 and out of memory.
		// Without the flat conv 419.1, without short dots 424.3, without
		// parallel sampling 344.8; without Q8_0 experts, fixed rows with
		// their marks in host memory or pooled rows, out of memory or errors.
		d["JANIS_GGML_FLATCONV"], d["JANIS_GGML_SHORTDOTS"], d["JANIS_GGML_MXFP8"] = "1", "1", "q8_0"
		if parallel >= 2 {
			for _, k := range []string{"JANIS_INKLING_ROWS", "JANIS_FIXED_ROWS", "JANIS_INKLING_HOST_MARKS", "JANIS_PARALLEL_SAMPLE"} {
				d[k] = "1"
			}
		}
		return d
	}
	if !cuda || modelType != "qwen3_5" {
		return d
	}
	for _, k := range []string{"JANIS_PARALLEL_SAMPLE", "JANIS_GGML_GQA_ROWS", "JANIS_FUSE_PROJ", "JANIS_GGML_GDN_INPLACE",
		"JANIS_GGML_FEWER_COPIES", "JANIS_GGML_CONV_UPDATE", "JANIS_GGML_GDN_FUSE", "JANIS_GGML_GDN_PROMPT", "JANIS_GGML_FLASH_PROMPT", "JANIS_GGML_GDN_MMA", "JANIS_PASS_MARK", "JANIS_GGML_EMBED_ROWS"} {
		d[k] = "1"
	}
	d["JANIS_GGML_GDN_TILES"] = "6"
	d["JANIS_GGML_TOPK"] = "84"
	if parallel >= 6 {
		d["JANIS_PREFILL_ALL"] = "6"
	}
	if parallel >= 2 {
		d["JANIS_MOVE_ROWS"] = "1"
		d["JANIS_HOST_MARKS"] = "1"
	}
	return d
}

// defaultPrefillAll is JANIS_PREFILL_ALL's default as resolved (Open): 0
// leaves it to the server's own (one a round).
var defaultPrefillAll int

// DefaultPrefillAll is how many waiting requests a server begins in one
// round when JANIS_PREFILL_ALL is not set, as janis resolved it for the
// model it opened: 0 for the server's own default.
func DefaultPrefillAll() int { return defaultPrefillAll }

// unsetFastPaths is the defaults d whose env var lookup does not find set:
// an env var set, to 0 among others, decides its fast path.
func unsetFastPaths(d map[string]string, lookup func(string) (string, bool)) map[string]string {
	out := map[string]string{}
	for k, v := range d {
		if _, set := lookup(k); !set {
			out[k] = v
		}
	}
	return out
}

// resolveFastPaths turns on, before the model loads, the fast paths
// measured better for this backend and model, each one whose env var is
// not set (an env var set, to 0 among others, decides it). It prints what
// it turned on.
func resolveFastPaths(b engine.Backend, modelType string) {
	cuda := false
	if c, ok := b.(interface{ IsCUDA() bool }); ok {
		cuda = c.IsCUDA()
	}
	var on []string
	for k, v := range unsetFastPaths(defaultFastPaths(cuda, modelType, parallel), os.LookupEnv) {
		n, _ := strconv.Atoi(v)
		switch k {
		case "JANIS_PARALLEL_SAMPLE":
			qwen.ParallelSample = true
		case "JANIS_FUSE_PROJ":
			qwen.FuseProjections = true
		case "JANIS_MOVE_ROWS":
			engine.MoveRows = true
		case "JANIS_HOST_MARKS":
			qwen35.SetHostMarks(true)
		case "JANIS_FIXED_ROWS":
			fixedRows = true
		case "JANIS_INKLING_HOST_MARKS":
			inkling2.SetHostMarks(true)
		case "JANIS_GGML_FLATCONV", "JANIS_GGML_SHORTDOTS", "JANIS_GGML_MXFP8", "JANIS_INKLING_ROWS":
			// Read where they act, at each call.
			os.Setenv(k, v)
		case "JANIS_PASS_MARK":
			qwen.SetPassMark(true)
		case "JANIS_PREFILL_ALL":
			defaultPrefillAll = n
		}
		if ggmlFastPath != nil {
			ggmlFastPath(k, true, n)
		}
		on = append(on, k+"="+v)
	}
	if len(on) > 0 {
		sort.Strings(on)
		fmt.Fprintf(os.Stderr, "janis: fast paths on by default for %s on %s, %d streams (docs/flags.md; set one to 0 to turn it off): %s\n",
			modelType, "CUDA", parallel, strings.Join(on, " "))
	}
}
