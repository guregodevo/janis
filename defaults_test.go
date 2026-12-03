package llm

import (
	"reflect"
	"testing"
)

// THE FAST PATHS ARE ON BY DEFAULT ONLY WHERE THEY WERE MEASURED BETTER
// (docs/flags.md): the Qwen3.5 family on CUDA; rows kept stacked from 2
// streams and their marks in host memory with them, the prefill of up to 6 waiting
// requests from 6. Inkling 2 on CUDA: the flat conv, short dots and Q8_0
// experts; its rows pooled and fixed, their marks in host memory and the
// rows sampled in parallel from 2 streams. Nothing on Metal, on the CPU, or
// for another family.
func TestTheFastPathsAreOnByDefaultOnlyWhereTheyWereMeasuredBetter(t *testing.T) {
	base := map[string]string{
		"JANIS_PARALLEL_SAMPLE": "1", "JANIS_GGML_GQA_ROWS": "1", "JANIS_FUSE_PROJ": "1", "JANIS_GGML_GDN_INPLACE": "1",
		"JANIS_GGML_FEWER_COPIES": "1", "JANIS_GGML_CONV_UPDATE": "1", "JANIS_GGML_GDN_FUSE": "1", "JANIS_GGML_GDN_PROMPT": "1", "JANIS_GGML_FLASH_PROMPT": "1", "JANIS_GGML_GDN_MMA": "1", "JANIS_PASS_MARK": "1", "JANIS_GGML_EMBED_ROWS": "1", "JANIS_GGML_GDN_TILES": "6", "JANIS_GGML_TOPK": "84",
	}
	with := func(extra map[string]string) map[string]string {
		m := map[string]string{}
		for k, v := range base {
			m[k] = v
		}
		for k, v := range extra {
			m[k] = v
		}
		return m
	}
	for _, c := range []struct {
		cuda     bool
		model    string
		parallel int
		want     map[string]string
	}{
		{true, "qwen3_5", 1, with(nil)},
		{true, "qwen3_5", 2, with(map[string]string{"JANIS_MOVE_ROWS": "1", "JANIS_HOST_MARKS": "1"})},
		{true, "qwen3_5", 12, with(map[string]string{"JANIS_PREFILL_ALL": "6", "JANIS_MOVE_ROWS": "1", "JANIS_HOST_MARKS": "1"})},
		{true, "qwen3_5", 20, with(map[string]string{"JANIS_PREFILL_ALL": "6", "JANIS_MOVE_ROWS": "1", "JANIS_HOST_MARKS": "1"})},
		{false, "qwen3_5", 20, map[string]string{}},
		{true, "inkling2_loop", 1, map[string]string{"JANIS_GGML_FLATCONV": "1", "JANIS_GGML_SHORTDOTS": "1", "JANIS_GGML_MXFP8": "q8_0"}},
		{true, "inkling2_loop", 40, map[string]string{"JANIS_GGML_FLATCONV": "1", "JANIS_GGML_SHORTDOTS": "1", "JANIS_GGML_MXFP8": "q8_0",
			"JANIS_INKLING_ROWS": "1", "JANIS_FIXED_ROWS": "1", "JANIS_INKLING_HOST_MARKS": "1", "JANIS_PARALLEL_SAMPLE": "1"}},
		{false, "inkling2_loop", 40, map[string]string{}},
		{true, "qwen3", 20, map[string]string{}},
	} {
		if got := defaultFastPaths(c.cuda, c.model, c.parallel); !reflect.DeepEqual(got, c.want) {
			t.Errorf("cuda %v, %s, %d streams: %v; want %v", c.cuda, c.model, c.parallel, got, c.want)
		}
	}
}

// AN ENV VAR SET DECIDES ITS FAST PATH: JANIS_GGML_TOPK=0 and
// JANIS_PREFILL_ALL=2 set, their defaults are not applied; the others are.
func TestAnEnvVarSetDecidesItsFastPath(t *testing.T) {
	env := map[string]string{"JANIS_GGML_TOPK": "0", "JANIS_PREFILL_ALL": "2"}
	lookup := func(k string) (string, bool) { v, ok := env[k]; return v, ok }
	got := unsetFastPaths(defaultFastPaths(true, "qwen3_5", 20), lookup)
	for k := range env {
		if _, ok := got[k]; ok {
			t.Errorf("%s is set, its default was applied", k)
		}
	}
	if got["JANIS_MOVE_ROWS"] != "1" || got["JANIS_GGML_CONV_UPDATE"] != "1" {
		t.Errorf("the defaults of unset vars: %v", got)
	}
}
