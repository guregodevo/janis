package llm

import (
	"path/filepath"
	"reflect"
	"testing"

	"github.com/guregodevo/janis/hostfit"
	"github.com/guregodevo/janis/qwen"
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
	deltaNet, inkling, dense := arch{deltaNet: true}, arch{relAttn: true}, arch{}
	for _, c := range []struct {
		cuda     bool
		model    arch
		parallel int
		want     map[string]string
	}{
		{true, deltaNet, 1, with(nil)},
		{true, deltaNet, 2, with(map[string]string{"JANIS_MOVE_ROWS": "1", "JANIS_HOST_MARKS": "1"})},
		{true, deltaNet, 12, with(map[string]string{"JANIS_PREFILL_ALL": "6", "JANIS_MOVE_ROWS": "1", "JANIS_HOST_MARKS": "1"})},
		{true, deltaNet, 20, with(map[string]string{"JANIS_PREFILL_ALL": "6", "JANIS_MOVE_ROWS": "1", "JANIS_HOST_MARKS": "1"})},
		{false, deltaNet, 20, map[string]string{}},
		{true, inkling, 1, map[string]string{"JANIS_GGML_FLATCONV": "1", "JANIS_GGML_SHORTDOTS": "1", "JANIS_GGML_MXFP8": "q8_0"}},
		{true, inkling, 40, map[string]string{"JANIS_GGML_FLATCONV": "1", "JANIS_GGML_SHORTDOTS": "1", "JANIS_GGML_MXFP8": "q8_0",
			"JANIS_INKLING_ROWS": "1", "JANIS_FIXED_ROWS": "1", "JANIS_INKLING_HOST_MARKS": "1", "JANIS_PARALLEL_SAMPLE": "1"}},
		{false, inkling, 40, map[string]string{}},
		{true, dense, 20, map[string]string{}},
	} {
		if got := defaultFastPaths(c.cuda, c.model, c.parallel); !reflect.DeepEqual(got, c.want) {
			t.Errorf("cuda %v, %+v, %d streams: %v; want %v", c.cuda, c.model, c.parallel, got, c.want)
		}
	}
}

// AN ENV VAR SET DECIDES ITS FAST PATH: JANIS_GGML_TOPK=0 and
// JANIS_PREFILL_ALL=2 set, their defaults are not applied; the others are.
func TestAnEnvVarSetDecidesItsFastPath(t *testing.T) {
	env := map[string]string{"JANIS_GGML_TOPK": "0", "JANIS_PREFILL_ALL": "2"}
	lookup := func(k string) (string, bool) { v, ok := env[k]; return v, ok }
	got := unsetFastPaths(defaultFastPaths(true, arch{deltaNet: true}, 20), lookup)
	for k := range env {
		if _, ok := got[k]; ok {
			t.Errorf("%s is set, its default was applied", k)
		}
	}
	if got["JANIS_MOVE_ROWS"] != "1" || got["JANIS_GGML_CONV_UPDATE"] != "1" {
		t.Errorf("the defaults of unset vars: %v", got)
	}
}

// THE DEFAULTS FOLLOW THE ARCHITECTURE A MODEL'S CONFIG DESCRIBES, NOT ITS
// NAME: every Qwen3.5 config in the cache has delta net layers, whatever its
// size; a config with no linear attention has none.
func TestTheArchitectureIsReadFromTheConfig(t *testing.T) {
	if a := archOf(qwen.Config{ModelType: "qwen3", Layers: 36}, false); a != (arch{}) {
		t.Errorf("a dense model: %+v", a)
	}
	if a := archOf(qwen.Config{ModelType: "inkling2_loop"}, true); a != (arch{relAttn: true}) {
		t.Errorf("Inkling 2: %+v", a)
	}
	dirs, _ := filepath.Glob(filepath.Join(hostfit.CacheDir(), "models--*--Qwen3.5-*", "snapshots", "*"))
	for _, dir := range dirs {
		cfg, err := qwen.LoadConfig(dir)
		if err != nil {
			continue
		}
		if a := archOf(cfg, false); !a.deltaNet || a.relAttn {
			t.Errorf("%s: %+v, want the delta net architecture", dir, a)
		}
		t.Logf("%s: %+v", filepath.Base(filepath.Dir(filepath.Dir(dir))), archOf(cfg, false))
	}
}

// THE STREAMS FOLLOW THE MEMORY LEFT BESIDE THE WEIGHTS: on an RTX 5090
// (32,607 MiB) the 27B decodes the 20 it was measured at and Inkling 2 Mini
// its 40; a 48 GB card more, a 24 GB card fewer, the CPU and a dense model
// one.
func TestTheStreamsFollowTheMemoryLeftBesideTheWeights(t *testing.T) {
	const mib = 1 << 20
	rtx5090, a6000, rtx4090 := int64(32607*mib), int64(49140*mib), int64(24564*mib)
	deltaNet, inkling := arch{deltaNet: true}, arch{relAttn: true}
	for _, c := range []struct {
		name    string
		a       arch
		device  int64
		weights int64
		want    int
	}{
		{"the 27B, RTX 5090", deltaNet, rtx5090, 16.05e9, 20},
		{"Inkling 2 Mini, RTX 5090", inkling, rtx5090, 17.31e9, 40},
		{"the 27B, 48 GB", deltaNet, a6000, 16.05e9, 39},
		{"the 27B, 24 GB", deltaNet, rtx4090, 16.05e9, 10},
		{"the 27B, the CPU", deltaNet, -1, 16.05e9, 1},
		{"a dense model, RTX 5090", arch{}, rtx5090, 8e9, 1},
		{"weights past the device", deltaNet, rtx4090, 30e9, 1},
	} {
		if got := defaultStreams(c.a, c.device, c.weights); got != c.want {
			t.Errorf("%s: %d streams, want %d", c.name, got, c.want)
		}
	}
}
