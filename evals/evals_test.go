package evals

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
)

func TestLastBoxed(t *testing.T) {
	for in, want := range map[string]string{
		`so \boxed{42}.`:                    "42",
		`\boxed{1} then \boxed{ -7 }`:       "-7",
		`\boxed{\frac{1}{2}}`:               `\frac{1}{2}`,
		`no box`:                            "",
		`\boxed{12`:                         "",
		`\boxed{\$1,234} is the profit`:     `\$1,234`,
		`<think>\boxed{3}</think>\boxed{4}`: "4",
	} {
		if got := LastBoxed(in); got != want {
			t.Errorf("LastBoxed(%q) = %q, want %q", in, got, want)
		}
	}
}

func TestSame(t *testing.T) {
	for _, c := range []struct {
		got, want string
		same      bool
	}{
		{`\$1,234`, "1234", true},
		{"−5", "-5", true},
		{"2.50", "2.5", true},
		{`\frac{1}{2}`, `\frac{1}{2}`, true},
		{"41", "42", false},
		{"", "0", false},
	} {
		if Same(c.got, c.want) != c.same {
			t.Errorf("Same(%q, %q) = %v", c.got, c.want, !c.same)
		}
	}
}

func TestReadProblems(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "p.jsonl")
	os.WriteFile(path, []byte(`{"question":"1+1?","answer":2}
`+"\n"+`{"question":"name?","answer":"x"}`), 0o644)
	ps, sum, err := ReadProblems(path)
	if err != nil {
		t.Fatal(err)
	}
	if len(ps) != 2 || ps[0].Answer != "2" || ps[1].Answer != "x" || len(sum) != 64 {
		t.Fatalf("got %+v %q", ps, sum)
	}
	os.WriteFile(path, []byte(`{"question":"no answer"}`), 0o644)
	if _, _, err := ReadProblems(path); err == nil || !strings.Contains(err.Error(), ":1:") {
		t.Fatalf("a problem with no answer: %v", err)
	}
}

// fakeServer answers problem "q<n>" with \boxed{n} when n is even and
// runs out of tokens on odd ones; it records each request's seed.
func fakeServer(t *testing.T, edits []string) (*httptest.Server, *sync.Map) {
	seeds := &sync.Map{}
	mux := http.NewServeMux()
	mux.HandleFunc("GET /v1/weights", func(w http.ResponseWriter, r *http.Request) {
		if edits == nil {
			http.NotFound(w, r)
			return
		}
		json.NewEncoder(w).Encode(map[string]any{"edits": edits})
	})
	mux.HandleFunc("POST /v1/chat/completions", func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			Messages []struct{ Content string }
			Seed     int
			Effort   string   `json:"reasoning_effort"`
			Penalty  *float64 `json:"repetition_penalty"`
		}
		json.NewDecoder(r.Body).Decode(&req)
		q := req.Messages[0].Content
		seeds.Store(q, req.Seed)
		if req.Penalty != nil {
			seeds.Store("penalty", *req.Penalty)
		}
		var n int
		fmt.Sscanf(q, "q%d", &n)
		msg, finish := map[string]any{"content": fmt.Sprintf(`\boxed{%d}`, n), "reasoning_content": "thinking..."}, "stop"
		if n%2 == 1 {
			msg, finish = map[string]any{"content": "", "reasoning_content": "thinking and thinking"}, "length"
		}
		json.NewEncoder(w).Encode(map[string]any{
			"choices": []map[string]any{{"message": msg, "finish_reason": finish}},
			"usage":   map[string]any{"completion_tokens": 100 + n},
		})
	})
	srv := httptest.NewServer(mux)
	t.Cleanup(srv.Close)
	return srv, seeds
}

func TestRunScoresEachProblemOnItsSeed(t *testing.T) {
	srv, seeds := fakeServer(t, []string{"a.dt_bias"})
	var ps []Problem
	for i := 0; i < 6; i++ {
		ps = append(ps, Problem{Question: fmt.Sprintf("q%d", i), Answer: fmt.Sprint(i)})
	}
	s, err := Run(context.Background(), Config{URL: srv.URL, Seed: 5000, MaxTokens: 64, Parallel: 3}, ps, "set")
	if err != nil {
		t.Fatal(err)
	}
	if s.N != 6 || s.Correct != 3 || s.AtCap != 3 || s.MeanTokens != 102.5 || s.Problems != "set" {
		t.Fatalf("score %+v", s)
	}
	if len(s.Edits) != 1 || s.Edits[0] != "a.dt_bias" {
		t.Fatalf("edits %v", s.Edits)
	}
	for i, r := range s.Results {
		if r.Problem != i || r.Seed != 5000+i {
			t.Fatalf("result %d: %+v", i, r)
		}
		if got, _ := seeds.Load(fmt.Sprintf("q%d", i)); got != 5000+i {
			t.Fatalf("problem %d sent seed %v", i, got)
		}
		// The answer's tail when there is an answer, the thinking's when
		// the reply ran out of tokens before one.
		want := fmt.Sprintf(`\boxed{%d}`, i)
		if i%2 == 1 {
			want = "thinking and thinking"
		}
		if r.Tail != want {
			t.Fatalf("problem %d tail %q, want %q", i, r.Tail, want)
		}
	}
	if s.Summary() != "correct 3/6  at cap 3/6  mean tokens 102" {
		t.Fatalf("summary %q", s.Summary())
	}
}

func TestRunSendsThePenaltyOnlyWhenAsked(t *testing.T) {
	srv, seen := fakeServer(t, nil)
	ps := []Problem{{Question: "q0", Answer: "0"}}
	if _, err := Run(context.Background(), Config{URL: srv.URL}, ps, "set"); err != nil {
		t.Fatal(err)
	}
	if _, ok := seen.Load("penalty"); ok {
		t.Fatal("a penalty was sent without being asked")
	}
	s, err := Run(context.Background(), Config{URL: srv.URL, RepetitionPenalty: 1.1}, ps, "set")
	if err != nil {
		t.Fatal(err)
	}
	if p, _ := seen.Load("penalty"); p != 1.1 || s.RepetitionPenalty != 1.1 {
		t.Fatalf("sent %v, score %v", p, s.RepetitionPenalty)
	}
}

func TestRunWithoutEditSaysNoEdits(t *testing.T) {
	srv, _ := fakeServer(t, nil)
	s, err := Run(context.Background(), Config{URL: srv.URL}, []Problem{{Question: "q0", Answer: "0"}}, "set")
	if err != nil {
		t.Fatal(err)
	}
	if s.Edits == nil || len(s.Edits) != 0 {
		t.Fatalf("edits %v", s.Edits)
	}
}

func TestRunStopsOnAFailedRequest(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodGet {
			http.NotFound(w, r)
			return
		}
		http.Error(w, "model gone", http.StatusInternalServerError)
	}))
	defer srv.Close()
	_, err := Run(context.Background(), Config{URL: srv.URL, Parallel: 2}, []Problem{{"q0", "0"}, {"q1", "1"}, {"q2", "2"}}, "set")
	if err == nil || !strings.Contains(err.Error(), "model gone") {
		t.Fatalf("err %v", err)
	}
}

// failingOnce answers like fakeServer, except that q3 fails until it is
// allowed; asked counts the chat requests.
func failingOnce(t *testing.T) (srv *httptest.Server, allow func(), asked *atomic.Int32) {
	var ok atomic.Bool
	asked = &atomic.Int32{}
	srv = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodGet {
			http.NotFound(w, r)
			return
		}
		asked.Add(1)
		var req struct{ Messages []struct{ Content string } }
		json.NewDecoder(r.Body).Decode(&req)
		q := req.Messages[0].Content
		if q == "q3" && !ok.Load() {
			http.Error(w, "no room on the device", http.StatusInternalServerError)
			return
		}
		json.NewEncoder(w).Encode(map[string]any{
			"choices": []map[string]any{{"message": map[string]any{"content": `\boxed{` + q[1:] + `}`}, "finish_reason": "stop"}},
			"usage":   map[string]any{"completion_tokens": 10},
		})
	}))
	t.Cleanup(srv.Close)
	return srv, func() { ok.Store(true) }, asked
}

func TestRunStartsAgainFromThePartialFile(t *testing.T) {
	srv, allow, asked := failingOnce(t)
	var ps []Problem
	for i := 0; i < 6; i++ {
		ps = append(ps, Problem{Question: fmt.Sprintf("q%d", i), Answer: fmt.Sprint(i)})
	}
	c := Config{URL: srv.URL, Seed: 5000, MaxTokens: 64, Parallel: 1, Partial: filepath.Join(t.TempDir(), "score.json.partial")}
	if _, err := Run(context.Background(), c, ps, "set"); err == nil || !strings.Contains(err.Error(), "problem 3") {
		t.Fatalf("err %v", err)
	}
	if asked.Load() != 4 {
		t.Fatalf("the first run asked %d, want 4 (q0 to q3)", asked.Load())
	}
	allow()
	asked.Store(0)
	s, err := Run(context.Background(), c, ps, "set")
	if err != nil {
		t.Fatal(err)
	}
	if asked.Load() != 3 {
		t.Fatalf("the second run asked %d, want 3 (q3 to q5)", asked.Load())
	}
	if s.N != 6 || s.Correct != 6 {
		t.Fatalf("score %+v", s)
	}
	for i, r := range s.Results {
		if r.Problem != i || r.Seed != 5000+i || !r.Correct {
			t.Fatalf("result %d: %+v", i, r)
		}
	}
}

func TestRunDoesNotReadAnotherRunsPartialFile(t *testing.T) {
	srv, allow, asked := failingOnce(t)
	allow()
	ps := []Problem{{"q0", "0"}, {"q1", "1"}}
	c := Config{URL: srv.URL, Seed: 5000, MaxTokens: 64, Partial: filepath.Join(t.TempDir(), "score.json.partial")}
	if _, err := Run(context.Background(), c, ps, "set"); err != nil {
		t.Fatal(err)
	}
	for _, other := range []Config{
		{URL: c.URL, Seed: 6000, MaxTokens: 64, Partial: c.Partial},
		{URL: c.URL, Seed: 6000, MaxTokens: 128, Partial: c.Partial},
	} {
		asked.Store(0)
		if _, err := Run(context.Background(), other, ps, "set"); err != nil {
			t.Fatal(err)
		}
		if asked.Load() != 2 {
			t.Fatalf("seed %d cap %d asked %d, want 2", other.Seed, other.MaxTokens, asked.Load())
		}
	}
	asked.Store(0)
	if _, err := Run(context.Background(), Config{URL: c.URL, Seed: 6000, MaxTokens: 128, Partial: c.Partial}, ps, "other set"); err != nil {
		t.Fatal(err)
	}
	if asked.Load() != 2 {
		t.Fatalf("another problems file asked %d, want 2", asked.Load())
	}
}

func score(correct ...bool) Score {
	s := Score{Problems: "set", Seed: 1, MaxTokens: 10}
	for i, c := range correct {
		s.Results = append(s.Results, Result{Problem: i, Seed: 1 + i, Correct: c})
	}
	return s
}

func TestCompare(t *testing.T) {
	base := score(false, false, true, true, false)
	edited := score(true, true, true, false, false)
	p, err := Compare(base, edited)
	if err != nil {
		t.Fatal(err)
	}
	if p.N != 5 || p.Base != 2 || p.Edited != 3 || p.Gained != 2 || p.Lost != 1 {
		t.Fatalf("%+v", p)
	}
	// 3 changed, 2 or more gains by luck: (3 + 1) / 8.
	if math.Abs(p.P-0.5) > 1e-12 {
		t.Fatalf("p %v", p.P)
	}
	if p.Pass(0.05) {
		t.Fatal("2 gained 1 lost passed")
	}
}

func TestSignTest(t *testing.T) {
	for _, c := range []struct {
		g, k int
		p    float64
	}{
		{0, 0, 1},
		{5, 5, 1.0 / 32},
		{0, 5, 1},
		{9, 10, 11.0 / 1024},
	} {
		if got := signTest(c.g, c.k); math.Abs(got-c.p) > 1e-12 {
			t.Errorf("signTest(%d, %d) = %v, want %v", c.g, c.k, got, c.p)
		}
	}
	p := Paired{Gained: 9, Lost: 1, P: signTest(9, 10)}
	if !p.Pass(0.05) {
		t.Fatal("9 gained 1 lost at p 0.011 failed")
	}
}

func TestCompareRefusesUnpairedScores(t *testing.T) {
	base := score(true, false)
	for name, change := range map[string]func(*Score){
		"problems": func(s *Score) { s.Problems = "other" },
		"seeds":    func(s *Score) { s.Seed = 2 },
		"caps":     func(s *Score) { s.MaxTokens = 20 },
		"models":   func(s *Score) { s.Model = "m" },
		"results":  func(s *Score) { s.Results = s.Results[:1] },
	} {
		e := score(true, false)
		change(&e)
		if _, err := Compare(base, e); err == nil || !strings.Contains(err.Error(), name) {
			t.Errorf("%s: %v", name, err)
		}
	}
}

func TestFailures(t *testing.T) {
	s := Score{}
	for i := 0; i < 12; i++ {
		r := Result{Problem: i, Want: "7", Tokens: 100, Tail: fmt.Sprintf("tail of %d", i)}
		switch {
		case i < 2:
			r.Correct, r.Got = true, "7"
		case i < 10:
			r.AtCap, r.Tokens = true, 2048
		default:
			r.Got = "8"
		}
		s.Results = append(s.Results, r)
	}
	got := Failures(s, 4, 4)
	for _, want := range []string{
		"wrong 10/12: at cap 8, finished wrong 2\n",
		"## at cap, 4 of 8\n",
		// 8 capped, 4 shown: every other one from the first.
		"problem 2  want 7  got \"\"  tokens 2048\nof 2\n",
		"problem 4 ", "problem 6 ", "problem 8 ",
		"## finished wrong, 2 of 2\n",
		"problem 10  want 7  got \"8\"  tokens 100\nf 10\n",
		"problem 11 ",
	} {
		if !strings.Contains(got, want) {
			t.Errorf("no %q in\n%s", want, got)
		}
	}
	for _, not := range []string{"problem 0 ", "problem 3 ", "problem 9 "} {
		if strings.Contains(got, not) {
			t.Errorf("%q shown in\n%s", not, got)
		}
	}
}

func TestCurve(t *testing.T) {
	s := Score{MaxTokens: 16384, Results: []Result{
		{Tokens: 700, Correct: true},
		{Tokens: 900},
		{Tokens: 2048, Correct: true},
		{Tokens: 5000, Correct: true},
		{Tokens: 12000, Correct: true},
		{Tokens: 16384, AtCap: true},
		// A reply that ends on the cap's last token finished.
		{Tokens: 16384, Correct: true},
		{Tokens: 16383, AtCap: true},
	}}
	want := "| budget | finished | correct | finished since the row above, right |\n|---|---|---|---|\n" +
		"| 2048 | 3/8 (37.5%) | 2/8 (25.0%) | 2/3 |\n" +
		"| 4096 | 3/8 (37.5%) | 2/8 (25.0%) | 0/0 |\n" +
		"| 8192 | 4/8 (50.0%) | 3/8 (37.5%) | 1/1 |\n" +
		"| 16384 | 6/8 (75.0%) | 5/8 (62.5%) | 2/2 |\n"
	if got := Curve(s, nil); got != want {
		t.Fatalf("got\n%s\nwant\n%s", got, want)
	}
	if got := Curve(s, []int{1000}); !strings.HasSuffix(got, "| 1000 | 2/8 (25.0%) | 1/8 (12.5%) | 1/2 |\n") {
		t.Fatalf("got\n%s", got)
	}
	if got := Curve(Score{MaxTokens: 8}, nil); !strings.Contains(got, "| 8 | 0/0 (0.0%) | 0/0 (0.0%) | 0/0 |") {
		t.Fatalf("an empty score: %s", got)
	}
}
