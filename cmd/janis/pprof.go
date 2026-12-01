package main

import (
	"fmt"
	"net/http"
	_ "net/http/pprof"
	"os"
)

// JANIS_PPROF=ADDR (as 127.0.0.1:6060) serves Go's profiles on ADDR, for
// measuring where a serving process's host time goes:
//
//	go tool pprof -top -seconds 5 http://127.0.0.1:6060/debug/pprof/profile
func init() {
	addr := os.Getenv("JANIS_PPROF")
	if addr == "" {
		return
	}
	go func() {
		if err := http.ListenAndServe(addr, nil); err != nil {
			fmt.Fprintf(os.Stderr, "JANIS_PPROF: %v\n", err)
		}
	}()
}
