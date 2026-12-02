// park-wrapper keeps an inference engine alive between uses by parking it with
// NVIDIA cuda-checkpoint instead of stopping it.
//
// Used as a model's `cmd` in llama-swap (`proxy: http://127.0.0.1:${PORT}`):
//
//	park-wrapper serve --docker NAME --url http://127.0.0.1:ENGINE_PORT --listen 127.0.0.1:${PORT} -- START...
//
// The wrapper forwards --listen to the engine, and its /health answers 200 only once the
// engine is awake: an engine's own /health stays 200 while it is parked or parking, so
// llama-swap must not poll the engine directly. A lock file per engine makes a new serve
// wait until a previous one has finished parking.
// serve: if the engine (a Docker container, or a systemd --user unit) is not running,
// runs START COMMAND, which must start it detached (docker run -d, systemd-run --user)
// and return; if it is running but parked, resumes its CUDA processes. It waits for the
// health endpoint, follows the engine's logs to stdout and blocks. On SIGTERM/SIGINT
// (llama-swap unloading the model) it parks the engine: every CUDA process in it is
// suspended with `cuda-checkpoint --toggle`, which moves its GPU memory to host RAM and
// frees the card; the next serve resumes it in seconds instead of reloading.
//
// Parked engines cost host RAM (about the GPU memory they held). After each park,
// least recently used parked engines are removed until MemAvailable is above
// --ram-reserve-gb. State lives in --state-dir, one JSON file per engine.
//
// No `cmdStop` is needed: llama-swap's default SIGTERM triggers the park. Its graceful
// timeouts (healthCheckTimeout for swaps, unloadTimeout for explicit unloads, default 10 s)
// must exceed the park time (~14 s for 22 GiB). A SIGTERM that arrives while the engine is
// still starting or waking parks it as soon as it is up.
//
// Other subcommands: `park-wrapper status` lists engines and their state;
// `park-wrapper park|wake|remove --docker NAME` act by hand.
package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"log"
	"net/http"
	"net/http/httputil"
	"net/url"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync/atomic"
	"syscall"
	"time"
)

type engine struct {
	Docker string `json:"docker,omitempty"` // container name
	Unit   string `json:"unit,omitempty"`   // systemd --user unit name
}

func (e engine) name() string {
	if e.Docker != "" {
		return "docker-" + e.Docker
	}
	return "unit-" + e.Unit
}

type stateFile struct {
	Engine   engine    `json:"engine"`
	State    string    `json:"state"` // awake | parked
	Since    time.Time `json:"since"`
	LastUsed time.Time `json:"last_used"`
	Pids     []int     `json:"pids,omitempty"`
}

type common struct {
	eng               engine
	noPark            bool // stop the engine on unload instead of parking it
	forceRemoveOnFail bool
	stateDir          string
	ckptBin           string
	sudo              bool
	ramReserve        float64
}

func (c *common) flags(fs *flag.FlagSet) {
	fs.StringVar(&c.eng.Docker, "docker", "", "engine is this Docker container (name)")
	fs.StringVar(&c.eng.Unit, "unit", "", "engine is this systemd --user unit")
	def := filepath.Join(os.Getenv("HOME"), ".local/state/park-wrapper")
	fs.StringVar(&c.stateDir, "state-dir", def, "directory for per-engine state files")
	fs.StringVar(&c.ckptBin, "cuda-checkpoint", "/usr/local/bin/cuda-checkpoint", "cuda-checkpoint binary")
	fs.BoolVar(&c.sudo, "sudo", true, "run cuda-checkpoint through `sudo -n` (container processes belong to root)")
	fs.Float64Var(&c.ramReserve, "ram-reserve-gb", 48, "after parking, remove LRU parked engines until MemAvailable exceeds this")
	fs.BoolVar(&c.noPark, "no-park", false, "on unload, stop (remove) the engine instead of parking it (engines cuda-checkpoint cannot suspend)")
	fs.BoolVar(&c.forceRemoveOnFail, "remove-on-park-failure", true, "remove the engine when a park fails, even if the rollback looks clean")
}

func (c *common) check() {
	if (c.eng.Docker == "") == (c.eng.Unit == "") {
		log.Fatalf("exactly one of --docker or --unit is required")
	}
	if err := os.MkdirAll(c.stateDir, 0o755); err != nil {
		log.Fatalf("state dir: %v", err)
	}
}

func main() {
	log.SetFlags(log.LstdFlags | log.Lmicroseconds)
	log.SetPrefix("[park-wrapper] ")
	if len(os.Args) < 2 {
		fmt.Fprintf(os.Stderr, "usage: %s serve|park|wake|remove|status [flags] [-- start command]\n", os.Args[0])
		os.Exit(2)
	}
	switch os.Args[1] {
	case "serve":
		serveCmd(os.Args[2:])
	case "park", "wake", "remove":
		var c common
		fs := flag.NewFlagSet(os.Args[1], flag.ExitOnError)
		c.flags(fs)
		fs.Parse(os.Args[2:])
		c.check()
		unlock := c.lock()
		defer unlock()
		var err error
		switch os.Args[1] {
		case "park":
			err = c.park()
		case "remove":
			err = c.remove()
		default:
			err = c.wake(2 * time.Minute)
		}
		if err != nil {
			unlock()
			log.Fatal(err)
		}
	case "status":
		var c common
		fs := flag.NewFlagSet("status", flag.ExitOnError)
		c.flags(fs)
		fs.Parse(os.Args[2:])
		statusCmd(&c)
	default:
		log.Fatalf("unknown command %q", os.Args[1])
	}
}

func serveCmd(args []string) {
	var (
		c           common
		engineURL   string
		listen      string
		healthPath  string
		waitTimeout time.Duration
		logs        bool
	)
	fs := flag.NewFlagSet("serve", flag.ExitOnError)
	c.flags(fs)
	fs.StringVar(&engineURL, "url", "", "engine base URL, e.g. http://127.0.0.1:18800")
	fs.StringVar(&listen, "listen", "", "address to serve (llama-swap's ${PORT}); requests are forwarded to --url")
	fs.StringVar(&healthPath, "health-path", "/health", "health endpoint")
	fs.DurationVar(&waitTimeout, "wait-timeout", 15*time.Minute, "how long a cold start may take to become healthy")
	fs.BoolVar(&logs, "logs", true, "follow the engine's logs to stdout")
	fs.Parse(args)
	c.check()
	startArgs := fs.Args()
	if engineURL == "" || listen == "" {
		log.Fatalf("--url and --listen are required")
	}
	engineURL = strings.TrimRight(engineURL, "/")

	// Catch SIGTERM from the very start: an unload during a start or wake parks afterwards.
	sigs := make(chan os.Signal, 1)
	signal.Notify(sigs, syscall.SIGTERM, syscall.SIGINT)

	// Serve at once (503 on /health until awake), so llama-swap sees a live port.
	var ready atomic.Bool
	target, err := url.Parse(engineURL)
	if err != nil {
		log.Fatalf("--url: %v", err)
	}
	proxy := httputil.NewSingleHostReverseProxy(target)
	proxy.FlushInterval = -1 // stream SSE as it comes
	srv := &http.Server{Addr: listen, Handler: http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		// Nothing reaches the engine before it is awake (llama-swap polls other paths too,
		// and a parked or booting engine only resets the connection).
		if !ready.Load() {
			http.Error(w, "engine waking", http.StatusServiceUnavailable)
			return
		}
		proxy.ServeHTTP(w, r)
	})}
	go func() {
		if err := srv.ListenAndServe(); err != nil && err != http.ErrServerClosed {
			log.Fatalf("listen %s: %v", listen, err)
		}
	}()

	unlock := c.lock()
	defer unlock()

	t0 := time.Now()
	running, err := c.running()
	if err != nil {
		log.Fatalf("engine state: %v", err)
	}
	how := "already awake"
	if !running {
		if len(startArgs) == 0 {
			log.Fatalf("engine %s is not running and no start command was given after --", c.eng.name())
		}
		how = "cold start"
		log.Printf("%s not running: starting %q", c.eng.name(), strings.Join(startArgs, " "))
		cmd := exec.Command(startArgs[0], startArgs[1:]...)
		cmd.Stdout, cmd.Stderr = os.Stdout, os.Stderr
		if err := cmd.Run(); err != nil {
			log.Fatalf("start command failed: %v", err)
		}
	} else if st := c.readState(); st != nil && st.State == "parked" || c.anyCheckpointed() {
		how = "woken from park"
		if err := c.wake(2 * time.Minute); err != nil {
			log.Fatalf("wake failed: %v", err)
		}
	}
	if err := waitHealthy(engineURL+healthPath, waitTimeout, func() bool { r, _ := c.running(); return r }); err != nil {
		log.Fatalf("%s not healthy: %v", c.eng.name(), err)
	}
	c.writeState("awake", nil)
	ready.Store(true)
	log.Printf("%s ready (%s) in %.1f s", c.eng.name(), how, time.Since(t0).Seconds())

	ctx, stopLogs := context.WithCancel(context.Background())
	if logs {
		go c.followLogs(ctx)
	}

	// Exit (without parking) if the engine dies underneath us, so llama-swap sees it.
	tick := time.NewTicker(5 * time.Second)
	defer tick.Stop()
	for {
		select {
		case s := <-sigs:
			stopLogs()
			ready.Store(false)
			ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
			_ = srv.Shutdown(ctx) // let in-flight responses finish before suspending
			cancel()
			if c.noPark {
				log.Printf("%v: stopping %s (--no-park)", s, c.eng.name())
				if err := c.remove(); err != nil {
					log.Printf("remove failed: %v", err)
					os.Exit(1)
				}
				return
			}
			log.Printf("%v: parking %s", s, c.eng.name())
			if err := c.park(); err != nil {
				log.Printf("park failed: %v", err)
				os.Exit(1)
			}
			return
		case <-tick.C:
			if r, err := c.running(); err == nil && !r {
				stopLogs()
				c.removeState()
				log.Fatalf("%s stopped on its own", c.eng.name())
			}
		}
	}
}

// ---- engine processes -----------------------------------------------------

func run(name string, args ...string) (string, error) {
	out, err := exec.Command(name, args...).CombinedOutput()
	return strings.TrimSpace(string(out)), err
}

func (c *common) running() (bool, error) {
	if c.eng.Docker != "" {
		out, err := run("docker", "inspect", "-f", "{{.State.Running}}", c.eng.Docker)
		if err != nil {
			if strings.Contains(strings.ToLower(out), "no such") {
				return false, nil
			}
			return false, fmt.Errorf("docker inspect: %v: %s", err, out)
		}
		return out == "true", nil
	}
	out, _ := run("systemctl", "--user", "is-active", c.eng.Unit)
	return out == "active" || out == "reloading", nil
}

// pids lists every process of the engine (container or unit cgroup).
func (c *common) pids() ([]int, error) {
	var cg string
	if c.eng.Docker != "" {
		pid, err := run("docker", "inspect", "-f", "{{.State.Pid}}", c.eng.Docker)
		if err != nil {
			return nil, fmt.Errorf("docker inspect: %v: %s", err, pid)
		}
		b, err := os.ReadFile("/proc/" + pid + "/cgroup")
		if err != nil {
			return nil, err
		}
		cg = strings.TrimSpace(strings.TrimPrefix(string(b), "0::"))
	} else {
		out, err := run("systemctl", "--user", "show", "-p", "ControlGroup", "--value", c.eng.Unit)
		if err != nil {
			return nil, fmt.Errorf("systemctl show: %v: %s", err, out)
		}
		cg = out
	}
	var pids []int
	err := filepath.Walk("/sys/fs/cgroup"+cg, func(p string, info os.FileInfo, err error) error {
		if err != nil || info.IsDir() || info.Name() != "cgroup.procs" {
			return nil
		}
		b, _ := os.ReadFile(p)
		for _, f := range strings.Fields(string(b)) {
			if n, err := strconv.Atoi(f); err == nil {
				pids = append(pids, n)
			}
		}
		return nil
	})
	return pids, err
}

// ckpt runs cuda-checkpoint in its own process group, so that llama-swap force-killing the
// wrapper's group (past its unload timeout) cannot interrupt a suspend or resume halfway.
func (c *common) ckpt(args ...string) (string, error) {
	name, argv := c.ckptBin, args
	if c.sudo {
		name, argv = "sudo", append([]string{"-n", c.ckptBin}, args...)
	}
	cmd := exec.Command(name, argv...)
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	out, err := cmd.CombinedOutput()
	return strings.TrimSpace(string(out)), err
}

// cudaState returns running|locked|checkpointed|failed, or "" for a process without CUDA.
func (c *common) cudaState(pid int) string {
	out, err := c.ckpt("--get-state", "--pid", strconv.Itoa(pid))
	if err != nil {
		return ""
	}
	return out
}

func (c *common) cudaPids() (map[int]string, error) {
	pids, err := c.pids()
	if err != nil {
		return nil, err
	}
	m := map[int]string{}
	for _, p := range pids {
		if s := c.cudaState(p); s != "" {
			m[p] = s
		}
	}
	return m, nil
}

func (c *common) anyCheckpointed() bool {
	m, err := c.cudaPids()
	if err != nil {
		return false
	}
	for _, s := range m {
		if s == "checkpointed" {
			return true
		}
	}
	return false
}

// park suspends every CUDA process of the engine in two phases, as the cuda-checkpoint
// docs require for multi-process jobs: lock all (no new CUDA work), then checkpoint all
// (GPU memory to host RAM), one process at a time. If any step fails the engine is rolled
// back and, if that cannot be confirmed, removed: a half-parked engine still holds GPU
// memory that llama-swap will count as free once this wrapper exits.
func (c *common) park() error {
	t0 := time.Now()
	m, err := c.cudaPids()
	if err != nil {
		return err
	}
	if len(m) == 0 {
		return fmt.Errorf("%s has no CUDA processes", c.eng.name())
	}
	pids := sortedPids(m)
	var locked, done []int
	fail := func(step string, pid int, out string, err error) error {
		log.Printf("park %s failed at %s of pid %d: %v: %s; rolling back", c.eng.name(), step, pid, err, out)
		for _, p := range done {
			if o, e := c.ckpt("--action", "restore", "--pid", strconv.Itoa(p)); e != nil {
				log.Printf("rollback restore pid %d: %v: %s", p, e, o)
			}
		}
		for _, p := range locked {
			if o, e := c.ckpt("--action", "unlock", "--pid", strconv.Itoa(p)); e != nil {
				log.Printf("rollback unlock pid %d: %v: %s", p, e, o)
			}
		}
		if bad := c.notRunning(); len(bad) > 0 || c.forceRemoveOnFail {
			log.Printf("engine not cleanly back (%v): removing it so its GPU memory is really freed", bad)
			if e := c.remove(); e != nil {
				log.Printf("remove: %v", e)
			}
			return fmt.Errorf("%s could not be parked and was removed (%s pid %d: %s)", c.eng.name(), step, pid, out)
		}
		return fmt.Errorf("%s could not be parked, rolled back and still running (%s pid %d: %s)", c.eng.name(), step, pid, out)
	}
	for _, pid := range pids {
		if m[pid] != "running" {
			continue
		}
		if out, err := c.ckpt("--action", "lock", "--pid", strconv.Itoa(pid), "--timeout", "60000"); err != nil {
			return fail("lock", pid, out, err)
		}
		locked = append(locked, pid)
	}
	for _, pid := range pids {
		if m[pid] == "checkpointed" {
			continue
		}
		if out, err := c.ckpt("--action", "checkpoint", "--pid", strconv.Itoa(pid)); err != nil {
			return fail("checkpoint", pid, out, err)
		}
		done = append(done, pid)
	}
	c.writeState("parked", pids)
	log.Printf("parked %s (pids %v) in %.1f s", c.eng.name(), pids, time.Since(t0).Seconds())
	c.enforceRAM()
	return nil
}

// notRunning lists CUDA processes of the engine that are not in the running state.
func (c *common) notRunning() []string {
	m, err := c.cudaPids()
	if err != nil {
		return []string{err.Error()}
	}
	var bad []string
	for pid, st := range m {
		if st != "running" {
			bad = append(bad, fmt.Sprintf("%d=%s", pid, st))
		}
	}
	return bad
}

func sortedPids(m map[int]string) []int {
	pids := make([]int, 0, len(m))
	for p := range m {
		pids = append(pids, p)
	}
	sort.Ints(pids)
	return pids
}

// wake restores every checkpointed process, then unlocks every locked one.
func (c *common) wake(timeout time.Duration) error {
	t0 := time.Now()
	m, err := c.cudaPids()
	if err != nil {
		return err
	}
	pids := sortedPids(m)
	deadline := time.Now().Add(timeout)
	for _, pid := range pids {
		if m[pid] != "checkpointed" {
			continue
		}
		// The previous engine on this card may still be releasing memory: retry.
		for {
			out, err := c.ckpt("--action", "restore", "--pid", strconv.Itoa(pid))
			if err == nil {
				break
			}
			if time.Now().After(deadline) {
				return fmt.Errorf("restore pid %d: %v: %s", pid, err, out)
			}
			log.Printf("restore pid %d failed (%s), retrying", pid, out)
			time.Sleep(2 * time.Second)
		}
		m[pid] = "locked"
	}
	for _, pid := range pids {
		if m[pid] != "locked" {
			continue
		}
		if out, err := c.ckpt("--action", "unlock", "--pid", strconv.Itoa(pid)); err != nil {
			return fmt.Errorf("unlock pid %d: %v: %s", pid, err, out)
		}
	}
	log.Printf("woke %s in %.1f s", c.eng.name(), time.Since(t0).Seconds())
	return nil
}

func (c *common) followLogs(ctx context.Context) {
	var cmd *exec.Cmd
	if c.eng.Docker != "" {
		cmd = exec.CommandContext(ctx, "docker", "logs", "-f", "--since", "1s", c.eng.Docker)
	} else {
		cmd = exec.CommandContext(ctx, "journalctl", "--user-unit="+c.eng.Unit, "-f", "-n0", "-o", "cat", "--no-pager")
	}
	cmd.Stdout, cmd.Stderr = os.Stdout, os.Stdout
	_ = cmd.Run()
}

// ---- state files and the RAM policy ----------------------------------------

// lock takes the engine's lock file (blocking) for the caller's lifetime.
func (c *common) lock() func() {
	f, err := os.OpenFile(c.statePath()+".lock", os.O_CREATE|os.O_RDWR, 0o644)
	if err != nil {
		log.Fatalf("lock: %v", err)
	}
	if err := syscall.Flock(int(f.Fd()), syscall.LOCK_EX|syscall.LOCK_NB); err != nil {
		log.Printf("%s is busy (another wrapper is parking or serving it): waiting", c.eng.name())
		if err := syscall.Flock(int(f.Fd()), syscall.LOCK_EX); err != nil {
			log.Fatalf("lock: %v", err)
		}
	}
	return func() { _ = syscall.Flock(int(f.Fd()), syscall.LOCK_UN); f.Close() }
}

// tryLock takes another engine's lock without waiting; ok=false if it is in use.
func (c *common) tryLock() (func(), bool) {
	f, err := os.OpenFile(c.statePath()+".lock", os.O_CREATE|os.O_RDWR, 0o644)
	if err != nil {
		return nil, false
	}
	if syscall.Flock(int(f.Fd()), syscall.LOCK_EX|syscall.LOCK_NB) != nil {
		f.Close()
		return nil, false
	}
	return func() { _ = syscall.Flock(int(f.Fd()), syscall.LOCK_UN); f.Close() }, true
}

func (c *common) statePath() string { return filepath.Join(c.stateDir, c.eng.name()+".json") }

func (c *common) readState() *stateFile { return readStateFile(c.statePath()) }

func readStateFile(p string) *stateFile {
	b, err := os.ReadFile(p)
	if err != nil {
		return nil
	}
	var s stateFile
	if json.Unmarshal(b, &s) != nil {
		return nil
	}
	return &s
}

func (c *common) writeState(state string, pids []int) {
	now := time.Now()
	s := stateFile{Engine: c.eng, State: state, Since: now, LastUsed: now, Pids: pids}
	b, _ := json.MarshalIndent(s, "", " ")
	tmp := c.statePath() + ".tmp"
	if err := os.WriteFile(tmp, b, 0o644); err == nil {
		_ = os.Rename(tmp, c.statePath())
	}
}

func (c *common) removeState() { _ = os.Remove(c.statePath()) }

func memAvailableGB() float64 {
	b, err := os.ReadFile("/proc/meminfo")
	if err != nil {
		return -1
	}
	for _, l := range strings.Split(string(b), "\n") {
		if strings.HasPrefix(l, "MemAvailable:") {
			f := strings.Fields(l)
			kb, _ := strconv.ParseFloat(f[1], 64)
			return kb / 1024 / 1024
		}
	}
	return -1
}

func allStates(dir string) []*stateFile {
	files, _ := filepath.Glob(filepath.Join(dir, "*.json"))
	var out []*stateFile
	for _, f := range files {
		if s := readStateFile(f); s != nil {
			out = append(out, s)
		}
	}
	return out
}

// enforceRAM removes least recently parked engines (never this one) while host RAM is short.
func (c *common) enforceRAM() {
	for memAvailableGB() >= 0 && memAvailableGB() < c.ramReserve {
		var cands []*stateFile
		for _, s := range allStates(c.stateDir) {
			if s.State == "parked" && s.Engine != c.eng {
				cands = append(cands, s)
			}
		}
		if len(cands) == 0 {
			log.Printf("MemAvailable %.1f GiB < reserve %.0f, but no other parked engine to remove", memAvailableGB(), c.ramReserve)
			return
		}
		sort.Slice(cands, func(i, j int) bool { return cands[i].LastUsed.Before(cands[j].LastUsed) })
		var v *stateFile
		var o common
		var unlock func()
		for _, cand := range cands {
			oc := common{eng: cand.Engine, stateDir: c.stateDir}
			if u, ok := oc.tryLock(); ok {
				v, o, unlock = cand, oc, u
				break
			}
		}
		if v == nil {
			log.Printf("MemAvailable %.1f GiB < reserve %.0f, but every parked engine is in use", memAvailableGB(), c.ramReserve)
			return
		}
		log.Printf("MemAvailable %.1f GiB < reserve %.0f: removing parked %s (parked since %s)",
			memAvailableGB(), c.ramReserve, o.eng.name(), v.Since.Format(time.RFC3339))
		err := o.remove()
		unlock()
		if err != nil {
			log.Printf("remove %s: %v", o.eng.name(), err)
			return
		}
		time.Sleep(2 * time.Second) // let the kernel reclaim
	}
}

func (c *common) remove() error {
	var out string
	var err error
	if c.eng.Docker != "" {
		// A checkpointed process takes a few seconds to die after SIGKILL, and docker rm -f
		// gives up at once ("is zombie and can not be killed"): retry until it is gone.
		for i := 0; i < 30; i++ {
			out, err = run("docker", "rm", "-f", c.eng.Docker)
			if err == nil || strings.Contains(strings.ToLower(out), "no such") {
				err = nil
				break
			}
			time.Sleep(2 * time.Second)
		}
	} else {
		out, err = run("systemctl", "--user", "stop", c.eng.Unit)
	}
	c.removeState()
	if err != nil {
		return errors.New(out)
	}
	return nil
}

func statusCmd(c *common) {
	fmt.Printf("MemAvailable %.1f GiB\n", memAvailableGB())
	for _, s := range allStates(c.stateDir) {
		o := common{eng: s.Engine, stateDir: c.stateDir}
		r, _ := o.running()
		fmt.Printf("%-40s %-7s since %s  running=%v pids=%v\n", o.eng.name(), s.State, s.Since.Format("01-02 15:04:05"), r, s.Pids)
	}
}

func waitHealthy(url string, timeout time.Duration, alive func() bool) error {
	deadline := time.Now().Add(timeout)
	cl := &http.Client{Timeout: 5 * time.Second}
	for time.Now().Before(deadline) {
		if resp, err := cl.Get(url); err == nil {
			resp.Body.Close()
			if resp.StatusCode == http.StatusOK {
				return nil
			}
		}
		if !alive() {
			return errors.New("engine exited while starting")
		}
		time.Sleep(time.Second)
	}
	return fmt.Errorf("no 200 from %s within %v", url, timeout)
}
