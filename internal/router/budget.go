package router

import (
	"fmt"

	"github.com/mostlygeek/llama-swap/internal/config"
	"github.com/mostlygeek/llama-swap/internal/logmon"
	"github.com/mostlygeek/llama-swap/internal/process"
)

type Budget struct {
	*baseRouter
}

func NewBudget(conf config.Config, logs *logmon.Group) (*Budget, error) {
	bgt := conf.Routing.Router.Settings.Budget
	if bgt == nil {
		return nil, fmt.Errorf("budget router requires a budget configuration")
	}

	// Collect declared footprints. Models without a vram key are absent from
	// the map, which the solver treats as unknown/exclusive.
	vram := make(map[string]map[string]int, len(conf.Models))
	for mid, modelCfg := range conf.Models {
		if modelCfg.VRAM != nil {
			vram[mid] = modelCfg.VRAM
		}
	}

	swapper := &budgetSwapper{
		solver:      newBudgetSolver(bgt.Devices, bgt.Margin, bgt.Classes, vram),
		deviceEnv:   bgt.DeviceEnv,
		assignments: make(map[string]string),
		commands:    make(map[string]*process.ProcessCommand),
		logger:      logs.ProxyLogs,
	}

	// Build a process for every model in the config; any model can run even
	// without a vram declaration. This mirrors NewMatrix.
	processes := make(map[string]process.Process, len(conf.Models))
	base, err := newBaseRouter("budget", conf, processes, logs.ProxyLogs, swapper)
	if err != nil {
		return nil, fmt.Errorf("creating base router: %w", err)
	}

	for mid, modelCfg := range conf.Models {
		procLog := logmon.NewWriter(logs.UpstreamLogs)
		p, err := process.New(base.procCtx, mid, modelCfg, procLog, logs.ProxyLogs)
		if err != nil {
			base.shutdownFn()
			base.procCancel()
			return nil, fmt.Errorf("creating process for %q: %w", mid, err)
		}
		processes[mid] = p
		swapper.commands[mid] = p
	}

	r := &Budget{baseRouter: base}
	go base.run()
	return r, nil
}

// budgetSwapper decides evictions by asking the budget solver against the
// running set the scheduler hands it. It also owns floating-placement state:
// which member device each running floating model was placed on. All methods
// run on the router's single run-loop goroutine, so no locking is needed.
type budgetSwapper struct {
	solver      *budgetSolver
	deviceEnv   map[string]string
	assignments map[string]string // model -> member device for floating models
	commands    map[string]*process.ProcessCommand
	logger      *logmon.Monitor
}

// liveAssignments returns the placements of models still in the running set;
// stale entries (crashed/unloaded models) are dropped from the working view
// so their memory is not double-counted.
func (p *budgetSwapper) liveAssignments(running []string) map[string]string {
	live := make(map[string]string, len(p.assignments))
	for _, m := range running {
		if device, ok := p.assignments[m]; ok {
			live[m] = device
		}
	}
	return live
}

func (p *budgetSwapper) EvictionFor(target string, running []string, _ map[string]int) []string {
	return p.solver.Solve(target, running, p.liveAssignments(running)).Evict
}

// OnSwapStart commits the placement decided for this swap: the assignment map
// is pruned to live models and updated, and the chosen device's env is
// injected into the target's process before the swap goroutine starts it.
func (p *budgetSwapper) OnSwapStart(target string, running []string, _ map[string]int) {
	live := p.liveAssignments(running)
	result := p.solver.Solve(target, running, live)

	p.assignments = live
	if result.ClassKey != "" {
		p.assignments[target] = result.Placement
		if cmd, ok := p.commands[target]; ok {
			if env, ok := p.deviceEnv[result.Placement]; ok {
				cmd.SetRuntimeEnv([]string{env})
			}
		}
	}

	placed := ""
	if result.ClassKey != "" {
		placed = fmt.Sprintf(" placed=%s (%s)", result.Placement, result.ClassKey)
	}
	switch {
	case result.Exclusive && len(result.Evict) > 0:
		p.logger.Infof("budget: model=%s has no vram declaration, runs alone, evict=%v", target, result.Evict)
	case len(result.Evict) > 0:
		p.logger.Infof("budget: model=%s%s deficit=%v evict=%v keep=%d", target, placed, result.Deficit, result.Evict, len(running)-len(result.Evict))
	case len(running) == 0:
		p.logger.Infof("budget: model=%s%s starting (no models running)", target, placed)
	default:
		p.logger.Infof("budget: model=%s%s fits alongside running=%v, no eviction", target, placed, running)
	}
}
