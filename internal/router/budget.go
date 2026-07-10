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
		solver: newBudgetSolver(bgt.Devices, bgt.Margin, vram),
		logger: logs.ProxyLogs,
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
	}

	r := &Budget{baseRouter: base}
	go base.run()
	return r, nil
}

// budgetSwapper decides evictions by asking the budget solver against the
// running set the scheduler hands it.
type budgetSwapper struct {
	solver *budgetSolver
	logger *logmon.Monitor
}

func (p *budgetSwapper) EvictionFor(target string, running []string, _ map[string]int) []string {
	return p.solver.Solve(target, running).Evict
}

func (p *budgetSwapper) OnSwapStart(target string, running []string, _ map[string]int) {
	result := p.solver.Solve(target, running)
	switch {
	case result.Exclusive && len(result.Evict) > 0:
		p.logger.Infof("budget: model=%s has no vram declaration, runs alone, evict=%v", target, result.Evict)
	case len(result.Evict) > 0:
		p.logger.Infof("budget: model=%s deficit=%v evict=%v keep=%d", target, result.Deficit, result.Evict, len(running)-len(result.Evict))
	case len(running) == 0:
		p.logger.Infof("budget: model=%s starting (no models running)", target)
	default:
		p.logger.Infof("budget: model=%s fits alongside running=%v, no eviction", target, running)
	}
}
