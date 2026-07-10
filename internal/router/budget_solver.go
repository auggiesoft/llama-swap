package router

import (
	"math/bits"
	"slices"
	"sort"
)

// budgetSolver contains pure swap-decision logic for the budget router: keep
// every running model resident as long as the requested model's declared
// footprint fits inside the per-device capacities; evict the cheapest set of
// models otherwise. It is safe for concurrent reads after construction.
type budgetSolver struct {
	capacities map[string]int            // device -> usable MiB (capacity - margin)
	vram       map[string]map[string]int // model -> device -> MiB; nil inner map = unknown/exclusive
}

func newBudgetSolver(devices map[string]int, margin int, vram map[string]map[string]int) *budgetSolver {
	capacities := make(map[string]int, len(devices))
	for device, capacity := range devices {
		capacities[device] = capacity - margin
	}
	return &budgetSolver{capacities: capacities, vram: vram}
}

// budgetSolveResult describes what the solver decided.
type budgetSolveResult struct {
	Evict     []string       // running models that must be stopped
	Deficit   map[string]int // MiB short per device before eviction (empty when target fits)
	Exclusive bool           // target has no vram declaration and runs alone
}

// maxEnumerated caps exact subset search; beyond this many running models the
// solver falls back to greedy eviction. 2^16 subsets is well under a
// millisecond and far above any realistic resident-model count.
const maxEnumerated = 16

// Solve determines which models to evict when a model is requested.
//
// Algorithm:
//  1. If target is already running, evict nothing.
//  2. If target has no vram declaration its footprint is unknown: it runs
//     alone, evicting everything (mirrors a matrix model absent from all sets).
//  3. Compute per-device deficit = target need + running usage - capacity. A
//     running model without a vram declaration occupies its own devices
//     unknowably, so it is always evicted when anything else is requested.
//  4. If no device is in deficit, evict nothing — the target coexists with
//     everything currently running.
//  5. Otherwise find the eviction set that clears every deficit while
//     minimizing total evicted MiB (exact subset enumeration up to
//     maxEnumerated running models, greedy largest-first beyond that).
//     Ties prefer fewer evictions, then lexicographic model order for
//     determinism.
func (s *budgetSolver) Solve(target string, running []string) budgetSolveResult {
	if slices.Contains(running, target) {
		return budgetSolveResult{}
	}

	need, declared := s.vram[target]
	if !declared {
		evict := make([]string, len(running))
		copy(evict, running)
		return budgetSolveResult{Evict: evict, Exclusive: true}
	}

	// Undeclared running models must always be evicted: their footprint is
	// unknown so nothing can be proven to fit alongside them.
	candidates := make([]string, 0, len(running))
	var forced []string
	for _, m := range running {
		if _, ok := s.vram[m]; ok {
			candidates = append(candidates, m)
		} else {
			forced = append(forced, m)
		}
	}
	sort.Strings(candidates)

	deficit := make(map[string]int)
	for device, capacity := range s.capacities {
		used := need[device]
		for _, m := range candidates {
			used += s.vram[m][device]
		}
		if used > capacity {
			deficit[device] = used - capacity
		}
	}

	if len(deficit) == 0 {
		return budgetSolveResult{Evict: forced}
	}

	var evict []string
	if len(candidates) <= maxEnumerated {
		evict = s.solveExact(candidates, deficit)
	} else {
		evict = s.solveGreedy(candidates, deficit)
	}

	result := budgetSolveResult{Evict: append(forced, evict...), Deficit: deficit}
	sort.Strings(result.Evict)
	return result
}

// solveExact enumerates all eviction subsets and returns the one that clears
// every deficit with minimal total evicted MiB, preferring fewer evictions and
// then lexicographically-earlier subsets on ties. candidates must be sorted.
func (s *budgetSolver) solveExact(candidates []string, deficit map[string]int) []string {
	bestMask, bestMiB, bestCount := -1, 0, 0

	for mask := 1; mask < 1<<len(candidates); mask++ {
		freed := make(map[string]int, len(deficit))
		totalMiB := 0
		for i, m := range candidates {
			if mask&(1<<i) == 0 {
				continue
			}
			for device, mib := range s.vram[m] {
				freed[device] += mib
				totalMiB += mib
			}
		}

		clears := true
		for device, short := range deficit {
			if freed[device] < short {
				clears = false
				break
			}
		}
		if !clears {
			continue
		}

		count := bits.OnesCount(uint(mask))
		if bestMask < 0 || totalMiB < bestMiB ||
			(totalMiB == bestMiB && count < bestCount) ||
			(totalMiB == bestMiB && count == bestCount && mask < bestMask) {
			bestMask, bestMiB, bestCount = mask, totalMiB, count
		}
	}

	if bestMask < 0 {
		// No subset clears the deficit (target alone exceeds capacity even
		// though validation should prevent that): evict everything.
		return slices.Clone(candidates)
	}

	var evict []string
	for i, m := range candidates {
		if bestMask&(1<<i) != 0 {
			evict = append(evict, m)
		}
	}
	return evict
}

// solveGreedy evicts candidates largest-total-footprint-first until every
// deficit is cleared. Used only above maxEnumerated running models.
func (s *budgetSolver) solveGreedy(candidates []string, deficit map[string]int) []string {
	order := slices.Clone(candidates)
	sort.SliceStable(order, func(i, j int) bool {
		return s.totalMiB(order[i]) > s.totalMiB(order[j])
	})

	remaining := make(map[string]int, len(deficit))
	for device, short := range deficit {
		remaining[device] = short
	}

	var evict []string
	for _, m := range order {
		cleared := true
		for _, short := range remaining {
			if short > 0 {
				cleared = false
				break
			}
		}
		if cleared {
			break
		}
		// Skip models that free nothing on any deficit device.
		helps := false
		for device := range remaining {
			if remaining[device] > 0 && s.vram[m][device] > 0 {
				helps = true
				break
			}
		}
		if !helps {
			continue
		}
		evict = append(evict, m)
		for device := range remaining {
			remaining[device] -= s.vram[m][device]
		}
	}
	return evict
}

func (s *budgetSolver) totalMiB(model string) int {
	total := 0
	for _, mib := range s.vram[model] {
		total += mib
	}
	return total
}
