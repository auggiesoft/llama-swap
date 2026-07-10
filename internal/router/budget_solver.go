package router

import (
	"math/bits"
	"slices"
	"sort"
)

// budgetSolver contains pure swap-decision logic for the budget router: keep
// every running model resident as long as the requested model's declared
// footprint fits inside the per-device capacities; evict the cheapest set of
// models otherwise. Models may declare their footprint against a device class
// instead of a concrete device, in which case the solver also picks the best
// member device (floating placement). It is safe for concurrent reads after
// construction; placement assignments are owned by the caller.
type budgetSolver struct {
	capacities map[string]int            // device -> usable MiB (capacity - margin)
	vram       map[string]map[string]int // model -> device-or-class -> MiB; nil inner map = unknown/exclusive
	classes    map[string][]string       // class -> member devices
}

func newBudgetSolver(devices map[string]int, margin int, classes map[string][]string, vram map[string]map[string]int) *budgetSolver {
	capacities := make(map[string]int, len(devices))
	for device, capacity := range devices {
		capacities[device] = capacity - margin
	}
	return &budgetSolver{capacities: capacities, vram: vram, classes: classes}
}

// budgetSolveResult describes what the solver decided.
type budgetSolveResult struct {
	Evict     []string       // running models that must be stopped
	Placement string         // member device chosen for the target's class key ("" when target is not floating)
	ClassKey  string         // the class key the placement satisfies ("" when target is not floating)
	Deficit   map[string]int // MiB short per device before eviction (empty when target fits)
	Exclusive bool           // target has no vram declaration and runs alone
}

// maxEnumerated caps exact subset search; beyond this many running models the
// solver falls back to greedy eviction. 2^16 subsets is well under a
// millisecond and far above any realistic resident-model count.
const maxEnumerated = 16

// classKeyOf returns the model's class key, or "" if its footprint only names
// concrete devices. Validation guarantees at most one class key per model.
func (s *budgetSolver) classKeyOf(model string) string {
	for key := range s.vram[model] {
		if _, ok := s.classes[key]; ok {
			return key
		}
	}
	return ""
}

// resolveNeed returns the model's concrete per-device footprint given its
// placement. A floating model with no known placement is resolved
// conservatively: its class need is charged to every member device.
func (s *budgetSolver) resolveNeed(model string, placement string) map[string]int {
	declared := s.vram[model]
	classKey := s.classKeyOf(model)
	if classKey == "" {
		return declared
	}

	need := make(map[string]int, len(declared)+1)
	for key, mib := range declared {
		if key != classKey {
			need[key] = mib
		}
	}
	if placement != "" {
		need[placement] += declared[classKey]
	} else {
		for _, member := range s.classes[classKey] {
			need[member] += declared[classKey]
		}
	}
	return need
}

// Solve determines which models to evict when a model is requested, and where
// to place it if it floats on a device class. assignments maps running
// floating models to their current member device.
//
// Algorithm:
//  1. If target is already running, evict nothing.
//  2. If target has no vram declaration its footprint is unknown: it runs
//     alone, evicting everything (mirrors a matrix model absent from all sets).
//  3. Running models without a vram declaration are always evicted: their
//     footprint is unknown so nothing can be proven to fit alongside them.
//  4. If the target floats, try every member device of its class; otherwise
//     there is a single candidate footprint. For each option compute the
//     per-device deficit against running usage and the minimal eviction set
//     that clears it (exact subset enumeration up to maxEnumerated running
//     models, greedy largest-first beyond).
//  5. Pick the option with the smallest total evicted MiB; ties prefer the
//     member device with the most MiB free after placement (spreading load),
//     then lexicographic device order for determinism.
func (s *budgetSolver) Solve(target string, running []string, assignments map[string]string) budgetSolveResult {
	if slices.Contains(running, target) {
		return budgetSolveResult{}
	}

	if _, declared := s.vram[target]; !declared {
		evict := make([]string, len(running))
		copy(evict, running)
		return budgetSolveResult{Evict: evict, Exclusive: true}
	}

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

	used := make(map[string]int, len(s.capacities))
	for _, m := range candidates {
		for device, mib := range s.resolveNeed(m, assignments[m]) {
			used[device] += mib
		}
	}

	classKey := s.classKeyOf(target)
	options := []string{""}
	if classKey != "" {
		options = s.classes[classKey]
	}

	type option struct {
		placement  string
		evict      []string
		evictedMiB int
		deficit    map[string]int
		freeAfter  int
	}
	var best *option

	for _, placement := range options {
		need := s.resolveNeed(target, placement)

		deficit := make(map[string]int)
		for device, mib := range need {
			if used[device]+mib > s.capacities[device] {
				deficit[device] = used[device] + mib - s.capacities[device]
			}
		}

		var evict []string
		if len(deficit) > 0 {
			if len(candidates) <= maxEnumerated {
				evict = s.solveExact(candidates, assignments, deficit)
			} else {
				evict = s.solveGreedy(candidates, assignments, deficit)
			}
		}

		evictedMiB := 0
		for _, m := range evict {
			evictedMiB += s.totalMiB(m)
		}

		freeAfter := 0
		if placement != "" {
			freeAfter = s.capacities[placement] - used[placement] - need[placement]
			for _, m := range evict {
				freeAfter += s.resolveNeed(m, assignments[m])[placement]
			}
		}

		opt := &option{placement: placement, evict: evict, evictedMiB: evictedMiB, deficit: deficit, freeAfter: freeAfter}
		if best == nil || opt.evictedMiB < best.evictedMiB ||
			(opt.evictedMiB == best.evictedMiB && opt.freeAfter > best.freeAfter) {
			best = opt
		}
	}

	result := budgetSolveResult{
		Evict:     append(forced, best.evict...),
		Placement: best.placement,
		ClassKey:  classKey,
		Deficit:   best.deficit,
	}
	sort.Strings(result.Evict)
	return result
}

// solveExact enumerates all eviction subsets and returns the one that clears
// every deficit with minimal total evicted MiB, preferring fewer evictions and
// then lexicographically-earlier subsets on ties. candidates must be sorted.
func (s *budgetSolver) solveExact(candidates []string, assignments map[string]string, deficit map[string]int) []string {
	bestMask, bestMiB, bestCount := -1, 0, 0

	for mask := 1; mask < 1<<len(candidates); mask++ {
		freed := make(map[string]int, len(deficit))
		totalMiB := 0
		for i, m := range candidates {
			if mask&(1<<i) == 0 {
				continue
			}
			for device, mib := range s.resolveNeed(m, assignments[m]) {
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
func (s *budgetSolver) solveGreedy(candidates []string, assignments map[string]string, deficit map[string]int) []string {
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
		need := s.resolveNeed(m, assignments[m])
		helps := false
		for device := range remaining {
			if remaining[device] > 0 && need[device] > 0 {
				helps = true
				break
			}
		}
		if !helps {
			continue
		}
		evict = append(evict, m)
		for device := range remaining {
			remaining[device] -= need[device]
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
