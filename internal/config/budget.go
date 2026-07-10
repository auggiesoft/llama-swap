package config

import (
	"fmt"
	"sort"
)

// BudgetConfig configures the budget router: models declare a measured
// per-device memory footprint (ModelConfig.VRAM) and the router keeps as many
// models resident as fit inside the declared device capacities, evicting only
// when a requested model does not fit.
type BudgetConfig struct {
	// Devices maps a device name (e.g. "gpu0") to its capacity in MiB.
	// Device names are arbitrary labels; they only need to match the keys
	// used in each model's `vram` map.
	Devices map[string]int `yaml:"devices"`

	// Margin is reserved headroom in MiB subtracted from every device's
	// capacity, protecting against measurement jitter and transient
	// allocations. Default 0.
	Margin int `yaml:"margin"`
}

// ValidateBudget validates the budget config against the model list.
//
// Rules:
//   - at least one device with a positive capacity
//   - margin must not be negative or consume an entire device
//   - every key in a model's vram map must name a configured device
//   - vram values must not be negative
//   - a model's declared vram must fit its device (capacity - margin),
//     otherwise it could never load
//
// Models without a vram key are legal: they are treated as exclusive and
// evict everything when requested (mirrors a matrix model absent from all
// sets). Models that use no device memory declare `vram: {}`.
func ValidateBudget(budget BudgetConfig, models map[string]ModelConfig) error {
	if len(budget.Devices) == 0 {
		return fmt.Errorf("budget must define at least one device")
	}
	if budget.Margin < 0 {
		return fmt.Errorf("budget margin must not be negative, got %d", budget.Margin)
	}
	for device, capacity := range budget.Devices {
		if capacity <= 0 {
			return fmt.Errorf("budget device %q capacity must be a positive integer, got %d", device, capacity)
		}
		if budget.Margin >= capacity {
			return fmt.Errorf("budget margin (%d) must be smaller than device %q capacity (%d)", budget.Margin, device, capacity)
		}
	}

	// deterministic error output
	modelIDs := make([]string, 0, len(models))
	for id := range models {
		modelIDs = append(modelIDs, id)
	}
	sort.Strings(modelIDs)

	for _, id := range modelIDs {
		for device, mib := range models[id].VRAM {
			capacity, ok := budget.Devices[device]
			if !ok {
				return fmt.Errorf("model %q vram references unknown device %q", id, device)
			}
			if mib < 0 {
				return fmt.Errorf("model %q vram for device %q must not be negative, got %d", id, device, mib)
			}
			if mib > capacity-budget.Margin {
				return fmt.Errorf("model %q vram for device %q (%d MiB) exceeds usable capacity (%d MiB capacity - %d MiB margin)",
					id, device, mib, capacity, budget.Margin)
			}
		}
	}

	return nil
}
