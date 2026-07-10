package config

import (
	"fmt"
	"sort"
	"strings"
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

	// Classes define groups of interchangeable devices. A model whose vram
	// map uses a class key instead of a device name floats: the router
	// places it on whichever member device fits best at load time and
	// injects that device's deviceEnv into the process environment.
	Classes map[string][]string `yaml:"classes"`

	// DeviceEnv maps a device name to one environment variable assignment
	// (e.g. "CUDA_VISIBLE_DEVICES=0") injected into a floating model's
	// process when the router places it on that device. Required for every
	// member of every class.
	DeviceEnv map[string]string `yaml:"deviceEnv"`
}

// ValidateBudget validates the budget config against the model list.
//
// Rules:
//   - at least one device with a positive capacity
//   - margin must not be negative or consume an entire device
//   - class names must not collide with device names; members must be devices
//   - every class member must have a deviceEnv entry; deviceEnv keys must be
//     devices and values must look like KEY=VALUE
//   - every key in a model's vram map must name a configured device or class,
//     with at most one class key per model
//   - vram values must not be negative and must fit their device (or every
//     member device for a class key), otherwise the model could never load
//   - a floating model's env must not set a variable that deviceEnv would
//     also set, since the injected placement would silently override it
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

	for class, members := range budget.Classes {
		if _, isDevice := budget.Devices[class]; isDevice {
			return fmt.Errorf("budget class %q collides with a device of the same name", class)
		}
		if len(members) == 0 {
			return fmt.Errorf("budget class %q must have at least one member device", class)
		}
		for _, member := range members {
			if _, ok := budget.Devices[member]; !ok {
				return fmt.Errorf("budget class %q member %q is not a configured device", class, member)
			}
			if _, ok := budget.DeviceEnv[member]; !ok {
				return fmt.Errorf("budget class %q member %q has no deviceEnv entry; floating placement needs one", class, member)
			}
		}
	}

	envKeys := make(map[string]string) // device -> env variable name
	for device, env := range budget.DeviceEnv {
		if _, ok := budget.Devices[device]; !ok {
			return fmt.Errorf("budget deviceEnv references unknown device %q", device)
		}
		key, _, ok := strings.Cut(env, "=")
		if !ok || key == "" {
			return fmt.Errorf("budget deviceEnv for %q must look like KEY=VALUE, got %q", device, env)
		}
		envKeys[device] = key
	}

	// deterministic error output
	modelIDs := make([]string, 0, len(models))
	for id := range models {
		modelIDs = append(modelIDs, id)
	}
	sort.Strings(modelIDs)

	for _, id := range modelIDs {
		model := models[id]
		classKeys := 0
		for key, mib := range model.VRAM {
			if mib < 0 {
				return fmt.Errorf("model %q vram for %q must not be negative, got %d", id, key, mib)
			}

			if members, isClass := budget.Classes[key]; isClass {
				classKeys++
				if classKeys > 1 {
					return fmt.Errorf("model %q vram uses more than one class key; at most one is supported", id)
				}
				for _, member := range members {
					if mib > budget.Devices[member]-budget.Margin {
						return fmt.Errorf("model %q vram for class %q (%d MiB) exceeds usable capacity of member %q (%d MiB capacity - %d MiB margin)",
							id, key, mib, member, budget.Devices[member], budget.Margin)
					}
					// The injected placement env must not fight a hardcoded one.
					for _, env := range model.Env {
						envKey, _, _ := strings.Cut(env, "=")
						if envKey == envKeys[member] {
							return fmt.Errorf("model %q floats on class %q but its env sets %q, which placement would override; remove it from the model env",
								id, key, envKey)
						}
					}
				}
				continue
			}

			capacity, ok := budget.Devices[key]
			if !ok {
				return fmt.Errorf("model %q vram references unknown device %q", id, key)
			}
			if mib > capacity-budget.Margin {
				return fmt.Errorf("model %q vram for device %q (%d MiB) exceeds usable capacity (%d MiB capacity - %d MiB margin)",
					id, key, mib, capacity, budget.Margin)
			}
		}
	}

	return nil
}
