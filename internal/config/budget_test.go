package config

import (
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestValidateBudget_Valid(t *testing.T) {
	budget := BudgetConfig{
		Devices: map[string]int{"gpu0": 24564, "gpu1": 24564},
		Margin:  500,
	}
	models := map[string]ModelConfig{
		"dual": {VRAM: map[string]int{"gpu0": 16770, "gpu1": 16826}},
		"cpu":  {VRAM: map[string]int{}},
		"none": {}, // no vram declaration is legal
	}
	assert.NoError(t, ValidateBudget(budget, models))
}

func TestValidateBudget_Errors(t *testing.T) {
	models := map[string]ModelConfig{
		"m": {VRAM: map[string]int{"gpu0": 1000}},
	}

	tests := []struct {
		name    string
		budget  BudgetConfig
		models  map[string]ModelConfig
		wantErr string
	}{
		{
			name:    "no devices",
			budget:  BudgetConfig{},
			models:  models,
			wantErr: "at least one device",
		},
		{
			name:    "negative margin",
			budget:  BudgetConfig{Devices: map[string]int{"gpu0": 1000}, Margin: -1},
			models:  models,
			wantErr: "margin must not be negative",
		},
		{
			name:    "zero capacity",
			budget:  BudgetConfig{Devices: map[string]int{"gpu0": 0}},
			models:  models,
			wantErr: "capacity must be a positive integer",
		},
		{
			name:    "margin eats device",
			budget:  BudgetConfig{Devices: map[string]int{"gpu0": 1000}, Margin: 1000},
			models:  models,
			wantErr: "margin (1000) must be smaller",
		},
		{
			name:    "unknown device in model vram",
			budget:  BudgetConfig{Devices: map[string]int{"gpu0": 24564}},
			models:  map[string]ModelConfig{"m": {VRAM: map[string]int{"gpu9": 100}}},
			wantErr: `unknown device "gpu9"`,
		},
		{
			name:    "negative vram",
			budget:  BudgetConfig{Devices: map[string]int{"gpu0": 24564}},
			models:  map[string]ModelConfig{"m": {VRAM: map[string]int{"gpu0": -5}}},
			wantErr: "must not be negative",
		},
		{
			name:    "vram exceeds usable capacity",
			budget:  BudgetConfig{Devices: map[string]int{"gpu0": 24564}, Margin: 500},
			models:  map[string]ModelConfig{"m": {VRAM: map[string]int{"gpu0": 24500}}},
			wantErr: "exceeds usable capacity",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := ValidateBudget(tt.budget, tt.models)
			require.Error(t, err)
			assert.Contains(t, err.Error(), tt.wantErr)
		})
	}
}

func TestConfig_BudgetRouterLoad(t *testing.T) {
	content := `
startPort: 6000
models:
  model1:
    cmd: path/to/cmd --port ${PORT}
    vram:
      gpu0: 1000
  model2:
    cmd: path/to/cmd --port ${PORT}
    vram: {}
routing:
  router:
    use: budget
    settings:
      budget:
        devices:
          gpu0: 24564
        margin: 500
`
	cfg, err := LoadConfigFromReader(strings.NewReader(content))
	require.NoError(t, err)
	assert.Equal(t, "budget", cfg.Routing.Router.Use)
	require.NotNil(t, cfg.Routing.Router.Settings.Budget)
	assert.Equal(t, 24564, cfg.Routing.Router.Settings.Budget.Devices["gpu0"])
	assert.Equal(t, 500, cfg.Routing.Router.Settings.Budget.Margin)
	assert.Equal(t, map[string]int{"gpu0": 1000}, cfg.Models["model1"].VRAM)
	require.NotNil(t, cfg.Models["model2"].VRAM)
	assert.Empty(t, cfg.Models["model2"].VRAM)
}

func TestConfig_BudgetRouterRequiresSettings(t *testing.T) {
	content := `
models:
  model1:
    cmd: path/to/cmd --port ${PORT}
routing:
  router:
    use: budget
`
	_, err := LoadConfigFromReader(strings.NewReader(content))
	require.Error(t, err)
	assert.Contains(t, err.Error(), "routing.router.settings.budget is not set")
}

func TestConfig_BudgetRouterValidationFailure(t *testing.T) {
	content := `
models:
  model1:
    cmd: path/to/cmd --port ${PORT}
    vram:
      gpu9: 100
routing:
  router:
    use: budget
    settings:
      budget:
        devices:
          gpu0: 24564
`
	_, err := LoadConfigFromReader(strings.NewReader(content))
	require.Error(t, err)
	assert.Contains(t, err.Error(), `unknown device "gpu9"`)
}

func TestValidateBudget_Classes(t *testing.T) {
	base := BudgetConfig{
		Devices:   map[string]int{"gpu0": 24564, "gpu1": 24564},
		Margin:    500,
		Classes:   map[string][]string{"gpu": {"gpu0", "gpu1"}},
		DeviceEnv: map[string]string{"gpu0": "CUDA_VISIBLE_DEVICES=0", "gpu1": "CUDA_VISIBLE_DEVICES=1"},
	}

	// floating model is valid
	assert.NoError(t, ValidateBudget(base, map[string]ModelConfig{
		"float": {VRAM: map[string]int{"gpu": 9382}},
	}))

	// class name colliding with device
	bad := base
	bad.Classes = map[string][]string{"gpu0": {"gpu1"}}
	err := ValidateBudget(bad, nil)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "collides with a device")

	// class member without deviceEnv
	bad = base
	bad.DeviceEnv = map[string]string{"gpu0": "CUDA_VISIBLE_DEVICES=0"}
	err = ValidateBudget(bad, nil)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "no deviceEnv entry")

	// two class keys on one model
	bad = base
	bad.Classes = map[string][]string{"gpu": {"gpu0", "gpu1"}, "any": {"gpu0"}}
	err = ValidateBudget(bad, map[string]ModelConfig{
		"m": {VRAM: map[string]int{"gpu": 100, "any": 100}},
	})
	require.Error(t, err)
	assert.Contains(t, err.Error(), "more than one class key")

	// floating model hardcoding the placement env var
	err = ValidateBudget(base, map[string]ModelConfig{
		"m": {VRAM: map[string]int{"gpu": 100}, Env: []string{"CUDA_VISIBLE_DEVICES=1"}},
	})
	require.Error(t, err)
	assert.Contains(t, err.Error(), "placement would override")

	// malformed deviceEnv
	bad = base
	bad.DeviceEnv = map[string]string{"gpu0": "not-an-assignment", "gpu1": "CUDA_VISIBLE_DEVICES=1"}
	err = ValidateBudget(bad, nil)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "KEY=VALUE")

	// class footprint exceeding a member's usable capacity
	err = ValidateBudget(base, map[string]ModelConfig{
		"m": {VRAM: map[string]int{"gpu": 24500}},
	})
	require.Error(t, err)
	assert.Contains(t, err.Error(), "exceeds usable capacity of member")
}
