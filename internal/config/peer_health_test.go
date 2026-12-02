package config

import (
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestPeerHealthCheckConfig(t *testing.T) {
	t.Run("defaults disabled", func(t *testing.T) {
		cfg, err := LoadConfigFromReader(strings.NewReader(`
peers:
  remote:
    proxy: http://10.0.0.2:8080
    models: [m1]
`))
		require.NoError(t, err)
		hc := cfg.Peers["remote"].HealthCheck
		assert.False(t, hc.Enabled)
		assert.Equal(t, "/v1/models", hc.Path)
		assert.Equal(t, 10, hc.Interval)
		assert.Equal(t, 2, hc.Timeout)
		assert.True(t, hc.ShouldCheckModels())
	})

	t.Run("enabled with custom path and checkModels false", func(t *testing.T) {
		cfg, err := LoadConfigFromReader(strings.NewReader(`
peers:
  hal:
    proxy: http://peer-a:8080
    models: [inkling-2-mini]
    healthCheck:
      enabled: true
      path: health
      interval: 5
      timeout: 1
      checkModels: false
`))
		require.NoError(t, err)
		hc := cfg.Peers["hal"].HealthCheck
		assert.True(t, hc.Enabled)
		assert.Equal(t, "/health", hc.Path)
		assert.Equal(t, 5, hc.Interval)
		assert.Equal(t, 1, hc.Timeout)
		assert.False(t, hc.ShouldCheckModels())
	})

	t.Run("invalid interval rejected when enabled", func(t *testing.T) {
		_, err := LoadConfigFromReader(strings.NewReader(`
peers:
  hal:
    proxy: http://peer-a:8080
    models: [inkling-2-mini]
    healthCheck:
      enabled: true
      interval: 0
`))
		require.Error(t, err)
		assert.Contains(t, err.Error(), "healthCheck.interval")
	})

	t.Run("invalid timeout rejected when enabled", func(t *testing.T) {
		_, err := LoadConfigFromReader(strings.NewReader(`
peers:
  hal:
    proxy: http://peer-a:8080
    models: [inkling-2-mini]
    healthCheck:
      enabled: true
      timeout: 0
`))
		require.Error(t, err)
		assert.Contains(t, err.Error(), "healthCheck.timeout")
	})
}

func TestSelectorStickyConfig(t *testing.T) {
	t.Run("sticky defaults TTL to 1800", func(t *testing.T) {
		cfg, err := LoadConfigFromReader(strings.NewReader(`
models:
  local-a:
    cmd: echo ${PORT}
peers:
  hal:
    proxy: http://peer-a:8080
    models: [inkling-2-mini]
selectors:
  pool:
    strategy: spillover
    targets: [local-a, hal/inkling-2-mini]
    settings:
      spillover: 2
      sticky: true
`))
		require.NoError(t, err)
		sel := cfg.Selectors["pool"]
		assert.True(t, sel.Settings.Sticky)
		assert.Equal(t, 1800, sel.Settings.StickyTTL)
	})

	t.Run("invalid stickyTTL rejected when sticky enabled", func(t *testing.T) {
		_, err := LoadConfigFromReader(strings.NewReader(`
models:
  local-a:
    cmd: echo ${PORT}
selectors:
  pool:
    strategy: spillover
    targets: [local-a]
    settings:
      spillover: 2
      sticky: true
      stickyTTL: 0
`))
		require.Error(t, err)
		assert.Contains(t, err.Error(), "stickyTTL")
	})
}
