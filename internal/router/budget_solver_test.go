package router

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

func testSolver() *budgetSolver {
	// Two 24 GiB GPUs, 500 MiB margin. Footprints loosely modeled on a real
	// dual-GPU fleet: one big dual-GPU model, several GPU1-only models, and a
	// CPU-only model with an empty (but declared) footprint.
	return newBudgetSolver(
		map[string]int{"gpu0": 24564, "gpu1": 24564},
		500,
		map[string]map[string]int{
			"big-dual":  {"gpu0": 16770, "gpu1": 16826},
			"mid-gpu1":  {"gpu1": 9382},
			"small-a":   {"gpu1": 4176},
			"small-b":   {"gpu1": 3664},
			"cpu-embed": {},
		},
	)
}

func TestBudgetSolver_TargetAlreadyRunning(t *testing.T) {
	s := testSolver()
	result := s.Solve("big-dual", []string{"big-dual", "cpu-embed"})
	assert.Empty(t, result.Evict)
}

func TestBudgetSolver_FitsAlongsideRunning(t *testing.T) {
	s := testSolver()
	// big-dual leaves 24064-16826=7238 usable on gpu1; small-a (4176) fits.
	result := s.Solve("small-a", []string{"big-dual", "cpu-embed"})
	assert.Empty(t, result.Evict)

	// CPU model fits alongside anything.
	result = s.Solve("cpu-embed", []string{"big-dual", "small-a"})
	assert.Empty(t, result.Evict)
}

func TestBudgetSolver_EvictsMinimalSet(t *testing.T) {
	s := testSolver()
	// gpu1 usable = 24064. Running: big-dual(16826) + small-a(4176) = 21002.
	// mid-gpu1 needs 9382, free = 3062, deficit = 6320. Evicting small-a
	// (4176) is not enough; big-dual (16826) alone clears it and is smaller
	// than evicting both. cpu-embed must never be evicted (frees nothing).
	result := s.Solve("mid-gpu1", []string{"big-dual", "small-a", "cpu-embed"})
	assert.Equal(t, []string{"big-dual"}, result.Evict)
}

func TestBudgetSolver_PrefersSmallestEviction(t *testing.T) {
	s := testSolver()
	// Running: big-dual + small-a + small-b on gpu1: 16826+4176+3664 = 24666,
	// free = -602... that would already be over budget, so use a valid state:
	// big-dual + small-b = 20490, free = 3574. small-a needs 4176, deficit
	// 602. Evicting small-b (3664) clears it and beats evicting big-dual.
	result := s.Solve("small-a", []string{"big-dual", "small-b"})
	assert.Equal(t, []string{"small-b"}, result.Evict)
}

func TestBudgetSolver_UndeclaredTargetRunsAlone(t *testing.T) {
	s := testSolver()
	result := s.Solve("mystery-model", []string{"big-dual", "cpu-embed"})
	assert.True(t, result.Exclusive)
	assert.ElementsMatch(t, []string{"big-dual", "cpu-embed"}, result.Evict)
}

func TestBudgetSolver_UndeclaredRunningAlwaysEvicted(t *testing.T) {
	s := testSolver()
	// A running model with no vram declaration has an unknown footprint, so
	// it is evicted even though the target would otherwise fit trivially.
	result := s.Solve("cpu-embed", []string{"mystery-model"})
	assert.Equal(t, []string{"mystery-model"}, result.Evict)
}

func TestBudgetSolver_MultiDeviceDeficit(t *testing.T) {
	s := testSolver()
	// Second big-dual-sized model: deficits on both GPUs; only evicting the
	// running big-dual clears both.
	s.vram["big-dual-2"] = map[string]int{"gpu0": 16000, "gpu1": 16000}
	result := s.Solve("big-dual-2", []string{"big-dual", "small-a", "cpu-embed"})
	assert.Contains(t, result.Evict, "big-dual")
	assert.NotContains(t, result.Evict, "cpu-embed")
}

func TestBudgetSolver_NoRunningModels(t *testing.T) {
	s := testSolver()
	result := s.Solve("big-dual", nil)
	assert.Empty(t, result.Evict)
}

func TestBudgetSolver_GreedyFallbackAboveEnumerationCap(t *testing.T) {
	vram := map[string]map[string]int{"target": {"gpu0": 1000}}
	running := make([]string, 0, maxEnumerated+2)
	for i := 0; i < maxEnumerated+2; i++ {
		name := string(rune('a'+i%26)) + string(rune('0'+i/26))
		vram[name] = map[string]int{"gpu0": 60}
		running = append(running, name)
	}
	// capacity 1080: running uses 18*60=1080, target needs 1000 -> deficit 1000.
	s := newBudgetSolver(map[string]int{"gpu0": 1080}, 0, vram)
	result := s.Solve("target", running)
	// Greedy must evict enough 60 MiB models to clear a 1000 MiB deficit.
	assert.GreaterOrEqual(t, len(result.Evict), 17)
}
