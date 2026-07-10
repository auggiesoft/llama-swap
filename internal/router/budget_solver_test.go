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
		nil,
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
	result := s.Solve("big-dual", []string{"big-dual", "cpu-embed"}, nil)
	assert.Empty(t, result.Evict)
}

func TestBudgetSolver_FitsAlongsideRunning(t *testing.T) {
	s := testSolver()
	// big-dual leaves 24064-16826=7238 usable on gpu1; small-a (4176) fits.
	result := s.Solve("small-a", []string{"big-dual", "cpu-embed"}, nil)
	assert.Empty(t, result.Evict)

	// CPU model fits alongside anything.
	result = s.Solve("cpu-embed", []string{"big-dual", "small-a"}, nil)
	assert.Empty(t, result.Evict)
}

func TestBudgetSolver_EvictsMinimalSet(t *testing.T) {
	s := testSolver()
	// gpu1 usable = 24064. Running: big-dual(16826) + small-a(4176) = 21002.
	// mid-gpu1 needs 9382, free = 3062, deficit = 6320. Evicting small-a
	// (4176) is not enough; big-dual (16826) alone clears it and is smaller
	// than evicting both. cpu-embed must never be evicted (frees nothing).
	result := s.Solve("mid-gpu1", []string{"big-dual", "small-a", "cpu-embed"}, nil)
	assert.Equal(t, []string{"big-dual"}, result.Evict)
}

func TestBudgetSolver_PrefersSmallestEviction(t *testing.T) {
	s := testSolver()
	// Running: big-dual + small-a + small-b on gpu1: 16826+4176+3664 = 24666,
	// free = -602... that would already be over budget, so use a valid state:
	// big-dual + small-b = 20490, free = 3574. small-a needs 4176, deficit
	// 602. Evicting small-b (3664) clears it and beats evicting big-dual.
	result := s.Solve("small-a", []string{"big-dual", "small-b"}, nil)
	assert.Equal(t, []string{"small-b"}, result.Evict)
}

func TestBudgetSolver_UndeclaredTargetRunsAlone(t *testing.T) {
	s := testSolver()
	result := s.Solve("mystery-model", []string{"big-dual", "cpu-embed"}, nil)
	assert.True(t, result.Exclusive)
	assert.ElementsMatch(t, []string{"big-dual", "cpu-embed"}, result.Evict)
}

func TestBudgetSolver_UndeclaredRunningAlwaysEvicted(t *testing.T) {
	s := testSolver()
	// A running model with no vram declaration has an unknown footprint, so
	// it is evicted even though the target would otherwise fit trivially.
	result := s.Solve("cpu-embed", []string{"mystery-model"}, nil)
	assert.Equal(t, []string{"mystery-model"}, result.Evict)
}

func TestBudgetSolver_MultiDeviceDeficit(t *testing.T) {
	s := testSolver()
	// Second big-dual-sized model: deficits on both GPUs; only evicting the
	// running big-dual clears both.
	s.vram["big-dual-2"] = map[string]int{"gpu0": 16000, "gpu1": 16000}
	result := s.Solve("big-dual-2", []string{"big-dual", "small-a", "cpu-embed"}, nil)
	assert.Contains(t, result.Evict, "big-dual")
	assert.NotContains(t, result.Evict, "cpu-embed")
}

func TestBudgetSolver_NoRunningModels(t *testing.T) {
	s := testSolver()
	result := s.Solve("big-dual", nil, nil)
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
	s := newBudgetSolver(map[string]int{"gpu0": 1080}, 0, nil, vram)
	result := s.Solve("target", running, nil)
	// Greedy must evict enough 60 MiB models to clear a 1000 MiB deficit.
	assert.GreaterOrEqual(t, len(result.Evict), 17)
}

func floatingSolver() *budgetSolver {
	return newBudgetSolver(
		map[string]int{"gpu0": 24564, "gpu1": 24564},
		500,
		map[string][]string{"gpu": {"gpu0", "gpu1"}},
		map[string]map[string]int{
			"float-big":   {"gpu": 22904},
			"float-mid":   {"gpu": 9382},
			"float-small": {"gpu": 4176},
			"pinned-gpu1": {"gpu1": 14216},
			"cpu-embed":   {},
		},
	)
}

func TestBudgetSolver_FloatingPicksEmptierDevice(t *testing.T) {
	s := floatingSolver()
	// pinned-gpu1 occupies gpu1; a floating model must land on gpu0.
	result := s.Solve("float-mid", []string{"pinned-gpu1"}, nil)
	assert.Empty(t, result.Evict)
	assert.Equal(t, "gpu0", result.Placement)
	assert.Equal(t, "gpu", result.ClassKey)
}

func TestBudgetSolver_FloatingAvoidsEviction(t *testing.T) {
	s := floatingSolver()
	// float-big (22904) is on gpu1 (assigned); another float-big-sized model
	// must go to gpu0 rather than evict.
	assignments := map[string]string{"float-big": "gpu1"}
	result := s.Solve("float-mid", []string{"float-big"}, assignments)
	assert.Empty(t, result.Evict)
	assert.Equal(t, "gpu0", result.Placement)
}

func TestBudgetSolver_FloatingSpreadsLoad(t *testing.T) {
	s := floatingSolver()
	// float-small on gpu0 -> gpu1 has more free (24064 vs 19888): next
	// floating model prefers gpu1 even though both fit.
	assignments := map[string]string{"float-small": "gpu0"}
	result := s.Solve("float-mid", []string{"float-small"}, assignments)
	assert.Empty(t, result.Evict)
	assert.Equal(t, "gpu1", result.Placement)
}

func TestBudgetSolver_FloatingEvictsWhenBothFull(t *testing.T) {
	s := floatingSolver()
	// Two float-bigs fill both GPUs; a third big model must evict exactly one.
	s.vram["float-big-2"] = map[string]int{"gpu": 22904}
	s.vram["float-big-3"] = map[string]int{"gpu": 22904}
	assignments := map[string]string{"float-big": "gpu0", "float-big-2": "gpu1"}
	result := s.Solve("float-big-3", []string{"float-big", "float-big-2"}, assignments)
	assert.Len(t, result.Evict, 1)
	assert.NotEmpty(t, result.Placement)
}

func TestBudgetSolver_FloatingUnassignedRunningChargedEverywhere(t *testing.T) {
	s := floatingSolver()
	// A running floating model with no known placement is charged to every
	// member device, so a big floating target must evict it.
	result := s.Solve("float-big", []string{"float-mid"}, nil)
	assert.Equal(t, []string{"float-mid"}, result.Evict)
}
