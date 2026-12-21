package strands

import (
	"math"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/nn"
)

func TestTokenReadout(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			weights := make([]float32, 255*2)
			weights[0], weights[3], weights[4] = 40, 1, -1 // A reads h0, B reads h1, C reads -h0
			m := &ReadoutModel{
				Readout: &nn.Linear{Weight: mlx.FromValues(weights, 255, 2).AsType(mlx.DTypeBFloat16)},
				config:  readoutConfig{Temperature: 2, FinalLogitSoftcapping: 30},
			}
			// The readout reads the requested token of a padded row.
			hidden := mlx.FromValues([]float32{9, 9, 1, 0.5, 7, 7}, 1, 3, 2).AsType(mlx.DTypeBFloat16)
			got := m.logits(hidden, 1, 3)
			if len(got) != 3 {
				t.Fatalf("got %d logits, want 3", len(got))
			}
			for i, z := range []float64{40, 0.5, -1} {
				want := math.Tanh(z/30) * 30 / 2
				if math.Abs(float64(got[i])-want) > 1e-3 {
					t.Fatalf("logit %d = %g, want %g", i, got[i], want)
				}
			}
		})
	})
}
