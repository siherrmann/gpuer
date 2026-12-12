package backend

import (
	"encoding/binary"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestMoETierMatBytes(t *testing.T) {
	t.Run("whole blocks of the format", func(t *testing.T) {
		n, err := MoETierMatBytes(QUANT_T_3_2, 512, 2048)
		require.NoError(t, err)
		assert.Equal(t, int64(512*4*108), n)
		n, err = MoETierMatBytes(QUANT_P_5_1, 2048, 512)
		require.NoError(t, err)
		assert.Equal(t, int64(2048*4*40), n)
	})

	t.Run("a width of no whole block is an error", func(t *testing.T) {
		_, err := MoETierMatBytes(QUANT_T_3_2, 8, 256)
		require.Error(t, err)
	})

	t.Run("a format that is no tier format is an error", func(t *testing.T) {
		_, err := MoETierMatBytes(QUANT_Q_4_1, 8, 256)
		require.Error(t, err)
	})
}

func TestMoETierUnit(t *testing.T) {
	t.Run("the header places gate, up and down back to back", func(t *testing.T) {
		hdr, size, err := MoETierUnit(QUANT_T_3_2, QUANT_P_5_1, 2048, 512)
		require.NoError(t, err)
		w := func(i int) uint32 { return binary.LittleEndian.Uint32(hdr[4*i:]) }
		gu := uint32(512 * 4 * 108)
		assert.Equal(t, []uint32{uint32(QUANT_T_3_2), uint32(QUANT_P_5_1), 16 + gu, 16 + 2*gu}, []uint32{w(0), w(1), w(2), w(3)})
		assert.Equal(t, int64(16+2*gu+2048*4*40), size)
	})

	t.Run("an unusable format is an error", func(t *testing.T) {
		_, _, err := MoETierUnit(QUANT_T_3_2, QUANT_Q_8_0, 2048, 512)
		require.Error(t, err)
	})
}

func TestT3_2Grid(t *testing.T) {
	t.Run("matches the format's fixed table", func(t *testing.T) {
		assert.Zero(t, T3_2Grid(0))
		assert.Equal(t, float32(1.0/1024), T3_2Grid(8))
		assert.Equal(t, float32(0x1.b7f770p-11), T3_2Grid(1))
		assert.Equal(t, float32(0x1.a5503cp-10), T3_2Grid(31))
	})
}
