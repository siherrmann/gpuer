package adapter

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestPrincipalRole(t *testing.T) {
	t.Run("is the principal id behind the slot prefix", func(t *testing.T) {
		assert.Equal(t, "principal:user:alice", PrincipalRole("user:alice"))
		assert.Equal(t, "principal:group:acme", PrincipalRole("group:acme"))
	})

	t.Run("round trips RolePrincipal", func(t *testing.T) {
		for _, pid := range []string{"user:alice", "group:acme"} {
			got, ok := RolePrincipal(PrincipalRole(pid))
			require.Truef(t, ok, "principal %q", pid)
			require.Equalf(t, pid, got, "principal %q", pid)
		}
	})
}

func TestRolePrincipal(t *testing.T) {
	t.Run("extracts a user and a group", func(t *testing.T) {
		got, ok := RolePrincipal("principal:user:alice")
		require.True(t, ok)
		assert.Equal(t, "user:alice", got)
		got, ok = RolePrincipal("principal:group:acme")
		require.True(t, ok)
		assert.Equal(t, "group:acme", got)
	})

	t.Run("refuses a role that is not a principal slot", func(t *testing.T) {
		for _, role := range []string{"", "principal:", "reader", "principal:thing:x", "user:alice"} {
			_, ok := RolePrincipal(role)
			require.Falsef(t, ok, "role %q", role)
		}
	})

	t.Run("refuses a principal without an id", func(t *testing.T) {
		for _, role := range []string{"principal:user:", "principal:group:"} {
			_, ok := RolePrincipal(role)
			require.Falsef(t, ok, "role %q", role)
		}
	})
}

func TestValidRole(t *testing.T) {
	t.Run("a principal slot names a slot", func(t *testing.T) {
		assert.True(t, ValidRole("principal:user:alice"))
		assert.True(t, ValidRole("principal:group:acme"))
	})

	t.Run("nothing else does", func(t *testing.T) {
		for _, role := range []string{"", "reader", "principal:", "principal:user:"} {
			require.Falsef(t, ValidRole(role), "role %q", role)
		}
	})
}

func TestManifest_Validate(t *testing.T) {
	ok := Manifest{ID: "a", Role: PrincipalRole("user:alice"), ModelFingerprint: "fp1"}

	t.Run("accepts a manifest for this model", func(t *testing.T) {
		assert.NoError(t, ok.Validate("fp1"))
	})

	t.Run("refuses an invalid role", func(t *testing.T) {
		m := ok
		m.Role = "reader"
		assert.ErrorContains(t, m.Validate("fp1"), "invalid role")
	})

	t.Run("refuses a manifest trained for another model", func(t *testing.T) {
		assert.ErrorContains(t, ok.Validate("fp2"), "was trained for model fp1")
	})

	t.Run("an unknown fingerprint on either side is not checked", func(t *testing.T) {
		assert.NoError(t, ok.Validate(""))
		m := ok
		m.ModelFingerprint = ""
		assert.NoError(t, m.Validate("fp2"))
	})
}
