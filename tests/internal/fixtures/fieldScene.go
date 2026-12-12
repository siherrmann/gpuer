package fixtures

import "math"

// SphereRadius is the radius of the radiance field test scene: a striped sphere at the origin inside the box [-1, 1]^3.
const SphereRadius = 0.5

// SphereView is one pinhole camera image of the sphere scene: per pixel a ray and its straight-alpha color.
type SphereView struct {
	// RayO and RayD are the ray origins and unit directions, [pixels, 3].
	RayO, RayD []float32
	// Target is the straight-alpha color, [pixels, 4]: the shaded sphere with alpha 1, or 0 everywhere off it.
	Target []float32
}

// SphereColor is the color of the sphere at unit normal n: (0.5 + 0.5 n) * (0.75 + 0.25 sin(10 n_z)).
func SphereColor(n [3]float64) [3]float64 {
	s := 0.75 + 0.25*math.Sin(10*n[2])
	return [3]float64{(0.5 + 0.5*n[0]) * s, (0.5 + 0.5*n[1]) * s, (0.5 + 0.5*n[2]) * s}
}

// SphereOccupancy is a grid^3 occupancy over [-1, 1]^3, index (x*grid + y)*grid + z: a cell is set when its center lies
// within radius of the origin.
func SphereOccupancy(grid int, radius float64) []float32 {
	occ := make([]float32, grid*grid*grid)
	for x := range grid {
		for y := range grid {
			for z := range grid {
				c := func(i int) float64 { return (float64(i)+0.5)/float64(grid)*2 - 1 }
				if math.Sqrt(c(x)*c(x)+c(y)*c(y)+c(z)*c(z)) < radius {
					occ[(x*grid+y)*grid+z] = 1
				}
			}
		}
	}
	return occ
}

// SphereCameras are count camera positions at distance from the origin, spread over the sphere by the Fibonacci
// lattice; offset turns the lattice so that other offsets give unseen views.
func SphereCameras(count int, distance, offset float64) [][3]float64 {
	cams := make([][3]float64, count)
	golden := math.Pi * (3 - math.Sqrt(5))
	for i := range cams {
		z := 1 - 2*(float64(i)+0.5)/float64(count)
		r := math.Sqrt(1 - z*z)
		phi := golden*float64(i) + offset
		cams[i] = [3]float64{distance * r * math.Cos(phi), distance * r * math.Sin(phi), distance * z}
	}
	return cams
}

// RenderSphere images the sphere from cam, looking at the origin with the given vertical field of view, size x size
// pixels.
func RenderSphere(cam [3]float64, size int, fov float64) SphereView {
	norm := func(v [3]float64) [3]float64 {
		l := math.Sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2])
		return [3]float64{v[0] / l, v[1] / l, v[2] / l}
	}
	cross := func(a, b [3]float64) [3]float64 {
		return [3]float64{a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]}
	}
	fwd := norm([3]float64{-cam[0], -cam[1], -cam[2]})
	right := norm(cross(fwd, [3]float64{0, 0, 1}))
	up := cross(right, fwd)
	half := math.Tan(fov / 2)
	v := SphereView{RayO: make([]float32, size*size*3), RayD: make([]float32, size*size*3), Target: make([]float32, size*size*4)}
	for py := range size {
		for px := range size {
			u := ((float64(px)+0.5)/float64(size)*2 - 1) * half
			w := (1 - (float64(py)+0.5)/float64(size)*2) * half
			var d [3]float64
			for a := range 3 {
				d[a] = fwd[a] + u*right[a] + w*up[a]
			}
			d = norm(d)
			i := py*size + px
			for a := range 3 {
				v.RayO[i*3+a], v.RayD[i*3+a] = float32(cam[a]), float32(d[a])
			}
			b := cam[0]*d[0] + cam[1]*d[1] + cam[2]*d[2]
			disc := b*b - (cam[0]*cam[0] + cam[1]*cam[1] + cam[2]*cam[2] - SphereRadius*SphereRadius)
			if disc < 0 {
				continue
			}
			t := -b - math.Sqrt(disc)
			n := norm([3]float64{cam[0] + t*d[0], cam[1] + t*d[1], cam[2] + t*d[2]})
			c := SphereColor(n)
			v.Target[i*4], v.Target[i*4+1], v.Target[i*4+2], v.Target[i*4+3] = float32(c[0]), float32(c[1]), float32(c[2]), 1
		}
	}
	return v
}
