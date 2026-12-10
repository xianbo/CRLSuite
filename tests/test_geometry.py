import numpy as np

from crlsim.geometry import (
    active_axes_and_radial2,
    detector_aperture_mask,
    explicit_aperture_mask,
    lens_aperture_mask,
    nominal_lens_geometry,
)


def test_active_axes_and_radial2_support_directional_and_radial_geometry():
    x = np.array([-2.0, 3.0])
    y = np.array([4.0, -5.0])

    radial2, active = active_axes_and_radial2((x, y), "x")
    np.testing.assert_array_equal(radial2, [4.0, 9.0])
    assert active == (0,)

    radial2, active = active_axes_and_radial2((x, y), "2D")
    np.testing.assert_array_equal(radial2, [20.0, 34.0])
    assert active == (0, 1)


def test_lens_masks_match_for_ray_and_mesh_coordinate_representations():
    x = np.array([-0.6, -0.4, 0.0, 0.4, 0.6])
    y = np.array([0.0, 0.9, 0.0, 0.9, 0.0])
    ray_mask = lens_aperture_mask((x, y), 1.0, 2.0, "elliptical")
    mesh_mask = lens_aperture_mask(
        (x.reshape(1, -1), y.reshape(1, -1)), 1.0, 2.0, "elliptical"
    )

    np.testing.assert_array_equal(mesh_mask[0], ray_mask)


def test_explicit_and_detector_apertures_cover_one_and_two_dimensions():
    x = np.array([-0.5, 0.0, 0.5])
    y = np.array([0.0, 0.6, 0.0])

    np.testing.assert_array_equal(
        explicit_aperture_mask((x,), 1.0, 1.0, "rectangular", 0.1, 0.2),
        [False, True, True],
    )
    np.testing.assert_array_equal(
        explicit_aperture_mask((x, y), 1.0, 1.0, "elliptical"),
        [True, False, True],
    )
    np.testing.assert_array_equal(
        detector_aperture_mask((x, y), 1.0), [True, False, True]
    )
    np.testing.assert_array_equal(
        detector_aperture_mask((x,), None), np.ones(3, dtype=bool)
    )


def test_nominal_parabolic_and_spherical_lens_geometry():
    radial2 = np.array([0.0, 0.36])

    thickness, denominator = nominal_lens_geometry(
        radial2, "parabolic", 2.0, 0.1, 0.5
    )
    np.testing.assert_array_equal(thickness, [0.1, 0.19])
    np.testing.assert_array_equal(denominator, [4.0, 4.0])

    thickness, denominator = nominal_lens_geometry(
        radial2, "spherical", 1.0, 0.1, 1.0
    )
    np.testing.assert_allclose(thickness, [0.1, 0.5])
    np.testing.assert_allclose(denominator, [1.0, 0.8])
