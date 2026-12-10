from crlsim import profiles
from crlsim.analysis import profiles as analysis_profiles
from crlsim.analysis import statistics as statistics_function
from crlsim.analysis import statistics2d as statistics2d_function


def test_profiles_facade_preserves_import_identity():
    assert profiles._arrays is analysis_profiles._arrays
    assert profiles.weighted_profile is analysis_profiles.weighted_profile
    assert profiles.weighted_profile2d is analysis_profiles.weighted_profile2d
    assert profiles.interpolated_fwhm is analysis_profiles.interpolated_fwhm
    assert profiles.profile_crop_slice is analysis_profiles.profile_crop_slice
    assert profiles.gaussian_fit_fwhm is analysis_profiles.gaussian_fit_fwhm
    assert profiles.statistics is statistics_function
    assert profiles.statistics2d is statistics2d_function
