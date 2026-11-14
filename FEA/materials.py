"""Default elastic properties, resin strength and density interpolation."""


def get_material_settings():
    """Return independent material settings; moduli and strength are in MPa."""
    return {
        'anisotropicMaterial': {
            'Ex': 52000.0,
            'Ey': 4000.0,
            'Gxy': 2000.0,
            'nuxy': 0.33,
            'nuyx': 0.33*4000.0/52000.0,
        },
        'isotropicMaterial': {'E': 3000.0, 'nu': 0.36},
        'resinStrengths': {'Siso': 48.0},
        'penal': 3.0,
        'densityFloor': 1.0e-5,
    }
