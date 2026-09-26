import numpy as np

def error_injection(processed_weight, mlc_error_lvl2, mlc_error_lvl3):
    unique, counts = np.unique(processed_weight, axis=0, return_counts=True)
    if len(unique) < 4:
        return processed_weight
    sorted_indices = np.argsort(counts)
    sorted_unique = unique[sorted_indices]

    random_matrix = np.random.rand(*processed_weight.shape)

    mask_lvl3 = np.all(processed_weight == sorted_unique[0], axis=1)
    random_mask_lvl3 = random_matrix[:, 0] < mlc_error_lvl3

    mask_lvl2 = np.all(processed_weight == sorted_unique[1], axis=1)
    random_mask_lvl2 = random_matrix[:, 0] < mlc_error_lvl2

    flip_mask_lvl2 = np.logical_and(mask_lvl2, random_mask_lvl2)
    flip_mask_lvl3 = np.logical_and(mask_lvl3, random_mask_lvl3)

    processed_weight[flip_mask_lvl2] = sorted_unique[0]
    processed_weight[flip_mask_lvl3] = sorted_unique[3]

    return processed_weight


def error_injection_with_SLC(processed_weight, mlc_error_lvl2, mlc_error_lvl3):
    unique, counts = np.unique(processed_weight, axis=0, return_counts=True)
    if len(unique) < 4:
        return processed_weight
    sorted_indices = np.argsort(counts)
    sorted_unique = unique[sorted_indices]

    random_matrix = np.random.rand(*processed_weight.shape)

    mask_lvl3 = np.all(processed_weight == sorted_unique[0], axis=1)
    random_mask_lvl3 = random_matrix[:, 0] < mlc_error_lvl3

    mask_lvl2 = np.all(processed_weight == sorted_unique[1], axis=1)
    random_mask_lvl2 = random_matrix[:, 0] < mlc_error_lvl2

    flip_mask_lvl2 = np.logical_and(mask_lvl2, random_mask_lvl2)
    flip_mask_lvl3 = np.logical_and(mask_lvl3, random_mask_lvl3)

    even_bits = np.arange(processed_weight.shape[0]) % 2 == 0
    flip_mask_lvl2 &= even_bits
    flip_mask_lvl3 &= even_bits

    processed_weight[flip_mask_lvl2] = sorted_unique[0]
    processed_weight[flip_mask_lvl3] = sorted_unique[3]

    return processed_weight


def error_injection_with_SMARTSLC(processed_weight, mlc_error_lvl2, mlc_error_lvl3):
    unique, counts = np.unique(processed_weight, axis=0, return_counts=True)
    if len(unique) < 4:
        return processed_weight
    sorted_indices = np.argsort(counts)
    sorted_unique = unique[sorted_indices]

    weight_check = processed_weight.reshape(-1, 4)

    # Vectorized SMART_SLC_encoding replacement
    cond3 = (weight_check[:, 0] == sorted_unique[3][0]) & (weight_check[:, 1] == sorted_unique[3][1])
    cond2 = (weight_check[:, 0] == sorted_unique[2][0]) & (weight_check[:, 1] == sorted_unique[2][1])
    is_true = cond3 | cond2

    smart_mask_matrix = np.empty((weight_check.shape[0], 2), dtype=bool)
    smart_mask_matrix[:, 0] = is_true
    smart_mask_matrix[:, 1] = ~is_true
    SMART_Mask = smart_mask_matrix.flatten()

    random_matrix = np.random.rand(*processed_weight.shape)

    mask_lvl3 = np.all(processed_weight == sorted_unique[0], axis=1)
    random_mask_lvl3 = random_matrix[:, 0] < mlc_error_lvl3

    mask_lvl2 = np.all(processed_weight == sorted_unique[1], axis=1)
    random_mask_lvl2 = random_matrix[:, 0] < mlc_error_lvl2

    flip_mask_lvl2 = np.logical_and(mask_lvl2, random_mask_lvl2)
    flip_mask_lvl3 = np.logical_and(mask_lvl3, random_mask_lvl3)

    flip_mask_lvl2 &= SMART_Mask
    flip_mask_lvl3 &= SMART_Mask

    processed_weight[flip_mask_lvl2] = sorted_unique[0]
    processed_weight[flip_mask_lvl3] = sorted_unique[3]

    return processed_weight