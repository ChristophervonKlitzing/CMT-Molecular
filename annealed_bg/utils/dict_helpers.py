import collections.abc


def compare_dicts_recursively(new: dict, old: dict) -> dict:
    changes = {}
    all_keys = set(new.keys()).union(old.keys())

    for key in all_keys:
        new_value = new.get(key)
        old_value = old.get(key)

        # Key is added in new dict
        if key not in old:
            changes[key] = (None, new_value)

        # Key is removed in old dict
        elif key not in new:
            changes[key] = (old_value, None)

        # Values are both dictionaries, compare recursively
        elif isinstance(new_value, dict) and isinstance(old_value, dict):
            nested_changes = compare_dicts_recursively(new_value, old_value)
            if nested_changes:  # only add if there are changes
                changes[key] = nested_changes

        # Values are different at this level
        elif new_value != old_value:
            changes[key] = (old_value, new_value)

    return changes


def deep_update_dict(original: dict, update: dict) -> dict:
    for k, v in update.items():
        if isinstance(v, collections.abc.Mapping):
            original[k] = deep_update_dict(original.get(k, {}), v)
        else:
            original[k] = v
    return original


def print_dict_nicely(dictionary: dict, indent: int = 0):
    for key, value in dictionary.items():
        if isinstance(value, dict):
            print(" " * indent, key, ":")
            print_dict_nicely(value, indent + 4)
        else:
            print(" " * indent, key, ":", value)
