def rpath(name):
    return os.path.join(RESULTS, name)


def dump(obj, name, indent=None):
    os.makedirs(RESULTS, exist_ok=True)
    with open(rpath(name), 'w') as f:
        json.dump(obj, f, indent=indent)


def jload(name):
    with open(rpath(name)) as f:
        return json.load(f)
