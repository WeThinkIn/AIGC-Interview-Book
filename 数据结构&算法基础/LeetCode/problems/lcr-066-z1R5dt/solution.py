class MapSum:
    def __init__(self):
        self.values = {}
        self.root = {}

    def insert(self, key, val):
        delta = val - self.values.get(key, 0)
        self.values[key] = val
        node = self.root
        for c in key:
            node = node.setdefault(c, {})
            node[""] = node.get("", 0) + delta

    def sum(self, prefix):
        node = self.root
        for c in prefix:
            if c not in node:
                return 0
            node = node[c]
        return node.get("", 0)
