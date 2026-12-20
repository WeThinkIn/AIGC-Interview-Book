class Solution:
    def transportationHub(self, path):
        out = {a for a, b in path}
        sinks = {b for a, b in path} - out
        if len(sinks) != 1:
            return -1
        target = sinks.pop()
        return target if {a for a, b in path if b == target} == out else -1
