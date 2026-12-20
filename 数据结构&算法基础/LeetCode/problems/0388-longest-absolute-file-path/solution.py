class Solution:
    def lengthLongestPath(self, input):
        prefix = [0]
        best = 0
        for line in input.split("\n"):
            name = line.lstrip("\t")
            depth = len(line) - len(name)
            length = prefix[depth] + len(name)
            if "." in name:
                best = max(best, length)
            elif len(prefix) == depth + 1:
                prefix.append(length + 1)
            else:
                prefix[depth + 1] = length + 1
        return best
