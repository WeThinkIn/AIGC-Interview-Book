from collections import deque


class Solution:
    def minMutation(self, startGene, endGene, bank):
        if startGene == endGene:
            return 0
        remaining = set(bank)
        if endGene not in remaining:
            return -1
        remaining.discard(startGene)
        queue = deque([(startGene, 0)])
        while queue:
            word, dist = queue.popleft()
            for i in range(len(word)):
                prefix, suffix = word[:i], word[i + 1 :]
                for c in "ACGT":
                    if c == word[i]:
                        continue
                    other = prefix + c + suffix
                    if other == endGene:
                        return dist + 1
                    if other in remaining:
                        remaining.remove(other)
                        queue.append((other, dist + 1))
        return -1
