class Solution:
    def twoEditWords(self, queries, dictionary):
        def close(a, b):
            mistakes = 0
            for x, y in zip(a, b):
                if x != y:
                    mistakes += 1
                    if mistakes > 2:
                        return False
            return True

        return [q for q in queries if any(close(q, w) for w in dictionary)]
