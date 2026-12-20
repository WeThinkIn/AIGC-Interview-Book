class Solution:
    def isMagic(self, target: list[int]) -> bool:
        n = len(target)
        deck = list(range(2, n + 1, 2)) + list(range(1, n + 1, 2))
        k = 0
        while k < n and deck[k] == target[k]:
            k += 1
        if k == 0:
            return False
        offset = k
        deck = deck[k:]
        while deck:
            deck = deck[1::2] + deck[::2]
            if deck[:k] != target[offset : offset + k]:
                return False
            deck = deck[k:]
            offset += k
        return True
